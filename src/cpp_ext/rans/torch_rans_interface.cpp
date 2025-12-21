/* Torch-optimized RANS interface for wavefront compression.
 *
 * Based on CompressAI's rans_interface.cpp, modified to accept torch::Tensor
 * directly instead of std::vector to avoid Python-level tolist() overhead.
 *
 * Key optimizations:
 * - Accepts torch::Tensor for symbols, indexes, cdfs
 * - Returns torch::Tensor instead of std::vector for decode
 * - Minimizes Python-C++ data conversion overhead
 */

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cassert>
#include <vector>
#include <string>

#include "rans64.h"

namespace py = pybind11;

constexpr int precision = 16;
constexpr uint16_t bypass_precision = 4;
constexpr uint16_t max_bypass_val = (1 << bypass_precision) - 1;

struct RansSymbol {
  uint16_t start;
  uint16_t range;
  bool bypass;
};

namespace {

inline void Rans64EncPutBits(Rans64State *r, uint32_t **pptr, uint32_t val,
                             uint32_t nbits) {
  assert(nbits <= 16);
  assert(val < (1u << nbits));

  uint64_t x = *r;
  uint32_t freq = 1 << (16 - nbits);
  uint64_t x_max = ((RANS64_L >> 16) << 32) * freq;
  if (x >= x_max) {
    *pptr -= 1;
    **pptr = (uint32_t)x;
    x >>= 32;
  }
  *r = (x << nbits) | val;
}

inline uint32_t Rans64DecGetBits(Rans64State *r, uint32_t **pptr,
                                 uint32_t n_bits) {
  uint64_t x = *r;
  uint32_t val = x & ((1u << n_bits) - 1);

  x = x >> n_bits;
  if (x < RANS64_L) {
    x = (x << 32) | **pptr;
    *pptr += 1;
  }

  *r = x;
  return val;
}

} // namespace

class TorchRansEncoder {
public:
  TorchRansEncoder() = default;

  // Accept torch::Tensor for symbols and indexes
  void encode_with_indexes_tensor(
      const torch::Tensor &symbols,  // (N,) int32
      const torch::Tensor &indexes,  // (N,) int32
      const torch::Tensor &cdfs,     // (num_cdfs, max_cdf_len) int32
      const torch::Tensor &cdfs_sizes,  // (num_cdfs,) int32
      const torch::Tensor &offsets)     // (num_cdfs,) int32
  {
    // Input validation
    TORCH_CHECK(symbols.dim() == 1, "symbols must be 1D");
    TORCH_CHECK(indexes.dim() == 1, "indexes must be 1D");
    TORCH_CHECK(cdfs.dim() == 2, "cdfs must be 2D");
    TORCH_CHECK(cdfs_sizes.dim() == 1, "cdfs_sizes must be 1D");
    TORCH_CHECK(offsets.dim() == 1, "offsets must be 1D");
    TORCH_CHECK(symbols.size(0) == indexes.size(0), "symbols and indexes must have same size");
    
    // Move to CPU if needed
    auto symbols_cpu = symbols.to(torch::kCPU).contiguous();
    auto indexes_cpu = indexes.to(torch::kCPU).contiguous();
    auto cdfs_cpu = cdfs.to(torch::kCPU).contiguous();
    auto cdfs_sizes_cpu = cdfs_sizes.to(torch::kCPU).contiguous();
    auto offsets_cpu = offsets.to(torch::kCPU).contiguous();

    const int32_t *sym_ptr = symbols_cpu.data_ptr<int32_t>();
    const int32_t *idx_ptr = indexes_cpu.data_ptr<int32_t>();
    const int32_t *cdf_ptr = cdfs_cpu.data_ptr<int32_t>();
    const int32_t *cdf_sizes_ptr = cdfs_sizes_cpu.data_ptr<int32_t>();
    const int32_t *off_ptr = offsets_cpu.data_ptr<int32_t>();

    const int64_t n_symbols = symbols_cpu.size(0);
    const int64_t num_cdfs = cdfs_cpu.size(0);
    const int64_t cdf_length = cdfs_cpu.size(1);

    for (int64_t i = 0; i < n_symbols; ++i) {
      const int32_t cdf_idx = idx_ptr[i];
      assert(cdf_idx >= 0 && cdf_idx < num_cdfs);

      const int32_t *cdf = cdf_ptr + cdf_idx * cdf_length;
      const int32_t max_value = cdf_sizes_ptr[cdf_idx] - 2;
      const int32_t offset = off_ptr[cdf_idx];

      int32_t value = sym_ptr[i] - offset;

      uint32_t raw_val = 0;
      if (value < 0) {
        raw_val = -2 * value - 1;
        value = max_value;
      } else if (value >= max_value) {
        raw_val = 2 * (value - max_value);
        value = max_value;
      }

      _syms.push_back({static_cast<uint16_t>(cdf[value]),
                       static_cast<uint16_t>(cdf[value + 1] - cdf[value]),
                       false});

      if (value == max_value) {
        int32_t n_bypass = 0;
        while ((raw_val >> (n_bypass * bypass_precision)) != 0) {
          ++n_bypass;
        }

        int32_t val = n_bypass;
        while (val >= max_bypass_val) {
          _syms.push_back({max_bypass_val, max_bypass_val + 1, true});
          val -= max_bypass_val;
        }
        _syms.push_back({static_cast<uint16_t>(val), static_cast<uint16_t>(val + 1), true});

        for (int32_t j = 0; j < n_bypass; ++j) {
          const int32_t v = (raw_val >> (j * bypass_precision)) & max_bypass_val;
          _syms.push_back({static_cast<uint16_t>(v), static_cast<uint16_t>(v + 1), true});
        }
      }
    }
  }

  py::bytes flush() {
    Rans64State rans;
    Rans64EncInit(&rans);

    std::vector<uint32_t> output(_syms.size(), 0xCC);
    uint32_t *ptr = output.data() + output.size();

    while (!_syms.empty()) {
      const RansSymbol sym = _syms.back();
      if (!sym.bypass) {
        Rans64EncPut(&rans, &ptr, sym.start, sym.range, precision);
      } else {
        Rans64EncPutBits(&rans, &ptr, sym.start, bypass_precision);
      }
      _syms.pop_back();
    }

    Rans64EncFlush(&rans, &ptr);

    const int nbytes = std::distance(ptr, output.data() + output.size()) * sizeof(uint32_t);
    return std::string(reinterpret_cast<char *>(ptr), nbytes);
  }

private:
  std::vector<RansSymbol> _syms;
};


class TorchRansDecoder {
public:
  TorchRansDecoder() : _ptr(nullptr) {}

  void set_stream(const std::string &encoded) {
    _stream = encoded;
    _ptr = reinterpret_cast<uint32_t *>(const_cast<char *>(_stream.data()));
    Rans64DecInit(&_rans, &_ptr);
  }

  // Returns torch::Tensor directly instead of std::vector
  torch::Tensor decode_stream_tensor(
      const torch::Tensor &indexes,     // (N,) int32
      const torch::Tensor &cdfs,        // (num_cdfs, max_cdf_len) int32
      const torch::Tensor &cdfs_sizes,  // (num_cdfs,) int32
      const torch::Tensor &offsets)     // (num_cdfs,) int32
  {
    TORCH_CHECK(indexes.dim() == 1, "indexes must be 1D");
    TORCH_CHECK(cdfs.dim() == 2, "cdfs must be 2D");
    TORCH_CHECK(cdfs_sizes.dim() == 1, "cdfs_sizes must be 1D");
    TORCH_CHECK(offsets.dim() == 1, "offsets must be 1D");

    auto indexes_cpu = indexes.to(torch::kCPU).contiguous();
    auto cdfs_cpu = cdfs.to(torch::kCPU).contiguous();
    auto cdfs_sizes_cpu = cdfs_sizes.to(torch::kCPU).contiguous();
    auto offsets_cpu = offsets.to(torch::kCPU).contiguous();

    const int32_t *idx_ptr = indexes_cpu.data_ptr<int32_t>();
    const int32_t *cdf_ptr = cdfs_cpu.data_ptr<int32_t>();
    const int32_t *cdf_sizes_ptr = cdfs_sizes_cpu.data_ptr<int32_t>();
    const int32_t *off_ptr = offsets_cpu.data_ptr<int32_t>();

    const int64_t n_symbols = indexes_cpu.size(0);
    const int64_t num_cdfs = cdfs_cpu.size(0);
    const int64_t cdf_length = cdfs_cpu.size(1);

    // Create output tensor
    auto output = torch::zeros({n_symbols}, torch::kInt32);
    int32_t *out_ptr = output.data_ptr<int32_t>();

    assert(_ptr != nullptr);

    for (int64_t i = 0; i < n_symbols; ++i) {
      const int32_t cdf_idx = idx_ptr[i];
      assert(cdf_idx >= 0 && cdf_idx < num_cdfs);

      const int32_t *cdf = cdf_ptr + cdf_idx * cdf_length;
      const int32_t max_value = cdf_sizes_ptr[cdf_idx] - 2;
      const int32_t offset = off_ptr[cdf_idx];

      const uint32_t cum_freq = Rans64DecGet(&_rans, precision);

      // Binary search for symbol
      int32_t left = 0;
      int32_t right = cdf_sizes_ptr[cdf_idx] - 1;
      while (left + 1 < right) {
        int32_t mid = (left + right) >> 1;
        if (cdf[mid] <= cum_freq) {
          left = mid;
        } else {
          right = mid;
        }
      }
      const uint32_t s = left;

      Rans64DecAdvance(&_rans, &_ptr, cdf[s], cdf[s + 1] - cdf[s], precision);

      int32_t value = static_cast<int32_t>(s);

      if (value == max_value) {
        int32_t val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
        int32_t n_bypass = val;

        while (val == max_bypass_val) {
          val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
          n_bypass += val;
        }

        int32_t raw_val = 0;
        for (int j = 0; j < n_bypass; ++j) {
          val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
          raw_val |= val << (j * bypass_precision);
        }
        value = raw_val >> 1;
        if (raw_val & 1) {
          value = -value - 1;
        } else {
          value += max_value;
        }
      }

      out_ptr[i] = value + offset;
    }

    return output;
  }

private:
  Rans64State _rans;
  std::string _stream;
  uint32_t *_ptr;
};


PYBIND11_MODULE(torch_ans, m) {
  m.doc() = "Torch-optimized RANS encoder/decoder for wavefront compression";

  py::class_<TorchRansEncoder>(m, "TorchRansEncoder")
      .def(py::init<>())
      .def("encode_with_indexes", &TorchRansEncoder::encode_with_indexes_tensor,
           "Encode symbols with torch::Tensor inputs",
           py::arg("symbols"), py::arg("indexes"), py::arg("cdfs"),
           py::arg("cdfs_sizes"), py::arg("offsets"))
      .def("flush", &TorchRansEncoder::flush);

  py::class_<TorchRansDecoder>(m, "TorchRansDecoder")
      .def(py::init<>())
      .def("set_stream", &TorchRansDecoder::set_stream)
      .def("decode_stream", &TorchRansDecoder::decode_stream_tensor,
           "Decode stream with torch::Tensor inputs, returns torch::Tensor",
           py::arg("indexes"), py::arg("cdfs"),
           py::arg("cdfs_sizes"), py::arg("offsets"));
}
