"""Test suite for MBT2018WaveFront model.

This module tests:
1. Correctness: Wavefront compress/decompress produces valid results
2. Consistency: Output matches expected quality metrics (PSNR, BPP)
3. Bit-exactness: Compress-decompress round-trip is consistent
"""

import os
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

# Add src to path for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wavefront_model import MBT2018WaveFront


# Test configuration
TEST_IMAGE_PATH = os.environ.get(
    'TEST_IMAGE_PATH',
    '/root/shared_smurai/kodak/kodim01.png'
)
MODEL_CHECKPOINT_PATH = os.environ.get(
    'MODEL_CHECKPOINT_PATH',
    '/root/shared_smurai/mbt2018-3-22901978.pth.tar'
)

# Skip tests if resources are not available
SKIP_REASON_IMAGE = f"Test image not found at {TEST_IMAGE_PATH}"
SKIP_REASON_CHECKPOINT = f"Model checkpoint not found at {MODEL_CHECKPOINT_PATH}"


def load_test_image():
    """Load test image and convert to tensor."""
    if not os.path.exists(TEST_IMAGE_PATH):
        pytest.skip(SKIP_REASON_IMAGE)
    
    img = Image.open(TEST_IMAGE_PATH).convert('RGB')
    img_tensor = to_tensor(img).unsqueeze(0)
    return img_tensor


def load_model(device='cuda'):
    """Load pre-trained model."""
    if not os.path.exists(MODEL_CHECKPOINT_PATH):
        pytest.skip(SKIP_REASON_CHECKPOINT)
    
    from compressai.zoo.pretrained import load_pretrained
    
    # Set deterministic mode
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    model = MBT2018WaveFront(N=192, M=192)
    checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(load_pretrained(checkpoint))
    model.to(device)
    model.eval()
    model.update()  # Important: update entropy model parameters
    # Clear caches to ensure clean state
    model._diag_cache.clear()
    model._flat_indices_cache.clear()
    return model


@pytest.fixture(scope='function')
def model():
    """Fixture for loading model for each test function."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return load_model(device)


@pytest.fixture(scope='function')
def test_image():
    """Fixture for loading test image."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return load_test_image().to(device)


class TestMBT2018WaveFront:
    """Test class for MBT2018WaveFront model."""

    def test_model_initialization(self):
        """Test model can be initialized."""
        model = MBT2018WaveFront(N=192, M=192)
        assert model is not None
        assert hasattr(model, 'compress_wavefront')
        assert hasattr(model, 'decompress_wavefront')

    def test_compress_wavefront_output_format(self, model, test_image):
        """Test compress_wavefront returns correct output format."""
        with torch.no_grad():
            out = model.compress_wavefront(test_image)
        
        assert 'strings' in out
        assert 'shape' in out
        assert len(out['strings']) == 2  # y_strings and z_strings
        assert len(out['strings'][0]) == test_image.size(0)  # One per batch
        assert isinstance(out['strings'][0][0], bytes)
        assert isinstance(out['strings'][1][0], bytes)

    def test_decompress_wavefront_output_format(self, model, test_image):
        """Test decompress_wavefront returns correct output format."""
        with torch.no_grad():
            out = model.compress_wavefront(test_image)
            rec = model.decompress_wavefront(out['strings'], out['shape'])
        
        assert 'x_hat' in rec
        assert rec['x_hat'].shape == test_image.shape
        assert rec['x_hat'].min() >= 0.0
        assert rec['x_hat'].max() <= 1.0

    def test_roundtrip_consistency(self, model, test_image):
        """Test that compress-decompress round-trip produces consistent reconstruction."""
        with torch.no_grad():
            # Compress and decompress
            out = model.compress_wavefront(test_image)
            rec = model.decompress_wavefront(out['strings'], out['shape'])
        
        # Reconstruction should be valid (no NaN, within [0, 1])
        assert not torch.isnan(rec['x_hat']).any(), "Reconstruction contains NaN"
        assert rec['x_hat'].min() >= 0.0, "Reconstruction has values < 0"
        assert rec['x_hat'].max() <= 1.0, "Reconstruction has values > 1"
        
        # PSNR should be reasonable
        mse = F.mse_loss(rec['x_hat'], test_image)
        psnr = 10 * torch.log10(1 / mse).item()
        assert psnr > 25.0, f"PSNR too low: {psnr:.2f} dB"

    def test_quality_metrics(self, model, test_image):
        """Test that quality metrics are within expected range."""
        with torch.no_grad():
            out = model.compress_wavefront(test_image)
            rec = model.decompress_wavefront(out['strings'], out['shape'])
        
        # Calculate PSNR
        mse = F.mse_loss(rec['x_hat'], test_image)
        psnr = 10 * torch.log10(1 / mse).item()
        
        # Calculate BPP
        num_pixels = test_image.size(2) * test_image.size(3)
        total_bytes = sum(len(s) for s in out['strings'][0]) + sum(len(s) for s in out['strings'][1])
        bpp = total_bytes * 8 / num_pixels
        
        # Quality should be reasonable for a trained model
        assert psnr > 25.0, f"PSNR too low: {psnr:.2f} dB"
        assert psnr < 45.0, f"PSNR unexpectedly high: {psnr:.2f} dB"
        assert bpp > 0.1, f"BPP too low: {bpp:.4f}"
        assert bpp < 2.0, f"BPP too high: {bpp:.4f}"
        
        print(f"\nQuality metrics: PSNR={psnr:.2f} dB, BPP={bpp:.4f}")

    def test_comparison_with_original(self, model, test_image):
        """Test that wavefront produces comparable quality to original."""
        with torch.no_grad():
            # Wavefront compression
            out_wf = model.compress_wavefront(test_image)
            rec_wf = model.decompress_wavefront(out_wf['strings'], out_wf['shape'])
            
            # Original compression
            out_orig = model.compress(test_image)
            rec_orig = model.decompress(out_orig['strings'], out_orig['shape'])
        
        # Calculate metrics
        mse_wf = F.mse_loss(rec_wf['x_hat'], test_image)
        mse_orig = F.mse_loss(rec_orig['x_hat'], test_image)
        psnr_wf = 10 * torch.log10(1 / mse_wf).item()
        psnr_orig = 10 * torch.log10(1 / mse_orig).item()
        
        num_pixels = test_image.size(2) * test_image.size(3)
        bpp_wf = (sum(len(s) for s in out_wf['strings'][0]) + 
                  sum(len(s) for s in out_wf['strings'][1])) * 8 / num_pixels
        bpp_orig = (sum(len(s) for s in out_orig['strings'][0]) + 
                    sum(len(s) for s in out_orig['strings'][1])) * 8 / num_pixels
        
        # Quality should be very similar (within 0.1 dB for PSNR, 1% for BPP)
        psnr_diff = abs(psnr_wf - psnr_orig)
        bpp_diff_percent = abs(bpp_wf - bpp_orig) / bpp_orig * 100
        
        assert psnr_diff < 0.1, f"PSNR difference too large: {psnr_diff:.4f} dB"
        assert bpp_diff_percent < 1.0, f"BPP difference too large: {bpp_diff_percent:.2f}%"
        
        print(f"\nWavefront: PSNR={psnr_wf:.4f} dB, BPP={bpp_wf:.4f}")
        print(f"Original:  PSNR={psnr_orig:.4f} dB, BPP={bpp_orig:.4f}")
        print(f"Difference: PSNR={psnr_diff:.4f} dB, BPP={bpp_diff_percent:.2f}%")


class TestDiagonalIndexing:
    """Test diagonal indexing functionality."""

    def test_diagonal_cache(self, model):
        """Test that diagonal indices are properly cached."""
        device = next(model.parameters()).device
        
        # First call should populate cache
        indices1 = model._get_diag_indices(32, 48, device)
        
        # Second call should return cached result
        indices2 = model._get_diag_indices(32, 48, device)
        
        assert len(indices1) == len(indices2)
        for (h1, w1), (h2, w2) in zip(indices1, indices2):
            assert torch.equal(h1, h2)
            assert torch.equal(w1, w2)

    def test_diagonal_coverage(self, model):
        """Test that all pixels are covered by diagonals."""
        device = next(model.parameters()).device
        height, width = 32, 48
        
        indices = model._get_diag_indices(height, width, device)
        
        # Count total pixels from all diagonals
        total_pixels = sum(len(h) for h, w in indices)
        expected_pixels = height * width
        
        assert total_pixels == expected_pixels, \
            f"Pixel count mismatch: {total_pixels} vs {expected_pixels}"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
