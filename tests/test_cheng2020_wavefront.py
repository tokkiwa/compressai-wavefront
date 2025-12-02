"""Test suite for Cheng2020WaveFront model.

This module tests:
1. Correctness: Wavefront compress/decompress produces valid results
2. Consistency: Output matches expected quality metrics (PSNR, BPP)
3. Comparison with original: Quality is virtually identical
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

from wavefront_model import Cheng2020WaveFront


# Test configuration
TEST_IMAGE_PATH = os.environ.get(
    'TEST_IMAGE_PATH',
    '/root/shared_smurai/kodak/kodim01.png'
)
CHENG2020_CHECKPOINT_PATH = os.environ.get(
    'CHENG2020_CHECKPOINT_PATH',
    '/root/shared_smurai/cheng2020_attn-mse-3.pth.tar'
)

# Skip tests if resources are not available
SKIP_REASON_IMAGE = f"Test image not found at {TEST_IMAGE_PATH}"
SKIP_REASON_CHECKPOINT = f"Model checkpoint not found at {CHENG2020_CHECKPOINT_PATH}"


def load_test_image():
    """Load test image and convert to tensor."""
    if not os.path.exists(TEST_IMAGE_PATH):
        pytest.skip(SKIP_REASON_IMAGE)
    
    img = Image.open(TEST_IMAGE_PATH).convert('RGB')
    img_tensor = to_tensor(img).unsqueeze(0)
    return img_tensor


def load_cheng2020_model(device='cuda'):
    """Load pre-trained Cheng2020 model."""
    if not os.path.exists(CHENG2020_CHECKPOINT_PATH):
        pytest.skip(SKIP_REASON_CHECKPOINT)
    
    from compressai.zoo.pretrained import load_pretrained
    
    # Set deterministic mode
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # N=128 for this checkpoint
    model = Cheng2020WaveFront(N=128)
    checkpoint = torch.load(CHENG2020_CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(load_pretrained(checkpoint))
    model.to(device)
    model.eval()
    model.update()
    model._diag_cache.clear()
    model._flat_indices_cache.clear()
    return model


@pytest.fixture(scope='function')
def cheng2020_model():
    """Fixture for loading Cheng2020 model."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return load_cheng2020_model(device)


@pytest.fixture(scope='function')
def test_image():
    """Fixture for loading test image."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return load_test_image().to(device)


class TestCheng2020WaveFront:
    """Test class for Cheng2020WaveFront model."""

    def test_model_initialization(self):
        """Test model can be initialized."""
        model = Cheng2020WaveFront(N=128)
        assert model is not None
        assert hasattr(model, 'compress_wavefront')
        assert hasattr(model, 'decompress_wavefront')
        assert model.M == 128
        assert model.N == 128

    def test_compress_wavefront_output_format(self, cheng2020_model, test_image):
        """Test compress_wavefront returns correct output format."""
        with torch.no_grad():
            out = cheng2020_model.compress_wavefront(test_image)
        
        assert 'strings' in out
        assert 'shape' in out
        assert len(out['strings']) == 2  # y_strings and z_strings
        assert len(out['strings'][0]) == test_image.size(0)  # One per batch
        assert isinstance(out['strings'][0][0], bytes)
        assert isinstance(out['strings'][1][0], bytes)

    def test_decompress_wavefront_output_format(self, cheng2020_model, test_image):
        """Test decompress_wavefront returns correct output format."""
        with torch.no_grad():
            out = cheng2020_model.compress_wavefront(test_image)
            rec = cheng2020_model.decompress_wavefront(out['strings'], out['shape'])
        
        assert 'x_hat' in rec
        assert rec['x_hat'].shape == test_image.shape
        assert rec['x_hat'].min() >= 0.0
        assert rec['x_hat'].max() <= 1.0

    def test_roundtrip_consistency(self, cheng2020_model, test_image):
        """Test that compress-decompress round-trip produces consistent reconstruction."""
        with torch.no_grad():
            out = cheng2020_model.compress_wavefront(test_image)
            rec = cheng2020_model.decompress_wavefront(out['strings'], out['shape'])
        
        # Reconstruction should be valid (no NaN, within [0, 1])
        assert not torch.isnan(rec['x_hat']).any(), "Reconstruction contains NaN"
        assert rec['x_hat'].min() >= 0.0, "Reconstruction has values < 0"
        assert rec['x_hat'].max() <= 1.0, "Reconstruction has values > 1"
        
        # PSNR should be reasonable
        mse = F.mse_loss(rec['x_hat'], test_image)
        psnr = 10 * torch.log10(1 / mse).item()
        assert psnr > 25.0, f"PSNR too low: {psnr:.2f} dB"

    def test_quality_metrics(self, cheng2020_model, test_image):
        """Test that quality metrics are within expected range."""
        with torch.no_grad():
            out = cheng2020_model.compress_wavefront(test_image)
            rec = cheng2020_model.decompress_wavefront(out['strings'], out['shape'])
        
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
        
        print(f"\nCheng2020 Quality metrics: PSNR={psnr:.2f} dB, BPP={bpp:.4f}")

    def test_comparison_with_original(self, cheng2020_model, test_image):
        """Test that wavefront produces comparable quality to original."""
        with torch.no_grad():
            # Wavefront compression
            out_wf = cheng2020_model.compress_wavefront(test_image)
            rec_wf = cheng2020_model.decompress_wavefront(out_wf['strings'], out_wf['shape'])
            
            # Original compression
            out_orig = cheng2020_model.compress(test_image)
            rec_orig = cheng2020_model.decompress(out_orig['strings'], out_orig['shape'])
        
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
        
        print(f"\nCheng2020 Wavefront: PSNR={psnr_wf:.4f} dB, BPP={bpp_wf:.4f}")
        print(f"Cheng2020 Original:  PSNR={psnr_orig:.4f} dB, BPP={bpp_orig:.4f}")
        print(f"Difference: PSNR={psnr_diff:.4f} dB, BPP={bpp_diff_percent:.2f}%")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
