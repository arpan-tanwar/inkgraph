"""Image comparison metrics (docs/architecture.md, section 6.3)."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from skimage.metrics import structural_similarity

DEFAULT_MIN_PSNR = 40.0
DEFAULT_MIN_SSIM = 0.995

_SSIM_WINDOW = 11
_REC709_LUMA = np.array([0.2126, 0.7152, 0.0722])

Pixels = NDArray[np.uint8] | NDArray[np.uint16]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    psnr: float
    ssim: float
    differing_pixels: int
    """Pixels where any channel differs, alpha included (PSNR and SSIM ignore alpha)."""
    max_difference: int
    """Largest absolute channel difference, alpha included, in code values."""
    passed: bool


def _check(expected: Pixels, actual: Pixels) -> int:
    """Validate a pair of images and return their maximum code value."""
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(
            f"images differ in shape or type: {expected.shape} {expected.dtype} "
            f"vs {actual.shape} {actual.dtype}"
        )
    if expected.ndim != 3 or expected.shape[2] not in (3, 4) or not expected.size:
        raise ValueError(f"expected a non-empty (H, W, 3 or 4) image, got {expected.shape}")
    if expected.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"expected uint8 or uint16 pixels, got {expected.dtype}")
    return int(np.iinfo(expected.dtype).max)


def psnr_rgb(expected: Pixels, actual: Pixels) -> float:
    """PSNR over RGB in dB; `math.inf` if the RGB channels are identical."""
    peak = _check(expected, actual)
    difference = expected[..., :3].astype(np.float64) - actual[..., :3]
    mse = float(np.mean(difference**2))
    return math.inf if mse == 0 else 10 * math.log10(peak**2 / mse)


def ssim_luma(expected: Pixels, actual: Pixels) -> float:
    """SSIM of Wang et al. (2004) on Rec. 709 luma: 11x11 Gaussian window, sigma 1.5."""
    peak = _check(expected, actual)
    if min(expected.shape[:2]) < _SSIM_WINDOW:
        raise ValueError(f"SSIM needs at least {_SSIM_WINDOW}x{_SSIM_WINDOW} pixels")
    return float(
        structural_similarity(  # type: ignore[no-untyped-call]
            expected[..., :3] @ _REC709_LUMA,
            actual[..., :3] @ _REC709_LUMA,
            gaussian_weights=True,
            use_sample_covariance=False,
            sigma=1.5,
            win_size=_SSIM_WINDOW,
            data_range=peak,
        )
    )


def compare_images(
    expected: Pixels,
    actual: Pixels,
    *,
    min_psnr: float = DEFAULT_MIN_PSNR,
    min_ssim: float = DEFAULT_MIN_SSIM,
) -> ComparisonResult:
    psnr = psnr_rgb(expected, actual)
    ssim = ssim_luma(expected, actual)
    difference = np.abs(expected.astype(np.int64) - actual)
    return ComparisonResult(
        psnr=psnr,
        ssim=ssim,
        differing_pixels=int(np.count_nonzero(difference.any(axis=2))),
        max_difference=int(difference.max()),
        passed=psnr >= min_psnr and ssim >= min_ssim,
    )
