import math

import numpy as np
import pytest
from numpy.typing import NDArray

from helpers import photo_image, solid_image
from inkgraph_cli.metrics import Pixels, compare_images, psnr_rgb, ssim_luma


def _as_depth(image: NDArray[np.uint8], depth: int) -> Pixels:
    return image if depth == 8 else image.astype(np.uint16) * 257


@pytest.mark.parametrize("depth", [8, 16])
def test_identical_images(depth: int) -> None:
    image = _as_depth(photo_image(64, 48), depth)
    result = compare_images(image, image.copy())
    assert result.psnr == math.inf
    assert result.ssim == 1.0
    assert (result.differing_pixels, result.max_difference, result.passed) == (0, 0, True)


@pytest.mark.parametrize(
    ("a", "peak"),
    [
        (np.full((16, 16, 4), 100, np.uint8), 255),
        (np.full((16, 16, 4), 100, np.uint16), 65535),
    ],
    ids=["uint8", "uint16"],
)
def test_known_mse_gives_exact_psnr(a: Pixels, peak: int) -> None:
    b = a.copy()
    b[..., :3] += 5  # MSE = 25
    assert psnr_rgb(a, b) == pytest.approx(10 * math.log10(peak**2 / 25), abs=1e-12)
    assert psnr_rgb(b, a) == psnr_rgb(a, b)  # no unsigned wraparound


def test_single_channel_error_is_averaged_over_rgb() -> None:
    a = solid_image(16, 16, (10, 10, 10))
    b = solid_image(16, 16, (13, 10, 10))  # MSE = 9 / 3
    assert psnr_rgb(a, b) == pytest.approx(10 * math.log10(255**2 / 3))


@pytest.mark.parametrize("depth", [8, 16])
def test_structural_changes_drop_ssim(depth: int) -> None:
    image = photo_image(96, 96)
    noise = np.random.default_rng(3).integers(-20, 21, image.shape)
    noisy = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)
    for changed in (np.roll(image, 3, axis=1), noisy):
        result = compare_images(_as_depth(image, depth), _as_depth(changed, depth))
        assert result.ssim < 0.995
        assert not result.passed


def test_ssim_matches_the_closed_form_on_flat_images() -> None:
    # With zero variance SSIM reduces to its luminance term.
    c1 = (0.01 * 255) ** 2
    expected = (2 * 100 * 120 + c1) / (100**2 + 120**2 + c1)
    a, b = solid_image(32, 32, (100, 100, 100)), solid_image(32, 32, (120, 120, 120))
    assert ssim_luma(a, b) == pytest.approx(expected)


def test_alpha_differences_are_counted() -> None:
    a = solid_image(16, 16, (1, 2, 3))
    b = a.copy()
    b[0, 0, 3] = 250
    result = compare_images(a, b)
    assert (result.psnr, result.differing_pixels, result.max_difference) == (math.inf, 1, 5)


def test_rejects_incomparable_images() -> None:
    a = solid_image(16, 16, (0, 0, 0))
    with pytest.raises(ValueError, match="differ in shape or type"):
        psnr_rgb(a, a[:8])
    with pytest.raises(ValueError, match="differ in shape or type"):
        psnr_rgb(a, a.astype(np.uint16))
    with pytest.raises(ValueError, match="11x11"):
        ssim_luma(a[:8], a[:8])
