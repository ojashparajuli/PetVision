"""No-reference image quality measurements for PetVision.

Every measurement is computed on a single 8-bit grayscale image (OpenCV BT.601
luma: 0.299 R + 0.587 G + 0.114 B) at a fixed resolution, so values are
comparable across images of different sizes.

Resolution policy (default: downscale-only cap at 640 px)
---------------------------------------------------------
Images whose LONGER side exceeds 640 px are downscaled so the long side is
640 px (aspect ratio kept, no padding) with INTER_AREA, which averages pixels
and avoids aliasing. Images that are already 640 px or smaller are measured
at their native size and are never upscaled. 640 is the input size of our
YOLO11n evaluation (imgsz=640), so large photos are measured at roughly the
scale the detector sees.

Laplacian variance and the noise estimate are measured per pixel and are
therefore resolution-dependent. Upscaling is deliberately avoided: it
interpolates new pixels, which acts as a low-pass filter. On the 51 selected
COCO images smaller than 640 px (scale 1.05-1.28), upscaling to 640 with
INTER_LINEAR lowered the noise estimate of noisy images to about 0.2x and
Laplacian variance to about 0.2x, and reduced the noisy-vs-original noise
AUC from 0.999 to 0.943 (scripts/analyze_image_quality.py,
runs/image_quality/resolution_sensitivity.csv).

Consequences: all selected COCO images (long side 500-640 px) are measured at
native size, so per-pixel values of a 500 px and a 640 px image are not on
exactly the same scale. Downscaling a large photo averages noise away and
concentrates edges (lower noise, higher Laplacian variance) relative to the
same scene captured at 640 px. Use max_long_side=None for pure native
measurement, or upscale=True to force every image to exactly
max_long_side, but never compare values measured under different policies.

Measurements
------------
brightness          Mean gray level, 0-255.
contrast            Standard deviation of gray levels (RMS contrast), 0-127.5.
laplacian_variance  Variance of the 3x3 Laplacian response. Higher = more
                    high-frequency energy (sharper); lower = blurrier.
noise_sigma         Estimated standard deviation of additive white noise in gray
                    levels: a robust (median absolute deviation) estimate on
                    the response of Immerkaer's noise-estimation kernel
                        N = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
                        sigma = median(|I * N|) / (0.6745 * 6)
                    (6 = L2 norm of N, so white noise of sigma s gives a
                    response with standard deviation 6 s.)

See ImageQualityAnalyzer for the reasoning and limitations of each measure.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


DEFAULT_LONG_SIDE = 640
MIN_SIDE = 8  # smallest measured side that still gives meaningful statistics

# median(|X|) / 0.6745 estimates sigma for zero-mean Gaussian X
MAD_TO_SIGMA = 0.6745

# Immerkaer (1996) noise-estimation kernel and its L2 norm (sqrt(36) = 6)
NOISE_KERNEL = np.array([[1, -2, 1],
                         [-2, 4, -2],
                         [1, -2, 1]], dtype=np.float64)
NOISE_KERNEL_NORM = float(np.sqrt((NOISE_KERNEL ** 2).sum()))

# Largest absolute Immerkaer response on 8-bit input (255 * sum of |kernel|).
NOISE_MAX = 255 * 16


def _histogram_median(values, bins):
    """np.median of non-negative ints in [0, bins) via counting.

    Bit-identical to np.median (the two middle order statistics are exact
    integers and are averaged the same way), but O(n) with no sorting and no
    float64 copy of the data.
    """
    cumulative = np.cumsum(np.bincount(values, minlength=bins))
    n = int(values.size)
    low = int(np.searchsorted(cumulative, (n - 1) // 2, side="right"))
    high = int(np.searchsorted(cumulative, n // 2, side="right"))
    return (low + high) / 2


@dataclass(frozen=True)
class QualityMeasurements:
    brightness: float
    contrast: float
    laplacian_variance: float
    noise_sigma: float
    measured_width: int
    measured_height: int
    scale: float

    def as_dict(self):
        return asdict(self)


class ImageQualityAnalyzer:
    """Measure brightness, contrast, blur and noise of an image.

    Reasoning and limitations
    -------------------------
    Brightness (mean gray level)
        Simple, monotonic in exposure. It says nothing about how the light is
        distributed: a well-exposed night scene, a black cat on a dark sofa or
        a backlit pet against a bright window all have unusual means without
        being "too dark" or "too bright" for detection.

    Contrast (gray-level standard deviation)
        RMS contrast is the global spread of intensities. It is scaled
        together with brightness: darkening by a factor k multiplies it by k,
        so dark images also look low-contrast. A large uniform background
        (sky, wall, snow) lowers it on perfectly good photos, and it ignores
        local contrast, which is what CLAHE changes.

    Blur (variance of the Laplacian)
        The Laplacian responds to edges and fine texture; blur removes them, so
        its variance drops. Limitations: it scales with contrast squared (dark
        and low-contrast images look blurry), it rises sharply with noise
        (noisy images look extra sharp), it depends on scene content (a smooth
        close-up of fur vs a cluttered room), and it depends on resolution
        (see the module docstring). It is a relative measure, not an absolute
        "is blurred" test.

    Noise (median absolute response of Immerkaer's kernel)
        N is the difference of two Laplacians, so it cancels constant regions
        and linear gradients and responds mainly to pixel-level fluctuations;
        white noise passes through it with a known gain (6). Immerkaer (1996)
        averages |I * N|, which lets edges and texture leak in. Taking the
        median instead (as in Donoho's MAD estimator) ignores the minority of
        large edge/texture responses. On this dataset it had the smallest
        content leak of the variants we compared (median 1.5 on clean
        originals vs 2.2 for Donoho's Haar-HH MAD and 4.0 for the mean form)
        while recovering sigma=10 on flat and striped synthetic images within
        0.1. Limitations: the median of integer responses is quantized, so
        on 8-bit images measured at native size the estimate moves in steps
        of about 0.25 gray levels and very clean or smooth images can return
        exactly 0 (blurred images in particular). It assumes additive, white,
        roughly Gaussian, signal-independent noise.
        Fine texture (fur, grass, gravel) is still partly counted as noise;
        JPEG compression and blur suppress noise and lower the estimate;
        resizing correlates noise and lowers it; darkening scales noise down
        together with the signal; clipping at 0/255 reduces it; and the noise
        in a BGR image is reduced by the gray conversion (independent per
        channel noise sigma s becomes about 0.668 s in gray).

    General
        These are global, no-reference statistics of the whole image. They do
        not know where the pet is, cannot tell a degradation from a scene
        that is naturally dark, flat or soft, and interact with each other
        (one problem changes several measurements). Use them as features, not
        as independent diagnoses.
    """

    def __init__(self, max_long_side=DEFAULT_LONG_SIDE, upscale=False):
        if max_long_side is not None and (
                isinstance(max_long_side, bool) or
                not isinstance(max_long_side, (int, np.integer)) or
                max_long_side < MIN_SIDE):
            raise ValueError(
                f"max_long_side must be None or an integer >= {MIN_SIDE}"
            )
        if not isinstance(upscale, bool):
            raise ValueError("upscale must be True or False")
        if upscale and max_long_side is None:
            raise ValueError("upscale=True requires max_long_side")

        self.max_long_side = max_long_side
        self.upscale = upscale

    def measure(self, image):
        """Measure a BGR (H, W, 3) or grayscale (H, W) uint8 image.

        Statistics are computed straight from the 8-bit gray image: NumPy and
        OpenCV promote to float64 internally, so the explicit float64 copy of
        the whole image is unnecessary and every value is bit-identical.
        """
        gray, scale = self._prepare(image)

        return QualityMeasurements(
            brightness=float(gray.mean()),
            contrast=float(gray.std()),
            laplacian_variance=self.laplacian_variance(gray),
            noise_sigma=self.noise_sigma(gray),
            measured_width=int(gray.shape[1]),
            measured_height=int(gray.shape[0]),
            scale=float(scale),
        )

    def measure_file(self, path):
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"Could not decode image: {path}")

        return self.measure(image)

    @staticmethod
    def laplacian_variance(gray):
        return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var())

    @staticmethod
    def noise_sigma(gray):
        if gray.dtype != np.uint8:  # general (float) input: original path
            response = cv2.filter2D(gray, cv2.CV_64F, NOISE_KERNEL)[1:-1, 1:-1]
            return float(
                np.median(np.abs(response)) / (MAD_TO_SIGMA * NOISE_KERNEL_NORM)
            )
        # Immerkaer responses of 8-bit pixels are integers in [-4080, 4080]:
        # exact in int16, so the median is read from a histogram in O(n)
        # instead of partially sorting a float64 copy of the image.
        # Drop the 1-pixel border so no response depends on padding.
        response = cv2.filter2D(gray, cv2.CV_16S, NOISE_KERNEL)[1:-1, 1:-1]
        median = _histogram_median(np.abs(response).ravel(), bins=NOISE_MAX + 1)
        return float(median / (MAD_TO_SIGMA * NOISE_KERNEL_NORM))

    def _prepare(self, image):
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a numpy array")
        if image.dtype != np.uint8:
            raise TypeError(f"Image must be uint8, got {image.dtype}")
        if image.size == 0:
            raise ValueError("Image is empty")

        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            raise ValueError(
                f"Expected (H, W, 3) BGR or (H, W) grayscale, got {image.shape}"
            )

        height, width = gray.shape
        scale = 1.0

        long_side = max(height, width)
        needs_resize = self.max_long_side is not None and (
            long_side > self.max_long_side or
            (self.upscale and long_side < self.max_long_side)
        )

        if needs_resize:
            scale = self.max_long_side / long_side
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            gray = cv2.resize(gray, size, interpolation=interpolation)

        if min(gray.shape) < MIN_SIDE:
            raise ValueError(
                f"Image too small to measure: {gray.shape[1]}x{gray.shape[0]} "
                f"after resizing (minimum side {MIN_SIDE})"
            )

        return gray, scale
