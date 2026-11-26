"""Conservative, rule-based choice between no enhancement, CLAHE and sharpening.

Only the two enhancements that improved YOLO11n mAP in our COCO robustness
experiment are available (runs/coco_robustness/robustness_results.csv):

    low contrast -> CLAHE        mAP50 0.798 -> 0.858
    blurred      -> sharpening   mAP50 0.639 -> 0.665

Gamma correction (dark) and denoising (noisy) did not help, so dark and noisy
images are deliberately left unenhanced.

Decision rules (evaluated on ImageQualityAnalyzer measurements):

    flags
        flat          contrast < min_contrast
        dark          brightness < dark_brightness
        noisy         noise_sigma / contrast > max_relative_noise
        low_contrast  contrast < low_contrast
        blurry        laplacian_variance / contrast^2 < blur_sharpness

    action (first matching rule wins)
        1. flat                      -> none  (blur/noise ratios unreliable)
        2. dark                      -> none  (no validated enhancement; also
                                               lowers contrast and sharpness)
        3. noisy (if gate enabled)   -> none  (CLAHE/sharpening amplify noise)
        4. low_contrast and blurry   -> none  (ambiguous: several problems)
        5. low_contrast              -> CLAHE
        6. blurry                    -> sharpen
        7. otherwise                 -> none

Laplacian variance is divided by contrast squared because a pure intensity
scaling by k multiplies Laplacian variance by k^2 and contrast by k: the ratio
removes the effect of darkening and contrast reduction (on our data dark and
low-contrast images had the same ratio distribution as the originals, AUC
0.51) while blurred images stayed fully separated. Noise is likewise judged
relative to contrast, i.e. relative to the signal CLAHE would stretch.

Default thresholds were derived from the development split of the selected
COCO images by scripts/derive_enhancement_policy.py; see that script and
runs/adaptive_enhancement/ for the derivation. They are calibrated on whole
images (long side 500-640 px, measured at native size) and on our synthetic
degradations, not on crops or real-world degradations.

The module is independent of YOLO and ResNet. To get matching original and
enhanced animal crops later, process the full image once and crop the same
bounding box from result.original and result.image; both always have the
input's dimensions.
"""

import math
from dataclasses import dataclass, fields
from enum import Enum

import numpy as np

from src.preprocessing.image_enhancer import ImageEnhancer
from src.preprocessing.image_quality import (
    ImageQualityAnalyzer,
    QualityMeasurements,
)


class Enhancement(str, Enum):
    NONE = "none"
    CLAHE = "clahe"
    SHARPEN = "sharpen"


@dataclass(frozen=True)
class EnhancementThresholds:
    """Decision thresholds. Defaults: see scripts/derive_enhancement_policy.py."""

    dark_brightness: float = 61.4
    low_contrast: float = 29.3
    blur_sharpness: float = 0.0141
    # Relative-noise gate. None = disabled (the derivation selected it off:
    # on our data it only lowered CLAHE recall). Set a value such as 0.158
    # (1st percentile of noise/contrast of our noisy images) to refuse
    # enhancement of images with high noise relative to their contrast.
    max_relative_noise: float | None = None
    # Numerical safety floor, not tuned: below it the image is almost uniform
    # and the contrast-normalised ratios are dominated by quantization.
    min_contrast: float = 5.0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name == "max_relative_noise":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{field.name} must be a finite positive number, got {value!r}"
                )
        if self.dark_brightness >= 255:
            raise ValueError("dark_brightness must be below 255")
        if self.min_contrast >= self.low_contrast:
            raise ValueError("min_contrast must be below low_contrast")


@dataclass(frozen=True)
class EnhancementDecision:
    action: Enhancement
    flags: tuple
    reasons: tuple
    normalized_sharpness: float | None   # laplacian_variance / contrast^2
    relative_noise: float | None         # noise_sigma / contrast

    @property
    def reasoning(self):
        return " ".join(self.reasons)


@dataclass(frozen=True)
class EnhancementResult:
    original: np.ndarray        # copy of the input, never modified
    image: np.ndarray           # processed image (a copy when action is none)
    action: Enhancement
    measurements: QualityMeasurements
    decision: EnhancementDecision

    @property
    def reasoning(self):
        return self.decision.reasoning


ENHANCERS = {
    Enhancement.CLAHE: ImageEnhancer.clahe,
    Enhancement.SHARPEN: ImageEnhancer.sharpen,
}


class AdaptiveEnhancer:

    def __init__(self, thresholds=None, analyzer=None):
        self.thresholds = thresholds or EnhancementThresholds()
        self.analyzer = analyzer or ImageQualityAnalyzer()

        if not isinstance(self.thresholds, EnhancementThresholds):
            raise TypeError("thresholds must be an EnhancementThresholds")
        if not isinstance(self.analyzer, ImageQualityAnalyzer):
            raise TypeError("analyzer must be an ImageQualityAnalyzer")

    def process(self, image):
        """Measure a BGR uint8 image, choose an enhancement and apply it."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a numpy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a (H, W, 3) BGR image, got {image.shape}")

        original = image.copy()
        measurements = self.analyzer.measure(original)  # validates dtype/size
        decision = self.decide(measurements)

        enhance = ENHANCERS.get(decision.action)
        processed = enhance(original) if enhance else original.copy()

        if processed.shape != original.shape or processed.dtype != original.dtype:
            raise RuntimeError("Enhancement changed image shape or dtype")

        return EnhancementResult(original, processed, decision.action,
                                 measurements, decision)

    def decide(self, measurements):
        """Choose an enhancement from quality measurements alone."""
        if not isinstance(measurements, QualityMeasurements):
            raise TypeError("measurements must be QualityMeasurements")

        b = measurements.brightness
        c = measurements.contrast
        lap = measurements.laplacian_variance
        noise = measurements.noise_sigma

        for name, value in (("brightness", b), ("contrast", c),
                            ("laplacian_variance", lap), ("noise_sigma", noise)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}: {value!r}")

        t = self.thresholds
        flags, reasons = [], []

        flat = c < t.min_contrast
        if flat:
            sharpness = noise_ratio = None
            flags.append("flat")
            reasons.append(
                f"Contrast {c:.2f} is below the safety floor {t.min_contrast}; "
                "the image is nearly uniform, so blur and noise ratios are "
                "not reliable."
            )
        else:
            sharpness = lap / c ** 2
            noise_ratio = noise / c

        dark = b < t.dark_brightness
        noisy = (not flat and t.max_relative_noise is not None and
                 noise_ratio > t.max_relative_noise)
        low_contrast = c < t.low_contrast
        blurry = not flat and sharpness < t.blur_sharpness

        if dark:
            flags.append("dark")
            reasons.append(
                f"Brightness {b:.1f} < {t.dark_brightness}: dark. Gamma "
                "correction did not improve detection, and darkness also "
                "lowers contrast and sharpness, so no enhancement is applied."
            )
        if noisy:
            flags.append("noisy")
            reasons.append(
                f"Noise/contrast {noise_ratio:.3f} > {t.max_relative_noise}: "
                "noisy. CLAHE and sharpening would amplify the noise, and "
                "denoising did not improve detection."
            )
        if low_contrast:
            flags.append("low_contrast")
            reasons.append(f"Contrast {c:.1f} < {t.low_contrast}: low contrast.")
        if blurry:
            flags.append("blurry")
            reasons.append(
                f"Laplacian variance/contrast^2 {sharpness:.4f} < "
                f"{t.blur_sharpness}: blurry."
            )

        if flat or dark or noisy:
            action = Enhancement.NONE
        elif low_contrast and blurry:
            action = Enhancement.NONE
            reasons.append(
                "Ambiguous: both low contrast and blur were detected, so no "
                "enhancement is applied."
            )
        elif low_contrast:
            action = Enhancement.CLAHE
            reasons.append("Applying CLAHE.")
        elif blurry:
            action = Enhancement.SHARPEN
            reasons.append("Applying sharpening.")
        else:
            action = Enhancement.NONE
            reasons.append("No quality problem detected.")

        return EnhancementDecision(action, tuple(flags), tuple(reasons),
                                   sharpness, noise_ratio)
