"""Conservative V2 adaptive enhancement policy.

V1 is intentionally kept in ``adaptive_enhancer.py``.  V2 adds a stricter
+confidence margin around the quality boundaries, refuses noisy/ambiguous
images, and uses lower-strength CLAHE and unsharp masking.

The defaults are policy parameters, not detector results.  They are selected
by ``scripts/derive_adaptive_v2_policy.py`` from the original development
partition only; no degraded, external, validation, dog, or cat test images
are used by that script.
"""

import math
from dataclasses import dataclass, fields
from enum import Enum

import cv2
import numpy as np

from src.preprocessing.image_quality import ImageQualityAnalyzer, QualityMeasurements


class EnhancementV2(str, Enum):
    NONE = "none"
    CLAHE = "clahe"
    SHARPEN = "sharpen"


@dataclass(frozen=True)
class EnhancementV2Thresholds:
    """Strict V2 gates.  Values are frozen by the development-only derivation."""

    dark_brightness: float = 68.0
    low_contrast: float = 25.0
    blur_sharpness: float = 0.0100
    max_relative_noise: float = 0.120
    ambiguity_margin: float = 0.15
    min_contrast: float = 5.0
    clahe_clip_limit: float = 1.5
    sharpen_amount: float = 0.25
    # Weight of the CLAHE result when blended into L. Previously CLAHE reused
    # sharpen_amount for this; 0.25 keeps the frozen V2 output unchanged.
    clahe_blend: float = 0.25

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be finite and positive")
        if self.dark_brightness >= 255:
            raise ValueError("dark_brightness must be below 255")
        if self.min_contrast >= self.low_contrast:
            raise ValueError("min_contrast must be below low_contrast")
        if self.ambiguity_margin >= 1:
            raise ValueError("ambiguity_margin must be below 1")
        if self.sharpen_amount > 1:
            raise ValueError("sharpen_amount must be at most 1")
        if self.clahe_blend > 1:
            raise ValueError("clahe_blend must be at most 1")


@dataclass(frozen=True)
class EnhancementV2Decision:
    action: EnhancementV2
    flags: tuple
    reasons: tuple
    normalized_sharpness: float | None
    relative_noise: float | None

    @property
    def reasoning(self):
        return " ".join(self.reasons)


@dataclass(frozen=True)
class EnhancementV2Result:
    original: np.ndarray
    image: np.ndarray
    action: EnhancementV2
    measurements: QualityMeasurements
    decision: EnhancementV2Decision

    @property
    def reasoning(self):
        return self.decision.reasoning


class AdaptiveEnhancerV2:
    """Apply enhancement only when one quality problem is unambiguous."""

    def __init__(self, thresholds=None, analyzer=None):
        self.thresholds = thresholds or EnhancementV2Thresholds()
        self.analyzer = analyzer or ImageQualityAnalyzer()
        if not isinstance(self.thresholds, EnhancementV2Thresholds):
            raise TypeError("thresholds must be EnhancementV2Thresholds")
        if not isinstance(self.analyzer, ImageQualityAnalyzer):
            raise TypeError("analyzer must be ImageQualityAnalyzer")

    def process(self, image):
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a numpy array")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a uint8 (H, W, 3) BGR image, got {image.shape}")
        original = image.copy()
        measurements = self.analyzer.measure(original)
        decision = self.decide(measurements)
        if decision.action is EnhancementV2.CLAHE:
            processed = self._clahe(original)
        elif decision.action is EnhancementV2.SHARPEN:
            processed = self._sharpen(original)
        else:
            processed = original.copy()
        if processed.shape != original.shape or processed.dtype != original.dtype:
            raise RuntimeError("Enhancement changed image shape or dtype")
        return EnhancementV2Result(original, processed, decision.action,
                                   measurements, decision)

    def decide(self, measurements):
        if not isinstance(measurements, QualityMeasurements):
            raise TypeError("measurements must be QualityMeasurements")
        b, c, lap, noise = (measurements.brightness, measurements.contrast,
                            measurements.laplacian_variance,
                            measurements.noise_sigma)
        if any(not math.isfinite(v) or v < 0 for v in (b, c, lap, noise)):
            raise ValueError("quality measurements must be finite and non-negative")
        t = self.thresholds
        flags, reasons = [], []
        if c <= t.min_contrast:
            flags.append("flat")
            return EnhancementV2Decision(
                EnhancementV2.NONE, tuple(flags),
                (f"Contrast {c:.2f} is below the safety floor; quality is ambiguous.",),
                None, None)
        sharpness = lap / c ** 2
        relative_noise = noise / c
        low = c < t.low_contrast
        blur = sharpness < t.blur_sharpness
        dark = b < t.dark_brightness
        noisy = relative_noise > t.max_relative_noise
        near_low = abs(c - t.low_contrast) / t.low_contrast < t.ambiguity_margin
        near_blur = abs(sharpness - t.blur_sharpness) / t.blur_sharpness < t.ambiguity_margin
        if dark: flags.append("dark")
        if noisy: flags.append("noisy")
        if low: flags.append("low_contrast")
        if blur: flags.append("blurry")
        if near_low: flags.append("low_contrast_boundary")
        if near_blur: flags.append("blur_boundary")
        if dark or noisy or (low and blur) or (near_low and low) or (near_blur and blur):
            reasons.append("No enhancement: dark, noisy, or ambiguous quality signal.")
            action = EnhancementV2.NONE
        elif low:
            reasons.append("Unambiguous low contrast; applying low-strength CLAHE.")
            action = EnhancementV2.CLAHE
        elif blur:
            reasons.append("Unambiguous blur; applying controlled sharpening.")
            action = EnhancementV2.SHARPEN
        else:
            reasons.append("No sufficiently strong quality problem detected.")
            action = EnhancementV2.NONE
        return EnhancementV2Decision(action, tuple(flags), tuple(reasons),
                                     sharpness, relative_noise)

    def _clahe(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        # Only L changes, so work on one contiguous channel and write it back
        # in place rather than splitting and re-merging all three channels.
        l = np.ascontiguousarray(lab[:, :, 0])
        enhanced = cv2.createCLAHE(clipLimit=self.thresholds.clahe_clip_limit,
                                   tileGridSize=(8, 8)).apply(l)
        # Blend instead of replacing L, limiting halos and over-contrast.
        lab[:, :, 0] = cv2.addWeighted(l, 1 - self.thresholds.clahe_blend,
                                       enhanced, self.thresholds.clahe_blend, 0)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _sharpen(self, image):
        blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
        return cv2.addWeighted(image, 1.0 + self.thresholds.sharpen_amount,
                               blurred, -self.thresholds.sharpen_amount, 0)
