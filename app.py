"""Premium Streamlit UI for the real PetVision pipeline."""
from __future__ import annotations

import base64, csv, html, io, json, os
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
import streamlit as st
import streamlit.components.v1 as components
from src.petvision_pipeline import DetectionError, InvalidImageError, ModelLoadError, PetVisionPipeline
from src.preprocessing.adaptive_enhancer import AdaptiveEnhancer
from src.gradcam import generate_gradcam_for_classifier
from src.breed_classifier import file_sha256

ROOT = Path(__file__).resolve().parent
PETVISION_ROOT = Path(os.getenv("PETVISION_SOURCE_ROOT", ROOT))
SAMPLE_IMAGES = {
    "Single dog": PETVISION_ROOT / "test_images" / "guess.jpeg",
    "Single cat": PETVISION_ROOT / "test_images" / "guess_cat.jpg",
    "Multiple pets": PETVISION_ROOT / "data" / "samples" / "multiple_pets.png",
    "No pets": PETVISION_ROOT / "data" / "coco_external" / "images" / "000000232088.jpg",
    "Poor quality": PETVISION_ROOT / "data" / "degraded" / "cat_low_contrast.png",
}
NAV_ITEMS = {"home": ("01", "Home / Analyze"), "lab": ("02", "Image Quality Lab"), "how": ("03", "How It Works"), "performance": ("04", "Model Performance"), "about": ("05", "About PetVision")}
MODE_CONFIG = {
    "Standard": {"adaptive": False, "policy": "v1"},
    "Adaptive V1": {"adaptive": True, "policy": "v1"},
    "Adaptive V2": {"adaptive": True, "policy": "v2"},
}
REJECTION_POLICY_PATH = ROOT / "docs" / "rejection_results" / "policy_v2.json"
EXTENSIONS = {"Unknown-animal rejection": "Available only when the frozen benchmark configuration matches the runtime.", "Adaptive enhancement V2": "Available with the frozen V2 policy.", "Grad-CAM explanations": "Optional heatmaps for the actual selected classifier and animal crop."}
VERIFIED_ROWS = [
    {"species": "Dog", "scope": "Oracle species", "mode": "A", "top1": 72.85, "top3": 90.38, "n": 8523, "latency": 5.83, "note": "Known species; full-image classifier baseline."},
    {"species": "Dog", "scope": "End-to-end", "mode": "B · Standard", "top1": 61.19, "top3": 75.92, "n": 8523, "latency": 21.13, "note": "YOLO routing and original-image crop."},
    {"species": "Dog", "scope": "End-to-end", "mode": "C · Adaptive V1", "top1": 61.07, "top3": 75.83, "n": 8523, "latency": 26.17, "note": "Frozen V1 enhancement, YOLO routing and original-image crop."},
    {"species": "Cat", "scope": "Oracle species", "mode": "A", "top1": 52.43, "top3": 76.06, "n": 5260, "latency": 7.29, "note": "Known species; full-image classifier baseline."},
    {"species": "Cat", "scope": "End-to-end", "mode": "B · Standard", "top1": 48.04, "top3": 70.32, "n": 5260, "latency": 27.80, "note": "YOLO routing and original-image crop."},
    {"species": "Cat", "scope": "End-to-end", "mode": "C · Adaptive V1", "top1": 47.49, "top3": 69.54, "n": 5260, "latency": 30.34, "note": "Frozen V1 enhancement, YOLO routing and original-image crop."},
    {"species": "Combined", "scope": "Oracle species", "mode": "A", "top1": 65.06, "top3": 84.92, "n": 13783, "latency": 6.38, "note": "Dog and cat content-disjoint held-out images."},
    {"species": "Combined", "scope": "End-to-end", "mode": "B · Standard", "top1": 56.17, "top3": 73.79, "n": 13783, "latency": 23.68, "note": "Dog and cat content-disjoint held-out images."},
    {"species": "Combined", "scope": "End-to-end", "mode": "C · Adaptive V1", "top1": 55.89, "top3": 73.43, "n": 13783, "latency": 27.76, "note": "Dog and cat content-disjoint held-out images."},
]
VERIFIED_DETECTION = [
    {"mode": "Standard", "species_accuracy": 84.44, "no_detection": 12.87, "precision": 72.65, "recall": 61.03, "f1": 64.97, "latency": 21.13},
    {"mode": "Adaptive", "species_accuracy": 84.32, "no_detection": 12.96, "precision": 72.56, "recall": 60.91, "f1": 64.88, "latency": 26.17},
]
VERIFIED_CAT_CLASSIFIERS = [
    {"Classifier": "Baseline", "Scope": "Classifier-only / oracle species", "Top-1": "52.43%", "Top-3": "76.06%", "Macro F1": "24.47%", "Weighted F1": "47.91%", "Images": 5260, "Source": "Original verified baseline evaluation"},
    {"Classifier": "Optimized A2", "Scope": "Classifier-only / oracle species", "Top-1": "53.31%", "Top-3": "76.25%", "Macro F1": "30.94%", "Weighted F1": "51.79%", "Images": 5260, "Source": "Saved A2 held-out evaluation; not independently retrained"},
]

def model_paths(cat_classifier: str = "Baseline") -> dict[str, Path]:
    cat_dir = ROOT / "models" / "cats" / ("optimized" if cat_classifier == "Optimized A2" else "")
    return {"detector": Path(os.getenv("PETVISION_DETECTOR_CHECKPOINT", ROOT / "models/yolo11n.pt")), "cat": Path(os.getenv("PETVISION_CAT_CHECKPOINT", cat_dir / "best_model.pth")), "dog": Path(os.getenv("PETVISION_DOG_CHECKPOINT", ROOT / "models/dogs/best_model.pth"))}

def rejection_policy() -> dict | None:
    if not REJECTION_POLICY_PATH.is_file():
        return None
    return json.loads(REJECTION_POLICY_PATH.read_text(encoding="utf-8"))

def resolve_device(selection: str) -> str:
    if selection == "Auto":
        return "cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    if selection == "GPU (CUDA)":
        return "cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    return "cpu"

def device_description(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        index = int(device.split(":", 1)[1]) if ":" in device else 0
        return f"{device} · {torch.cuda.get_device_name(index)}"
    return "cpu · CPU"

def rejection_compatible(mode: str, device: str) -> tuple[bool, str]:
    policy = rejection_policy()
    if policy is None:
        return False, "The frozen rejection policy artifact is unavailable."
    context = policy.get("context", {})
    if context.get("adaptive") is not MODE_CONFIG[mode]["adaptive"]:
        return False, "The frozen rejection benchmark was collected with Standard (no adaptive enhancement)."
    if context.get("device") != device:
        return False, f"The frozen rejection benchmark requires {context.get('device')}; selected runtime is {device}."
    return True, ""

def rejection_model_compatible(cat_classifier: str, paths: dict[str, Path]) -> tuple[bool, str]:
    if cat_classifier != "Baseline":
        return False, "The frozen rejection thresholds were calibrated with the baseline cat checkpoint; disable rejection or select Baseline."
    expected = (rejection_policy() or {}).get("context", {}).get("models", {}).get("cat", {}).get("checkpoint")
    if not paths["cat"].is_file():
        return False, f"The selected baseline cat checkpoint is missing: {paths['cat']}"
    if expected and file_sha256(paths["cat"]) != expected:
        return False, "The selected baseline cat checkpoint does not match the frozen rejection policy provenance."
    return True, ""

@st.cache_resource(show_spinner="Loading PetVision models...")
def load_pipeline(confidence: float, detector_checkpoint: str, cat_checkpoint: str,
                  dog_checkpoint: str, mode: str, rejection_enabled: bool,
                  device: str) -> PetVisionPipeline:
    paths = {"detector": Path(detector_checkpoint), "cat": Path(cat_checkpoint), "dog": Path(dog_checkpoint)}
    return PetVisionPipeline(
        detector_model_path=paths["detector"], detection_confidence=confidence,
        detector_device=device, classifier_device=device,
        classifier_model_paths={"cat": paths["cat"], "dog": paths["dog"]},
        adaptive_enhancement=MODE_CONFIG[mode]["adaptive"],
        enhancement_policy=MODE_CONFIG[mode]["policy"],
        rejection_policy=rejection_policy() if rejection_enabled else None,
    )

def bgr_from_upload(uploaded_file) -> np.ndarray:
    # Honour the EXIF orientation tag (phone photos), as cv2.imread does for samples.
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

def sample_thumbnail(path: Path, size: tuple[int, int] = (640, 480)) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    target_ratio, image_ratio = size[0] / size[1], image.width / image.height
    if image_ratio > target_ratio:
        width = int(image.height * target_ratio); left = (image.width - width) // 2; image = image.crop((left, 0, left + width, image.height))
    elif image_ratio < target_ratio:
        height = int(image.width / target_ratio); top = (image.height - height) // 2; image = image.crop((0, top, image.width, top + height))
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS))

def annotated_image(image_bgr: np.ndarray, detections: list[dict], selected_index: int | None = None) -> np.ndarray:
    canvas = image_bgr.copy(); colors = {"cat": (87, 191, 157), "dog": (237, 125, 62)}
    for index, item in enumerate(detections):
        x1, y1, x2, y2 = item["bbox"]; color = (255, 155, 56) if selected_index == index else colors.get(item["species"], (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 5 if selected_index == index else 3)
        label = f"{index + 1}  {item['species'].title()}  {item['detection_confidence']:.0%}"; (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .65, 2); top = max(0, y1 - th - 14)
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 16, y1), color, -1); cv2.putText(canvas, label, (x1 + 8, max(th + 2, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .65, (22, 29, 43), 2, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

def crop_rgb(image_bgr: np.ndarray, bbox: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox; return cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

def quality_rows(quality: dict | None) -> list[tuple[str, str]]:
    if not quality: return []
    return [("Brightness", f"{quality['brightness']:.1f} / 255"), ("Contrast", f"{quality['contrast']:.1f}"), ("Sharpness", f"{quality['laplacian_variance']:.1f}"), ("Noise estimate", f"{quality['noise_sigma']:.2f}"), ("Measured size", f"{quality['measured_width']} x {quality['measured_height']}")]

def image_data_uri(image_rgb: np.ndarray, max_side: int = 1500) -> str:
    image = Image.fromarray(image_rgb); image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS); buffer = io.BytesIO(); image.save(buffer, format="JPEG", quality=88); return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

def comparison_slider(original_rgb: np.ndarray, enhanced_rgb: np.ndarray) -> None:
    original_uri, enhanced_uri = image_data_uri(original_rgb), image_data_uri(enhanced_rgb)
    document = f'''<style>*{{box-sizing:border-box}}body{{margin:0;background:transparent;font-family:system-ui,sans-serif}}.compare{{position:relative;overflow:hidden;border-radius:22px;background:#17263d;box-shadow:0 14px 34px #19223329}}.compare img{{display:block;width:100%}}.after{{position:absolute;inset:0;overflow:hidden;width:50%}}.after img{{width:100%;max-width:none}}.divider{{position:absolute;top:0;bottom:0;left:50%;width:3px;background:#fff7e8}}.knob{{position:absolute;top:50%;left:50%;width:44px;height:44px;transform:translate(-50%,-50%);display:grid;place-items:center;border:3px solid #fff7e8;border-radius:50%;background:#e66f32;color:#fff;font-size:18px;box-shadow:0 4px 16px #0004}}.tag{{position:absolute;top:14px;padding:6px 10px;border-radius:999px;background:#fff7e8e8;color:#17263d;font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase}}.left{{left:14px}}.right{{right:14px}}input{{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;z-index:4}}</style><div class="compare"><img src="{original_uri}" alt="Original image"><div class="after" id="after"><img src="{enhanced_uri}" alt="Enhanced image"></div><div class="divider" id="divider"></div><div class="knob" id="knob">↔</div><div class="tag left">Original</div><div class="tag right">Enhanced</div><input id="range" type="range" min="0" max="100" value="50" aria-label="Compare original and enhanced images"></div><script>const r=document.getElementById('range'),a=document.getElementById('after'),d=document.getElementById('divider'),k=document.getElementById('knob');r.addEventListener('input',()=>{{const v=r.value+'%';a.style.width=v;d.style.left=v;k.style.left=v;}});</script>'''
    components.html(document, height=520, scrolling=False)

def apply_playground_transforms(image_bgr: np.ndarray, brightness: int, contrast: float, blur_sigma: float, noise: int) -> np.ndarray:
    transformed = np.clip(image_bgr.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    if blur_sigma > 0:
        kernel = max(3, int(round(blur_sigma * 6)) | 1); transformed = cv2.GaussianBlur(transformed, (kernel, kernel), blur_sigma)
    if noise > 0:
        transformed = np.clip(transformed.astype(np.int16) + np.random.default_rng(2026).normal(0, noise, transformed.shape), 0, 255).astype(np.uint8)
    return transformed

def inject_theme(dark: bool) -> None:
    bg, surface, ink, muted, sidebar = ("#111827", "#182840", "#f8fafc", "#b5c1d2", "#142238") if dark else ("#fbf4e8", "#fffdf8", "#17263d", "#5d6b7d", "#f4e6d5")
    st.markdown(f'''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');:root{{--bg:{bg};--surface:{surface};--ink:{ink};--muted:{muted};--orange:#e66f32;--line:rgba(23,38,61,.13);--shadow:0 18px 50px rgba(36,31,24,.10)}}.stApp{{background:var(--bg);color:var(--ink);font-family:'DM Sans',system-ui,sans-serif;font-size:16px;line-height:1.55}}.block-container{{max-width:1480px;padding:1.4rem 3.4rem 5rem}}#MainMenu,footer{{visibility:hidden}}h1,h2,h3,h4{{font-family:'Space Grotesk',sans-serif!important;color:var(--ink)!important;letter-spacing:-.035em}}p,label,.stCaption{{color:var(--ink)}}.stCaption,.footnote{{font-size:14px!important;color:var(--muted)!important;line-height:1.5}}[data-testid="stSidebar"]{{background:{sidebar};border-right:1px solid var(--line)}}[data-testid="stSidebar"] .stButton>button{{justify-content:flex-start;text-align:left;border:1px solid transparent;background:transparent;color:var(--ink);box-shadow:none;font-size:15px;min-height:48px}}[data-testid="stSidebar"] .stButton>button:hover{{background:#e66f321f;border-color:#e66f3240;transform:translateX(3px)}}[data-testid="stSidebar"] .stButton>button[kind="primary"]{{background:var(--orange);color:#fffaf2;box-shadow:0 8px 20px #e66f3238}}.brand{{display:flex;align-items:center;gap:12px;margin-bottom:1rem}}.brand-mark{{width:44px;height:44px;display:grid;place-items:center;border-radius:15px;background:linear-gradient(135deg,#e66f32,#f3a15d);box-shadow:0 8px 18px #e66f3245}}.brand-name{{font:700 1.35rem 'Space Grotesk'}}.brand-name span{{color:var(--orange)}}.hero{{position:relative;overflow:hidden;padding:3.1rem 3.2rem;border:1px solid var(--line);border-radius:32px;background:linear-gradient(135deg,{surface} 0%,{('#243654' if dark else '#f9dfc2')} 100%);box-shadow:var(--shadow)}}.hero-copy{{max-width:720px;color:var(--muted)!important;font-size:18px;line-height:1.65}}.eyebrow{{color:var(--orange)!important;font-size:13px;font-weight:800;letter-spacing:.13em;text-transform:uppercase}}.card,[data-testid="stVerticalBlockBorderWrapper"]{{border:1px solid var(--line);border-radius:22px;background:var(--surface);box-shadow:var(--shadow);transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}}.card{{padding:1.25rem 1.4rem}}.mini-label{{color:var(--muted);text-transform:uppercase;letter-spacing:.1em;font-size:12px;font-weight:700}}.pill{{display:inline-block;padding:5px 10px;border-radius:999px;font-size:12px;font-weight:800;margin:0 4px 4px 0}}.pill.orange{{background:#fde1c8;color:#a74a1d}}.pill.green{{background:#d9f2e7;color:#1c7559}}.pill.blue{{background:#dce8fa;color:#31527f}}.section-kicker{{display:flex;align-items:center;gap:.65rem;margin:2.1rem 0 1rem}}.section-kicker:after{{content:'';height:1px;background:var(--line);flex:1}}.stage{{padding:1rem;border-radius:18px;background:var(--surface);border:1px solid var(--line)}}.stage-num{{color:var(--orange);font:700 1.35rem 'Space Grotesk'}}.stage-copy{{color:var(--muted);font-size:14px;line-height:1.45}}.stButton>button,.stDownloadButton>button{{min-height:44px;border-radius:13px;border:1px solid var(--line);background:var(--surface);color:var(--ink)!important;font-weight:700;font-size:15px;transition:all .2s ease;box-shadow:0 3px 10px #3226180d}}.stButton>button:hover,.stDownloadButton>button:hover{{border-color:var(--orange);transform:translateY(-2px);box-shadow:0 8px 18px #e66f3228}}.stButton>button[kind="primary"]{{background:var(--orange);color:#fffaf2!important;border-color:var(--orange)}}button:focus-visible,input:focus-visible{{outline:3px solid #f3a15d!important;outline-offset:3px}}div[data-testid="stFileUploaderDropzone"]{{border:1.5px dashed var(--orange);border-radius:22px;background:{('#182840' if dark else '#fffdf8')};min-height:130px}}div[data-testid="stFileUploaderDropzone"] *{{color:var(--ink)!important}}[data-testid="stMetric"]{{background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:1rem;box-shadow:var(--shadow)}}[data-testid="stMetricValue"]{{font-family:'Space Grotesk'}}.stProgress>div>div>div>div{{background:linear-gradient(90deg,#e66f32,#f3a15d)}}@media(max-width:800px){{.block-container{{padding:1rem 1rem 3rem}}.hero{{padding:2rem 1.4rem;border-radius:24px}}h1{{font-size:2.65rem!important}}}}
 .hero:after{{content:'+';position:absolute;right:2.3rem;top:1.5rem;color:var(--orange);opacity:.5;font-size:1.6rem}}.card:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover{{transform:translateY(-3px);box-shadow:0 24px 54px #241f1826;border-color:#e66f3280}}.sample-card-title{{font:700 15px 'Space Grotesk';margin:.65rem 0 .15rem}}.sample-status{{min-height:1.4rem;color:var(--orange);font-size:13px;font-weight:700;margin-bottom:.35rem}}.stage-row{{display:flex;gap:.7rem;flex-wrap:wrap;margin:1.2rem 0}}.stage:hover{{transform:translateY(-3px);border-color:var(--orange)}}.stage-title{{font-weight:700;margin-top:.25rem}} .big-number{{font:700 2rem 'Space Grotesk'}}
/* Centralized theme contract. Streamlit and BaseWeb selectors are explicit to prevent inherited component colors. */
:root{{--control-bg:{surface};--control-ink:{ink};--control-border:{'#42506a' if dark else '#b8a995'};--control-hover:{'#243654' if dark else '#f4e6d5'};--disabled-bg:{'#202c40' if dark else '#ece7df'};--disabled-border:{'#35445b' if dark else '#d5cec3'};--disabled-ink:{'#8290a5' if dark else '#857e75'};--menu-bg:{'#182840' if dark else '#fffdf8'};--menu-ink:{'#f8fafc' if dark else '#17263d'};--focus:#f3a15d;--control-shadow:0 3px 10px #3226180d;--menu-shadow:0 12px 30px #0004}}
header[data-testid="stHeader"]{{background:var(--bg)!important;border-bottom:1px solid var(--line)!important;box-shadow:none!important}}
header[data-testid="stHeader"] button,header[data-testid="stHeader"] svg{{color:var(--ink)!important;fill:var(--ink)!important}}
body,.stApp,[data-testid="stAppViewContainer"],section.main{{background:var(--bg)!important;color:var(--ink)!important}}
p,span,label,legend,small,li,div{{color:inherit}}
.brand-name,.brand-name span{{color:var(--ink)!important;font-size:1.35rem!important}}
.brand-name span{{color:var(--orange)!important}}
.stButton>button,.stDownloadButton>button{{min-height:44px!important;padding:.55rem 1rem!important;font-size:16px!important;font-weight:700!important;border:1px solid var(--control-border)!important;border-radius:13px!important;background:var(--control-bg)!important;color:var(--control-ink)!important;box-shadow:var(--control-shadow)!important}}
.stButton>button:hover,.stDownloadButton>button:hover{{background:var(--control-hover)!important;border-color:var(--orange)!important;color:var(--control-ink)!important}}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible,button:focus-visible,input:focus-visible{{outline:3px solid var(--focus)!important;outline-offset:2px!important}}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{{background:var(--orange)!important;border-color:var(--orange)!important;color:#fff!important}}
.stButton>button:disabled,.stDownloadButton>button:disabled{{background:var(--disabled-bg)!important;border-color:var(--disabled-border)!important;color:var(--disabled-ink)!important;opacity:1!important;cursor:not-allowed!important}}
[data-testid="stSegmentedControl"]{{background:var(--control-bg)!important;border:1px solid var(--control-border)!important;border-radius:14px!important;padding:4px!important}}
[data-testid="stSegmentedControl"] button,[data-testid="stSegmentedControl"] [role="radio"],div[role="radiogroup"] button{{min-height:44px!important;padding:.55rem 1rem!important;font-size:16px!important;font-weight:700!important;background:var(--control-bg)!important;color:var(--control-ink)!important;border:1px solid transparent!important;border-radius:10px!important}}
[data-testid="stSegmentedControl"] button:hover,div[role="radiogroup"] button:hover{{background:var(--control-hover)!important;color:var(--control-ink)!important}}
[data-testid="stSegmentedControl"] button[aria-checked="true"],[data-testid="stSegmentedControl"] [role="radio"][aria-checked="true"],div[role="radiogroup"] button[aria-checked="true"]{{background:var(--orange)!important;color:#fff!important;border-color:var(--orange)!important}}
[data-testid="stSelectbox"] label,[data-testid="stSegmentedControl"] label{{font-size:16px!important;font-weight:700!important;color:var(--ink)!important}}
[data-baseweb="select"]{{background:var(--control-bg)!important;border:1px solid var(--control-border)!important;border-radius:12px!important;min-height:44px!important}}
[data-baseweb="select"] *{{color:var(--control-ink)!important;font-size:16px!important}}
[data-baseweb="select"] svg{{fill:var(--control-ink)!important}}
[data-baseweb="menu"],[role="listbox"]{{background:var(--menu-bg)!important;border:1px solid var(--control-border)!important;box-shadow:var(--menu-shadow)!important}}
[data-baseweb="menu"] *,[role="listbox"] *{{color:var(--menu-ink)!important;font-size:16px!important}}
[data-baseweb="option"]:hover,[role="option"]:hover{{background:var(--control-hover)!important}}
[aria-selected="true"]{{background:var(--orange)!important;color:#fff!important}}
div[data-testid="stFileUploader"]{{background:var(--control-bg)!important;border:1px solid var(--control-border)!important;border-radius:16px!important;padding:.4rem!important}}
div[data-testid="stFileUploaderDropzone"]{{background:var(--control-bg)!important;border:2px dashed var(--orange)!important;min-height:130px!important}}
div[data-testid="stFileUploaderDropzone"] *,div[data-testid="stFileUploader"] button{{color:var(--control-ink)!important;font-size:16px!important}}
div[data-testid="stFileUploader"] button{{background:var(--control-bg)!important;border:1px solid var(--control-border)!important;min-height:44px!important}}
[data-testid="stImage"] img{{max-height:450px!important;width:auto!important;max-width:100%!important;object-fit:contain!important;margin-left:auto!important;margin-right:auto!important}}
[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"],.card,.stage{{background:var(--surface)!important;color:var(--ink)!important;border-color:var(--line)!important}}
.stCaption,.footnote,[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{{color:var(--muted)!important}}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{{color:var(--muted)!important}}
[data-testid="stSidebar"] [role="combobox"],[data-testid="stSidebar"] [role="combobox"] input,[data-testid="stSidebar"] [data-baseweb="select"]{{background:var(--control-bg)!important;color:var(--control-ink)!important}}
[data-testid="stSidebar"] [role="combobox"] input{{-webkit-text-fill-color:var(--control-ink)!important}}
@media(max-width:800px){{.block-container{{padding:1rem 1rem 3rem}}[data-testid="stSegmentedControl"] button,div[role="radiogroup"] button{{font-size:15px!important;padding:.5rem .65rem!important}}}}
 </style>''', unsafe_allow_html=True)

def logo_html() -> str:
    return '<div class="brand"><div class="brand-mark"><svg width="27" height="27" viewBox="0 0 40 40" fill="none" aria-label="PetVision paw logo"><circle cx="12" cy="10" r="4" fill="#fff7e8"/><circle cx="28" cy="10" r="4" fill="#fff7e8"/><circle cx="7" cy="20" r="4" fill="#fff7e8"/><circle cx="33" cy="20" r="4" fill="#fff7e8"/><path d="M20 18c-7 0-11 5-11 10 0 5 5 8 11 8s11-3 11-8c0-5-4-10-11-10Z" fill="#fff7e8"/></svg></div><div class="brand-name">Pet<span>Vision</span></div></div>'

def simple_explanation(action: str) -> str:
    return {"clahe": "The image looked low-contrast, so PetVision opened up local detail before detection.", "sharpen": "The image looked soft, so PetVision applied restrained sharpening before detection.", "none": "The image quality was sufficient, so PetVision kept the input unchanged."}.get(action, "PetVision assessed the image and selected the safest available input.")

def render_quality(quality: dict | None, title: str = "Image signal") -> None:
    if not quality: st.info("No quality measurements are available for this image."); return
    if not isinstance(quality, dict): quality = asdict(quality)
    st.markdown(f'<div class="section-kicker"><span class="eyebrow">{html.escape(title)}</span></div>', unsafe_allow_html=True)
    values = [("Brightness", quality["brightness"], 255, "Overall light level"), ("Contrast", quality["contrast"], 127.5, "Light/dark separation"), ("Sharpness", quality["laplacian_variance"], max(quality["laplacian_variance"], 250), "Measured edge detail"), ("Noise", quality["noise_sigma"], max(quality["noise_sigma"], 10), "Estimated pixel variation")]
    cols = st.columns(4)
    for col, (label, value, scale, note) in zip(cols, values):
        with col:
            st.markdown(f'<div class="card"><div class="mini-label">{label}</div><div class="big-number">{value:.1f}</div><div class="footnote">{note}</div></div>', unsafe_allow_html=True); st.progress(min(max(float(value) / float(scale), 0), 1))

def render_pet_detail(index: int, item: dict, original_bgr: np.ndarray, pipeline: PetVisionPipeline | None = None) -> None:
    with st.container(border=True):
        left, right = st.columns([.82, 1.5])
        with left: st.image(crop_rgb(original_bgr, item["bbox"]), caption=f"Pet {index + 1} crop", width="stretch")
        with right:
            st.markdown(f"### {item['species'].title()}  {item['detection_confidence']:.1%} detected"); st.caption(f"Model confidence; original-image crop; box {item['bbox']}")
            if item.get("state") == "rejected":
                reasons = ", ".join(item.get("rejection_reasons", [])) or "frozen rejection rule"
                st.warning(f"Detection rejected ({reasons}). Breed predictions are intentionally hidden.")
            elif item.get("state") == "execution_error":
                st.error(item.get("classification_error", "Inference failed for this detection."))
            elif item.get("breed_predictions"):
                for rank, prediction in enumerate(item["breed_predictions"], 1):
                    score = prediction["confidence_percent"]; st.markdown(f"**{rank:02d}  {html.escape(prediction['breed'])}** <span style='float:right;color:#e66f32;font-weight:800'>{score:.2f}%</span>", unsafe_allow_html=True); st.progress(min(score / 100, 1.0))
                if pipeline is not None:
                    with st.expander("Optional Grad-CAM explanation"):
                        st.caption("Grad-CAM highlights regions influencing this prediction; it does not prove the prediction is correct.")
                        if st.button("Generate heatmap", key=f"gradcam_{index}"):
                            try:
                                classifier = pipeline._classifier_for(item["species"])
                                labels = getattr(classifier, "class_names", [])
                                class_idx = labels.index(item["breed_predictions"][0]["breed"]) if labels else None
                                cam = generate_gradcam_for_classifier(classifier, Image.fromarray(crop_rgb(original_bgr, item["bbox"])), class_idx)
                                st.image(cam["overlay"], caption=f"Pet {index + 1} · {item['breed_predictions'][0]['breed']} · selected model")
                            except Exception as exc:
                                st.error(f"Grad-CAM unavailable: {exc}")
            else: st.warning(item.get("classification_error", "Breed classification returned no predictions."))

def render_last_result() -> None:
    """Show the stored analysis, saying so when it came from the Quality Lab."""
    if st.session_state.get("last_from_lab"):
        st.info("Showing the Quality Lab result for the modified image. Press Analyze a Pet to analyze the photo above instead.")
    render_analysis(st.session_state["last_result"], st.session_state["last_original"], st.session_state["last_enhanced"], st.session_state.get("last_label", "Image"), st.session_state.get("last_pipeline"))

def render_analysis(result: dict, original_bgr: np.ndarray, enhanced_bgr: np.ndarray, image_label: str, pipeline: PetVisionPipeline | None = None) -> None:
    detections = result["detections"]; species = ", ".join(sorted({item["species"].title() for item in detections})) or "None"; st.markdown('<div class="section-kicker"><span class="eyebrow">Live result</span></div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4); a.metric("Pets found", len(detections)); b.metric("Species", species); c.metric("Enhancement", result["enhancement_action"].title()); d.metric("Inference", f"{result['processing_time_ms']:.0f} ms"); st.caption(f"{image_label} · {result.get('inference_device', 'configured device')} · breed models use original-image crops")
    if not detections: st.markdown('<div class="card"><h3>Nothing furry in this frame</h3><p>No cat or dog cleared the detector threshold. Try a closer, brighter image or adjust the confidence setting.</p></div>', unsafe_allow_html=True)
    else:
        selected = st.session_state.get("selected_pet", 0); st.image(annotated_image(original_bgr, detections, selected), width="stretch"); labels = [f"{i + 1} · {item['species'].title()} · {item['detection_confidence']:.0%}" for i, item in enumerate(detections)]; choice = st.selectbox("Focus a detection", labels, index=min(selected, len(labels) - 1)); st.session_state["selected_pet"] = labels.index(choice); render_pet_detail(st.session_state["selected_pet"], detections[st.session_state["selected_pet"]], original_bgr, pipeline)
    left, right = st.columns([1.15, .85])
    with left: st.markdown('<div class="section-kicker"><span class="eyebrow">Input comparison</span></div>', unsafe_allow_html=True); comparison_slider(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB))
    with right: render_quality(result.get("image_quality"), "Measured quality"); st.markdown(f'<div class="card"><div class="mini-label">Why this enhancement?</div><p>{html.escape(simple_explanation(result["enhancement_action"]))}</p></div>', unsafe_allow_html=True)
    st.download_button("Download JSON analysis", json.dumps(result, indent=2), file_name="petvision-analysis.json", mime="application/json", type="primary")

def render_home() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">Computer vision for curious humans</div><h1>Every pet has a story.<br><span style="color:#e66f32">Let’s discover their breed.</span></h1><p class="hero-copy">PetVision combines object detection, adaptive image enhancement and breed classification to turn one photo into a clearer, more curious look at the animals inside it.</p><div style="margin-top:1rem"><span class="pill orange">YOLO11n detection</span><span class="pill green">Adaptive quality policy</span><span class="pill blue">ResNet-18 breed models</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker"><span class="eyebrow">Start with a photo</span></div><div class="card"><h3>Analyze a Pet</h3><p class="footnote">Upload your own image or choose a verified local demo. Uploaded pixels stay in memory for this run.</p></div>', unsafe_allow_html=True)
    cols = st.columns(5)
    for col, (label, path) in zip(cols, SAMPLE_IMAGES.items()):
        with col:
            with st.container(border=True):
                if path.is_file(): st.image(sample_thumbnail(path), width="stretch")
                st.markdown(f'<div class="sample-card-title">{html.escape(label)}</div><div class="sample-status">{"Selected" if st.session_state.get("sample_path") == str(path) else "Demo image"}</div>', unsafe_allow_html=True)
                if st.button("Choose", key=f"sample_{label}", width="stretch"):
                    st.session_state.update(sample_path=str(path), sample_label=label, source_key=None); st.rerun()
    uploaded = st.file_uploader("Drop a pet image here or browse", type=["jpg", "jpeg", "png", "webp"], key=f"petvision_uploader_{st.session_state.get('uploader_version', 0)}")
    source, label, source_key = (bgr_from_upload(uploaded), uploaded.name, f"upload:{uploaded.name}:{uploaded.size}") if uploaded is not None else (None, None, None)
    if source is None and st.session_state.get("sample_path"):
        path = Path(st.session_state["sample_path"])
        if path.is_file(): source, label, source_key = cv2.imread(str(path)), st.session_state.get("sample_label", "Local sample"), f"sample:{path}"
    if source is None:
        if st.session_state.get("last_from_lab") and st.session_state.get("last_result") is not None: render_last_result()
        else: st.markdown('<div class="card"><h3>Your next discovery starts here</h3><p>Choose a demo or drop a photo above. The result workspace appears after the pipeline runs.</p></div>', unsafe_allow_html=True)
        return
    st.image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), caption=f"Ready to analyze · {label}", width="stretch")
    if source_key != st.session_state.get("source_key"): st.session_state.update(last_result=None, source_key=source_key)
    mode = st.segmented_control("Detection mode", list(MODE_CONFIG), default="Adaptive V1", key="home_mode")
    runtime_device = st.session_state["runtime_device"]
    cat_classifier = st.session_state["cat_classifier"]
    paths = model_paths(cat_classifier)
    compatible, reason = rejection_compatible(mode, runtime_device)
    model_ok, model_reason = rejection_model_compatible(cat_classifier, paths)
    rejection_enabled = st.checkbox("Enable frozen unknown-animal rejection", value=False,
                                    disabled=not compatible, key="home_rejection")
    if not compatible: st.caption(f"Rejection unavailable for this configuration: {reason}")
    if not compatible or not model_ok:
        rejection_enabled = False
        if not model_ok: st.caption(f"Rejection unavailable for this classifier: {model_reason}")
    c1, c2 = st.columns([1.1, 1])
    with c1: analyze = st.button("Analyze a Pet", type="primary", width="stretch")
    with c2:
        if st.button("Analyze another image", width="stretch"):
            for key in ("last_result", "sample_path", "sample_label", "source_key", "lab_source", "last_from_lab"): st.session_state[key] = None
            st.session_state["uploader_version"] += 1; st.rerun()
    if analyze:
        try:
            pipeline = load_pipeline(.25, str(paths["detector"]), str(paths["cat"]), str(paths["dog"]), mode, rejection_enabled, runtime_device)
            with st.status("Running the real PetVision pipeline", expanded=True) as status:
                st.write("Measuring image quality"); result = pipeline.predict(source, return_enhanced_image=True); st.write("Detecting cats and dogs"); st.write("Classifying original-image crops"); status.update(label="Analysis complete", state="complete", expanded=False)
            result["inference_device"] = device_description(runtime_device); enhanced = result.pop("enhanced_image"); st.session_state.update(last_result=result, last_original=source, last_enhanced=enhanced, last_label=label, last_pipeline=pipeline, lab_source=source, last_from_lab=False)
        except (InvalidImageError, ModelLoadError, DetectionError, ValueError) as exc: st.error(f"PetVision could not complete this run: {exc}")
    if st.session_state.get("last_result") is not None: render_last_result()

def render_quality_lab() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">Interactive playground</div><h1>See what the model sees.</h1><p class="hero-copy">Change the signal, watch measurements move, then explicitly run inference to study how degradation affects the real pipeline.</p></div>', unsafe_allow_html=True)
    # Edit the photo last analyzed on Home, never the Lab's own previous output
    # (which would make slider edits compound on every analysis).
    source = st.session_state.get("lab_source")
    if source is None:
        choice = st.selectbox("Start with a lab sample", list(SAMPLE_IMAGES), key="lab_sample"); source = cv2.imread(str(SAMPLE_IMAGES[choice])) if SAMPLE_IMAGES[choice].is_file() else None
    if source is None: st.warning("Choose a local sample or analyze an image from Home first."); return
    if st.button("Reset controls", width="stretch"):
        for key, value in (("lab_brightness", 0), ("lab_contrast", 1.), ("lab_blur", 0.), ("lab_noise", 0)): st.session_state[key] = value
        st.rerun()
    c1, c2, c3, c4 = st.columns(4); brightness = c1.slider("Brightness", -80, 80, 0, 5, key="lab_brightness"); contrast = c2.slider("Contrast", .5, 1.8, 1.0, .1, key="lab_contrast"); blur = c3.slider("Gaussian blur", 0., 5., 0., .5, key="lab_blur"); noise = c4.slider("Noise intensity", 0, 35, 0, key="lab_noise")
    modified = apply_playground_transforms(source, brightness, contrast, blur, noise); analyzer = st.session_state.get("last_pipeline").enhancer.analyzer if st.session_state.get("last_pipeline") else AdaptiveEnhancer().analyzer
    if analyzer: render_quality(analyzer.measure(source), "Original measurements"); render_quality(analyzer.measure(modified), "Modified measurements")
    left, right = st.columns(2); left.image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), caption="Original", width="stretch"); right.image(cv2.cvtColor(modified, cv2.COLOR_BGR2RGB), caption="Modified in memory", width="stretch")
    mode = st.segmented_control("Run modified image with", list(MODE_CONFIG), default="Adaptive V1", key="lab_mode")
    runtime_device = st.session_state["runtime_device"]
    paths = model_paths(st.session_state["cat_classifier"])
    compatible, reason = rejection_compatible(mode, runtime_device)
    model_ok, model_reason = rejection_model_compatible(st.session_state["cat_classifier"], paths)
    rejection_enabled = st.checkbox("Enable frozen unknown-animal rejection", value=False,
                                    disabled=not compatible, key="lab_rejection")
    if not compatible: st.caption(f"Rejection unavailable for this configuration: {reason}")
    if not compatible or not model_ok:
        rejection_enabled = False
        if not model_ok: st.caption(f"Rejection unavailable for this classifier: {model_reason}")
    if st.button("Analyze modified image", type="primary", width="stretch"):
        try:
            pipeline = load_pipeline(.25, str(paths["detector"]), str(paths["cat"]), str(paths["dog"]), mode, rejection_enabled, runtime_device); result = pipeline.predict(modified, return_enhanced_image=True); result["inference_device"] = device_description(runtime_device); enhanced = result.pop("enhanced_image"); st.session_state.update(last_result=result, last_original=modified, last_enhanced=enhanced, last_label="Quality Lab modified image", last_pipeline=pipeline, last_from_lab=True); st.success("Modified image analyzed. Open Home / Analyze to inspect detections and breeds.")
        except (InvalidImageError, ModelLoadError, DetectionError, ValueError) as exc: st.error(f"Lab analysis failed: {exc}")

def render_how() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">Pipeline explorer</div><h1>Every stage has a job.</h1><p class="hero-copy">Step through the real path from pixels to breed predictions. Enhancement is selective; classification always returns to the original crop.</p></div>', unsafe_allow_html=True)
    stages = [("01", "Image input", "The upload is decoded in memory."), ("02", "Quality assessment", "Brightness, contrast, sharpness and noise are measured."), ("03", "Adaptive enhancement", "The frozen policy may choose none, CLAHE or sharpening."), ("04", "YOLO detection", "YOLO11n finds cats and dogs with boxes and confidence."), ("05", "Original-image crop", "Each box is applied to the unenhanced pixels."), ("06", "ResNet classification", "The species model returns the top three breed scores.")]
    labels = [f"{n} · {name}" for n, name, _ in stages]; index = st.session_state.get("how_stage", 0); selected = st.selectbox("Select a stage", labels, index=index, key="how_selector"); index = labels.index(selected); st.session_state["how_stage"] = index
    back, forward = st.columns(2)
    if back.button("← Previous", disabled=index == 0, width="stretch"): st.session_state["how_stage"] = index - 1; st.rerun()
    if forward.button("Next stage →", disabled=index == len(stages) - 1, width="stretch"): st.session_state["how_stage"] = index + 1; st.rerun()
    cards = "".join(f'<div class="stage"><div class="stage-num">{n}</div><div class="stage-title">{html.escape(name)}</div><div class="stage-copy">{html.escape(copy)}</div></div>' for n, name, copy in stages); st.markdown(f'<div class="stage-row">{cards}</div><div class="card"><div class="eyebrow">{html.escape(stages[index][1])}</div><h2>{html.escape(stages[index][2])}</h2><p>Run Home / Analyze to unlock live outputs from this stage.</p></div>', unsafe_allow_html=True)
    if st.session_state.get("last_result") is not None:
        result = st.session_state["last_result"]
        if index == 0: st.image(cv2.cvtColor(st.session_state["last_original"], cv2.COLOR_BGR2RGB), width="stretch")
        elif index == 2: st.image(cv2.cvtColor(st.session_state["last_enhanced"], cv2.COLOR_BGR2RGB), width="stretch")
        elif index == 3: st.image(annotated_image(st.session_state["last_original"], result["detections"]), width="stretch")
        elif index >= 4 and result["detections"]: st.image(crop_rgb(st.session_state["last_original"], result["detections"][0]["bbox"]), width="stretch")

def render_performance() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">Verified research dashboard</div><h1>Performance with the labels attached.</h1><p class="hero-copy">Interactive views over the existing content-disjoint held-out dog evaluation. Missing cat evaluation is shown as missing, never filled in.</p></div>', unsafe_allow_html=True); st.warning("Verified accuracy rows contain dogs only (n=8,523). Cat rows have n=0, so no cat accuracy is displayed. These are evaluation metrics, not live-image confidence scores.")
    metric = st.segmented_control("Accuracy metric", ["Top-1", "Top-3"], default="Top-1", key="perf_metric"); key = "top1" if metric == "Top-1" else "top3"; maximum = max(row[key] for row in VERIFIED_ROWS)
    for row in VERIFIED_ROWS:
        value = row[key]; st.markdown(f'<div class="card" style="margin:.65rem 0"><div style="display:flex;justify-content:space-between"><b>{row["scope"]} · {row["mode"]}</b><b style="color:#e66f32">{value:.2f}%</b></div><div style="height:10px;border-radius:99px;background:#e8ded1;margin:.65rem 0"><div style="height:100%;width:{value / maximum * 100:.1f}%;border-radius:99px;background:linear-gradient(90deg,#e66f32,#f3a15d)"></div></div><span class="footnote">{row["note"]} · {row["n"]:,} dog images · latency {row["latency"]:.2f} ms</span></div>', unsafe_allow_html=True)
    st.markdown("### Detection and latency context"); left, right = st.columns(2)
    with left: st.dataframe(VERIFIED_DETECTION, hide_index=True, width="stretch")
    with right: st.markdown('<div class="card"><h3>Methodology</h3><p>Content-disjoint Stanford dog evaluation. Standard and adaptive include YOLO routing plus original-image crop classification; standalone starts with the correct species.</p><p class="footnote">Source: runs/end_to_end_evaluation/dogs-content-disjoint-full-v1/summary.csv. Near-duplicates and pretraining overlap are not ruled out.</p></div>', unsafe_allow_html=True)
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=list(VERIFIED_ROWS[0])); writer.writeheader(); writer.writerows(VERIFIED_ROWS); st.download_button("Download verified result table", buffer.getvalue(), "petvision-verified-results.csv", "text/csv")

def render_performance_final() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">Verified research dashboard</div><h1>Performance with the labels attached.</h1><p class="hero-copy">Final held-out dog and cat evaluations, robustness evidence, frozen V2 policy evidence and the matched unknown-animal rejection benchmark.</p></div>', unsafe_allow_html=True)
    st.warning("These are research results, not live-image confidence scores. A is an oracle-species baseline; B and C include YOLO routing and original-image crops.")
    st.markdown("### Cat classifier comparison")
    st.caption("These are classifier-only, oracle-species results. They do not represent optimized end-to-end pipeline accuracy.")
    st.dataframe(VERIFIED_CAT_CLASSIFIERS, hide_index=True, width="stretch")
    metric = st.segmented_control("Accuracy metric", ["Top-1", "Top-3"], default="Top-1", key="perf_metric_final")
    key = "top1" if metric == "Top-1" else "top3"
    st.dataframe([{"Species": row["species"], "Arm": row["mode"], "Scope": row["scope"], metric: f"{row[key]:.2f}%", "Images": row["n"], "Latency (ms)": row["latency"], "Notes": row["note"]} for row in VERIFIED_ROWS], hide_index=True, width="stretch")
    st.markdown("### Detection and latency context")
    st.dataframe(VERIFIED_DETECTION, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="card"><h3>Adaptive V2</h3><p>V2 is available in the live pipeline and uses the frozen tracked policy. No breed-classifier held-out V2 result is claimed here; the committed V2 evidence is the separate robustness-policy comparison.</p><p class="footnote">Source: configs/adaptive_enhancement_v2_policy.json and docs/adaptive_enhancement_v2_integration.md.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><h3>Limitations</h3><p>Content-disjoint checks remove exact file and decoded-pixel overlap, but do not prove independence from near-duplicates or upstream pretraining. Breed labels do not prove that a selected box covers the labeled animal.</p></div>', unsafe_allow_html=True)
    st.markdown("### Unknown-animal rejection · matched v2 benchmark")
    rejection_path = ROOT / "docs" / "rejection_results" / "metrics_summary.json"
    if rejection_path.is_file():
        report = json.loads(rejection_path.read_text(encoding="utf-8")); held = report["heldout_report_metrics"]
        counts = held["counts"]
        known_fr_n = round(held["known_false_rejection_rate"] * counts["known_scored"])
        unknown_fa_n = held["unknown_scene_false_accepts"]
        correct_n = round(held["accepted_accuracy"] * counts["accepted_known"])
        st.dataframe([{"Partition": "Held-out", "Known false rejection": f"{held['known_false_rejection_rate']:.1%} ({known_fr_n} / {counts['known_scored']})", "Unknown false acceptance": f"{held['unknown_scene_false_acceptance_rate']:.1%} ({unknown_fa_n} / {held['unknown_scene_denominator']})", "Coverage": f"{held['coverage']:.1%} ({counts['accepted']} / {counts['total']})", "Accepted breed accuracy": f"{held['accepted_accuracy']:.1%} ({correct_n} / {counts['accepted_known']})"}], hide_index=True, width="stretch")
        st.caption("Thresholds were selected on development data only. The wildlife sample contains five foxes and five wolves per partition; these rates are descriptive, not production guarantees.")
    else:
        st.info("The matched rejection benchmark summary is not available in this checkout.")
    st.markdown("### Robustness evidence")
    robustness_path = ROOT / "runs" / "presentation_assets" / "05_robustness" / "data" / "robustness_results.csv"
    if robustness_path.is_file():
        with robustness_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        st.dataframe([{"Condition": row["condition"], "Stage": row["stage"], "F1": float(row["f1"]), "mAP50": float(row["map50"]), "mAP50-95": float(row["map50_95"]), "Measured latency (ms)": float(row["measured_pipeline_ms"])} for row in rows], hide_index=True, width="stretch")
        st.caption("Robustness results use the previously evaluated COCO perturbation set; they are not the dog/cat breed benchmark.")
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=list(VERIFIED_ROWS[0])); writer.writeheader(); writer.writerows(VERIFIED_ROWS); st.download_button("Download verified result table", buffer.getvalue(), "petvision-verified-results.csv", "text/csv")

def render_about() -> None:
    st.markdown('<div class="hero"><div class="eyebrow">About the project</div><h1>A clearer conversation with computer vision.</h1><p class="hero-copy">PetVision is a university computer vision demonstration designed to make model behavior legible: what was detected, why the image changed, and where the system still has room to grow.</p></div>', unsafe_allow_html=True)
    for title, copy in [("Objective", "Connect detection, image quality assessment and species-specific breed classification in one inspectable product."), ("Technology", "YOLO11n, OpenCV, PyTorch ResNet-18 classifiers, the frozen adaptive enhancement policies and Streamlit."), ("Research contribution", "The app preserves original-image crops for breed inference and exposes content-disjoint evaluation context instead of blending metrics."), ("Limitations", "Confidence is not calibrated probability. Exact content-disjoint checks do not rule out near-duplicates or upstream pretraining. Unknown-animal rejection is unavailable in the CPU UI because the matched frozen policy was collected on CUDA.")]: st.markdown(f'<div class="card" style="margin:.75rem 0"><div class="eyebrow">{html.escape(title)}</div><p>{html.escape(copy)}</p></div>', unsafe_allow_html=True)
    st.markdown("### Extension points"); cols = st.columns(3)
    for col, (name, status) in zip(cols, EXTENSIONS.items()):
        with col: st.markdown(f'<div class="card"><h3>{html.escape(name)}</h3><p class="footnote">{html.escape(status)}.</p></div>', unsafe_allow_html=True)
    st.caption("Team member details are not included in the verified repository documentation, so this page does not invent individual contributions.")

def main() -> None:
    st.set_page_config(page_title="PetVision · Discover the story", page_icon="🐾", layout="wide", initial_sidebar_state="expanded")
    for key, default in (("dark_mode", False), ("section", "home"), ("selected_pet", 0), ("last_result", None), ("uploader_version", 0), ("device_preference", "Auto"), ("cat_classifier", "Baseline")): st.session_state.setdefault(key, default)
    inject_theme(st.session_state["dark_mode"])
    with st.sidebar:
        st.markdown(logo_html(), unsafe_allow_html=True); st.caption("A curious lens for cats, dogs and the pixels around them."); st.divider()
        for key, (number, label) in NAV_ITEMS.items():
            if st.button(f"{number}   {label}", key=f"nav_{key}", type="primary" if st.session_state["section"] == key else "secondary", width="stretch"): st.session_state["section"] = key; st.rerun()
        st.divider()
        st.selectbox("Inference device", ["Auto", "CPU", "GPU (CUDA)"], key="device_preference", help="Auto prefers CUDA when it is available.")
        st.selectbox("Cat classifier", ["Baseline", "Optimized A2"], key="cat_classifier", help="A2 is the weighted-sampler model. Rejection remains baseline-only.")
        runtime_device = resolve_device(st.session_state["device_preference"])
        st.session_state["runtime_device"] = runtime_device
        if st.session_state["device_preference"] == "GPU (CUDA)" and runtime_device == "cpu":
            st.warning("CUDA is unavailable in this environment, so inference is falling back to CPU. Frozen unknown-animal rejection requires CUDA and remains unavailable.")
        elif st.session_state["device_preference"] == "Auto" and runtime_device == "cpu":
            st.caption("CUDA is unavailable; Auto is using CPU. Frozen unknown-animal rejection requires CUDA.")
        st.caption(f"Runtime: {device_description(runtime_device)}\n\nModels: cached per device\n\nBackend: PetVisionPipeline")
        st.toggle("Night mode", key="dark_mode", help="Use the deeper navy canvas for low-light demos.")
    {"home": render_home, "lab": render_quality_lab, "how": render_how, "performance": render_performance_final, "about": render_about}[st.session_state["section"]]()

if __name__ == "__main__": main()
