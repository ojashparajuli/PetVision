"""Optional Grad-CAM for the classifier instance used by the live pipeline."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image


def generate_gradcam_for_classifier(classifier, crop: Image.Image, class_idx: int | None = None):
    """Return an RGB overlay and metadata without changing classifier state."""
    model = getattr(classifier, "model", None)
    transform = getattr(classifier, "transform", None)
    if model is None or transform is None:
        raise ValueError("Grad-CAM requires the explicit ResNet classifier instance")
    layer = model.layer4[-1]
    activations = []
    handle = layer.register_forward_hook(lambda _m, _i, output: activations.append(output))
    was_training = model.training
    model.eval()
    try:
        tensor = transform(crop.convert("RGB")).unsqueeze(0).to(classifier.device)
        with torch.enable_grad():
            tensor.requires_grad_(True)
            logits = model(tensor)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            gradients = torch.autograd.grad(logits[0, class_idx], activations[0], retain_graph=False)[0]
            heatmap = torch.relu((gradients.mean(dim=(2, 3), keepdim=True) * activations[0]).sum(dim=1))[0]
            heatmap = heatmap.detach().cpu().numpy()
            heatmap -= heatmap.min()
            if heatmap.max() > 0:
                heatmap /= heatmap.max()
            confidence = float(logits.softmax(dim=1)[0, class_idx].detach().cpu())
        rgb = np.asarray(crop.convert("RGB"))
        resized = cv2.resize(heatmap, (rgb.shape[1], rgb.shape[0]))
        colored = cv2.cvtColor(cv2.applyColorMap(np.uint8(resized * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.6, colored, 0.4, 0)
        return {"overlay": overlay, "heatmap": resized, "class_idx": class_idx, "confidence": confidence}
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)
