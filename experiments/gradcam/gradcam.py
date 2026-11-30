import cv2
import numpy as np
import torch


class GradCAM:
    """Generate Grad-CAM heatmaps for ResNet classifiers."""

    def __init__(self, model):
        self.model = model
        self.target_layer = model.layer4[-1]

    def generate(self, image_tensor, class_idx=None):
        """Generate a heatmap for a selected class."""

        activations = []

        def forward_hook(module, inputs, output):
            activations.append(output)

        handle = self.target_layer.register_forward_hook(
            forward_hook
        )

        self.model.eval()

        try:
            with torch.enable_grad():
                image_tensor = (
                    image_tensor.detach().requires_grad_(True)
                )

                # Forward propagation
                logits = self.model(image_tensor)

                if class_idx is None:
                    class_idx = logits.argmax(dim=1).item()

                # Calculate gradients for selected class
                gradients = torch.autograd.grad(
                    logits[0, class_idx],
                    activations[0]
                )[0]

                # Calculate importance of each feature map
                weights = gradients.mean(
                    dim=(2, 3), keepdim=True
                )

                # Combine weighted feature maps
                heatmap = (
                    weights * activations[0]
                ).sum(dim=1)

                heatmap = torch.relu(heatmap)
                heatmap = heatmap[0].detach().cpu().numpy()

                # Normalize between 0 and 1
                heatmap -= heatmap.min()

                if heatmap.max() > 0:
                    heatmap /= heatmap.max()

                confidence = torch.softmax(
                    logits, dim=1
                )[0, class_idx].item()

                return heatmap, class_idx, confidence

        finally:
            handle.remove()


def overlay_heatmap(image_rgb, heatmap, alpha=0.4):
    """Overlay a Grad-CAM heatmap on an RGB image."""

    height, width = image_rgb.shape[:2]

    heatmap = cv2.resize(heatmap, (width, height))

    heatmap = np.uint8(255 * heatmap)

    colored = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored, cv2.COLOR_BGR2RGB
    )

    return cv2.addWeighted(
        image_rgb, 1 - alpha,
        colored, alpha, 0
    )
