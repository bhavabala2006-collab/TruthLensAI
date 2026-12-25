import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def generate_heatmap(model, image_tensor, class_index):
    activations = []
    gradients = []

    def save_activation(module, inputs, output):
        activations.append(output.detach())
        output.register_hook(
            lambda grad: gradients.append(grad.detach())
        )

    # Capture features from ResNet18's final convolutional block.
    hook = model.layer4[-1].register_forward_hook(
        save_activation
    )

    try:
        model.eval()

        # Grad-CAM needs gradients, unlike normal prediction.
        with torch.enable_grad():
            x = image_tensor.detach().clone()
            x.requires_grad_(True)

            scores = model(x)
            scores[0, class_index].backward()

        features = activations[0][0]
        grads = gradients[0][0]

        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * features).sum(dim=0).relu()

        cam = F.interpolate(
            cam[None, None],
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )[0, 0]

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()

    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)


def overlay_heatmap(image, heatmap):
    original = np.asarray(
        image.convert("RGB").resize((224, 224)),
        dtype=np.float32
    )

    # Blue = lower activation; red = higher activation.
    red = np.clip(1.5 - abs(4 * heatmap - 3), 0, 1)
    green = np.clip(1.5 - abs(4 * heatmap - 2), 0, 1)
    blue = np.clip(1.5 - abs(4 * heatmap - 1), 0, 1)

    colors = np.stack([red, green, blue], axis=-1) * 255
    blended = np.clip(
        0.6 * original + 0.4 * colors, 0, 255
    )

    return Image.fromarray(blended.astype(np.uint8))