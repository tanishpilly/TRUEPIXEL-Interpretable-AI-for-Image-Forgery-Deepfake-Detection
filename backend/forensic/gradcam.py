"""Grad-CAM visual attention map generator for CNN classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Computes Grad-CAM saliency map for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_inp, grad_out):
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Return (cam_norm_0_1, class_idx, logits)."""
        self.model.zero_grad(set_to_none=True)
        inp = None
        logits = None
        score = None
        try:
            with torch.enable_grad():
                inp = input_tensor.clone().detach().requires_grad_(True)
                logits = self.model(inp)
                if target_class is None:
                    target_class = int(torch.argmax(logits, dim=1).item())
                score = logits[0, target_class]
                score.backward()

            assert self.activations is not None and self.gradients is not None
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam_t = (weights * self.activations).sum(dim=1, keepdim=True)
            cam_t = F.relu(cam_t)
            cam = cam_t.squeeze().detach().cpu().numpy()
            logits_out = logits.detach().cpu()
            del weights, cam_t
        finally:
            self.activations = None
            self.gradients = None
            self.model.zero_grad(set_to_none=True)
            del inp, logits, score

        c_min, c_max = float(cam.min()), float(cam.max())
        if c_max - c_min > 1e-8:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32), target_class, logits_out


def save_gradcam_overlay(
    original_rgb: Image.Image,
    cam_norm: np.ndarray,
    out_path: Path,
    alpha: float = 0.50,
) -> None:
    rgb = np.asarray(original_rgb.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    cam_resized = cv2.resize(cam_norm, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heat = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, heat_rgb, alpha, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended).save(out_path, format="PNG")


def heatmap_similarity(cam_a: np.ndarray, cam_b: np.ndarray) -> float:
    """Cosine similarity between two normalized Grad-CAM maps resized to a shared grid."""
    a = cv2.resize(cam_a.astype(np.float32), (32, 32), interpolation=cv2.INTER_LINEAR).flatten()
    b = cv2.resize(cam_b.astype(np.float32), (32, 32), interpolation=cv2.INTER_LINEAR).flatten()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))
