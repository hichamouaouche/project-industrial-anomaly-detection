"""Aide à la visualisation Grad-CAM (sans dépendance à TensorFlow)."""
import base64
import io

import numpy as np
from PIL import Image


def _colormap(values: np.ndarray) -> np.ndarray:
    """Palette « jet » simplifiée : valeurs 0..1 -> RGB uint8."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype("uint8")


def overlay_png_base64(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> str:
    """Superpose la carte de chaleur à l'image et renvoie un PNG en data-URI base64."""
    base = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    cam = np.asarray(cam, dtype="float32")
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    heat = Image.fromarray((cam * 255).astype("uint8")).resize(base.size, Image.BILINEAR)
    heat_rgb = Image.fromarray(_colormap(np.asarray(heat, dtype="float32") / 255.0))
    blended = Image.blend(base, heat_rgb, alpha)
    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
