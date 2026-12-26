"""Prétraitement des images.

Ce module est partagé entre le notebook d'entraînement et l'API : c'est la
garantie que le modèle voit exactement la même chose à l'entraînement et en
production.

La normalisation des pixels (mise à l'échelle) est faite *dans le modèle*
(couche Rescaling). Ici on se contente de valider, convertir en RGB et
redimensionner. Le tableau renvoyé contient donc des valeurs 0..255.
"""
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_SIZE = (224, 224)            # (largeur, hauteur) attendue par le modèle
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}
MAX_BYTES = 10 * 1024 * 1024     # 10 Mo
MIN_SIDE = 32                    # pixels, sur le plus petit côté


class InvalidImageError(ValueError):
    """Le fichier fourni n'est pas une image exploitable."""


class ImageTooLargeError(InvalidImageError):
    """Le fichier dépasse la taille maximale autorisée."""


def load_image(data: bytes) -> Image.Image:
    """Décode des octets en image PIL RGB, en validant le contenu."""
    if not data:
        raise InvalidImageError("Le fichier est vide.")
    if len(data) > MAX_BYTES:
        raise ImageTooLargeError(
            f"Le fichier dépasse la taille maximale de {MAX_BYTES // (1024 * 1024)} Mo."
        )
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                       # détecte les fichiers corrompus
        img = Image.open(io.BytesIO(data))   # verify() invalide l'objet : on rouvre
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise InvalidImageError(
            "Le fichier n'est pas une image valide (formats acceptés : JPEG, PNG, BMP, WEBP)."
        )
    if img.format not in ALLOWED_FORMATS:
        raise InvalidImageError(
            f"Format « {img.format} » non pris en charge (JPEG, PNG, BMP, WEBP uniquement)."
        )
    if min(img.size) < MIN_SIDE:
        raise InvalidImageError(
            f"Image trop petite ({img.size[0]}x{img.size[1]}) : minimum {MIN_SIDE} pixels par côté."
        )
    return img.convert("RGB")


def preprocess(img: Image.Image) -> np.ndarray:
    """Redimensionne l'image et renvoie un tableau float32 (H, W, 3), valeurs 0..255."""
    resized = img.resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(resized, dtype="float32")


def preprocess_bytes(data: bytes) -> np.ndarray:
    """Raccourci : octets -> tableau prêt pour le modèle."""
    return preprocess(load_image(data))
