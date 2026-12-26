"""Chargement du modèle Keras et inférence (prédiction + Grad-CAM).

TensorFlow n'est importé qu'au moment du chargement du modèle : cela permet de
lancer les tests de l'API sans TensorFlow, avec un faux prédicteur.
"""
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("anomaly-api")

DEFAULT_CLASSES = ["critique", "normal", "superficiel"]  # ordre alphabétique (= entraînement)


class Predictor:
    """Enveloppe autour du modèle Keras. Le modèle est chargé une seule fois."""

    def __init__(self, model_path, class_names=None):
        self.model_path = Path(model_path)
        self.class_names = list(class_names or DEFAULT_CLASSES)
        self.model = None
        self._cam_forward = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {self.model_path}")
        import tensorflow as tf  # import tardif volontaire

        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        n_out = int(self.model.output_shape[-1])
        if n_out != len(self.class_names):
            raise ValueError(
                f"Le modèle a {n_out} sorties mais {len(self.class_names)} classes sont déclarées."
            )
        # Échauffement : la première inférence est toujours plus lente.
        self.model.predict(np.zeros((1, *self.model.input_shape[1:]), dtype="float32"), verbose=0)
        self._cam_forward = self._build_cam_forward()
        logger.info("Modèle chargé : %s", self.model_path)

    # ------------------------------------------------------------------ prédiction
    def predict(self, arr: np.ndarray) -> np.ndarray:
        """arr : (H, W, 3) valeurs 0..255 -> vecteur de probabilités (n_classes,)."""
        probs = self.model.predict(arr[None, ...], verbose=0)[0]
        return np.asarray(probs, dtype="float64")

    # ------------------------------------------------------------------ Grad-CAM
    def _build_cam_forward(self):
        """Prépare une fonction x -> (sortie de la dernière couche conv, prédictions).

        Gère les deux architectures du projet : CNN simple (couches conv à plat)
        et transfert d'apprentissage (modèle de base imbriqué dans le modèle).
        """
        import tensorflow as tf

        keras = tf.keras
        model = self.model

        def last_conv_layer(layers):
            for layer in reversed(layers):
                try:
                    if len(layer.output.shape) == 4:
                        return layer
                except (AttributeError, RuntimeError):
                    continue
            raise ValueError("Aucune couche convolutive trouvée pour Grad-CAM.")

        nested = [layer for layer in model.layers if isinstance(layer, keras.Model)]
        if nested:
            base = nested[0]
            idx = model.layers.index(base)
            skip = keras.layers.InputLayer
            pre = [layer for layer in model.layers[:idx] if not isinstance(layer, skip)]
            post = model.layers[idx + 1:]
            conv = last_conv_layer(base.layers)
            feat_model = keras.Model(base.inputs, [conv.output, base.output])

            def forward(x):
                for layer in pre:
                    x = layer(x)
                conv_out, h = feat_model(x)
                for layer in post:
                    h = layer(h)
                return conv_out, h

            return forward

        conv = last_conv_layer(model.layers)
        feat_model = keras.Model(model.inputs, [conv.output, model.output])
        return lambda x: feat_model(x)

    def gradcam(self, arr: np.ndarray, class_index: int) -> np.ndarray:
        """Carte de chaleur (h, w) normalisée entre 0 et 1 pour la classe demandée."""
        import tensorflow as tf

        x = tf.convert_to_tensor(arr[None, ...], dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_out, preds = self._cam_forward(x)
            score = preds[:, class_index]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        peak = cam.max()
        return cam / peak if peak > 0 else cam
