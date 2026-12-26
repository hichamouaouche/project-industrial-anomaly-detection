"""API FastAPI de classification d'anomalies industrielles.

Lancement (depuis le dossier backend/) :
    uvicorn app:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
import csv
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import List, Optional

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from database import Database
from gradcam import overlay_png_base64
from model_service import DEFAULT_CLASSES, Predictor
from preprocessing import MAX_BYTES, ImageTooLargeError, InvalidImageError, load_image, preprocess

logger = logging.getLogger("anomaly-api")
logging.basicConfig(level=logging.INFO)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "best_model.keras"))
INFO_PATH = Path(os.getenv("MODEL_INFO_PATH", ROOT / "models" / "model_info.json"))
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "backend" / "predictions.db"))

LOW_CONFIDENCE = 0.70      # en dessous : résultat jugé incertain
MAX_BATCH = 20

CLASS_LABELS = {
    "normal": "État normal",
    "superficiel": "Défaut superficiel",
    "critique": "Défaut critique",
}

DISCLAIMER = (
    "Cette prédiction est produite par une intelligence artificielle. Elle est fournie à titre "
    "d'aide à la décision et ne remplace pas l'inspection d'un technicien qualifié."
)

DEFAULT_INFO = {
    "framework": "TensorFlow / Keras",
    "architecture": "MobileNetV2 pré-entraîné (ImageNet) + tête de classification, "
                    "affiné sur les images de carreaux magnétiques",
    "classes": DEFAULT_CLASSES,
    "input_size": [224, 224, 3],
    "normalization": "Pixels 0-255 mis à l'échelle [-1, 1] par une couche Rescaling intégrée au modèle",
    "metrics": None,
    "dataset": {
        "name": "Magnetic Tile Surface Defects",
        "images": 1344,
        "note": "Les 6 types de défauts d'origine sont regroupés en 3 classes de gravité "
                "(choix de l'équipe).",
    },
    "limitations": [
        "Entraîné sur un seul type de surface (carreaux magnétiques) : aucune garantie sur d'autres équipements.",
        "Jeu de données petit et déséquilibré (peu d'exemples de défauts superficiels).",
        "Le regroupement « superficiel / critique » est un choix de l'équipe, pas une norme industrielle.",
        "Sensible aux conditions d'éclairage et au cadrage différents de ceux du jeu d'entraînement.",
    ],
}


class ApiError(Exception):
    """Erreur métier renvoyée au client en JSON propre."""

    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class FeedbackIn(BaseModel):
    correct: bool
    true_class: Optional[str] = None


def build_message(predicted: str, confidence: float) -> str:
    pct = round(confidence * 100)
    texts = {
        "normal": f"Le modèle considère que l'équipement est en état normal, avec une confiance de {pct} %.",
        "superficiel": f"Le modèle détecte un défaut superficiel avec une confiance de {pct} %. "
                       "Une vérification lors de la prochaine maintenance est conseillée.",
        "critique": f"Le modèle détecte un défaut critique avec une confiance de {pct} %. "
                    "Une inspection rapide par un technicien est recommandée.",
    }
    msg = texts.get(predicted, f"Classe prédite : {predicted} ({pct} %).")
    if confidence < LOW_CONFIDENCE:
        msg += " La confiance est faible : le résultat est incertain, une inspection humaine est recommandée."
    return msg


def load_model_info() -> dict:
    info = dict(DEFAULT_INFO)
    if INFO_PATH.exists():
        try:
            info.update(json.loads(INFO_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            logger.warning("model_info.json illisible, valeurs par défaut utilisées.")
    return info


def create_app(predictor=None, db_path=None) -> FastAPI:
    """Fabrique de l'application. Les paramètres servent surtout aux tests."""
    injected = predictor is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.info = load_model_info()
        app.state.db = Database(db_path or DB_PATH)
        if injected:
            app.state.predictor = predictor
        else:
            # Le modèle est chargé UNE seule fois, au démarrage.
            p = Predictor(MODEL_PATH, app.state.info.get("classes", DEFAULT_CLASSES))
            try:
                p.load()
            except Exception as exc:  # fichier absent, version Keras incompatible...
                logger.error("Chargement du modèle impossible : %s", exc)
            app.state.predictor = p
        yield

    app = FastAPI(
        title="Classification d'anomalies industrielles",
        description="Analyse l'image d'un équipement : état normal, défaut superficiel ou défaut critique.",
        version="1.0.0",
        lifespan=lifespan,
    )

    origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    app.add_middleware(
        CORSMiddleware, allow_origins=[o.strip() for o in origins],
        allow_methods=["*"], allow_headers=["*"],
    )

    # ------------------------------------------------------------ gestion des erreurs
    def error_response(status, code, message, **extra):
        return JSONResponse(status_code=status, content={"error": code, "message": message, **extra})

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return error_response(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [f"{'.'.join(str(p) for p in e['loc'])} : {e['msg']}" for e in exc.errors()]
        return error_response(
            422, "validation_error",
            "Requête invalide : vérifiez que le fichier (champ « file ») est bien envoyé.",
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        return error_response(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        logger.exception("Erreur interne")
        return error_response(500, "internal_error", "Erreur interne du serveur.")

    # ------------------------------------------------------------ logique commune
    def read_upload(file: UploadFile) -> bytes:
        data = file.file.read(MAX_BYTES + 1)   # on ne lit jamais plus que la limite + 1
        if len(data) > MAX_BYTES:
            raise ApiError(413, "file_too_large",
                           f"Le fichier dépasse la taille maximale de {MAX_BYTES // (1024 * 1024)} Mo.")
        return data

    def run_prediction(filename: str, data: bytes, with_cam: bool, save: bool) -> dict:
        predictor_ = app.state.predictor
        if predictor_ is None or not predictor_.is_loaded:
            raise ApiError(503, "model_not_loaded",
                           "Le modèle n'est pas chargé sur le serveur (fichier best_model.keras absent ?).")
        try:
            img = load_image(data)
        except ImageTooLargeError as exc:
            raise ApiError(413, "file_too_large", str(exc))
        except InvalidImageError as exc:
            raise ApiError(400, "invalid_image", str(exc))

        try:
            t0 = perf_counter()
            arr = preprocess(img)
            probs = predictor_.predict(arr)
            elapsed_ms = (perf_counter() - t0) * 1000
            names = predictor_.class_names
            best = int(probs.argmax())
            cam = None
            if with_cam:
                cam = overlay_png_base64(img, predictor_.gradcam(arr, best))
        except ApiError:
            raise
        except Exception:
            logger.exception("Échec de l'inférence")
            raise ApiError(500, "inference_error", "La prédiction a échoué sur cette image.")

        predicted = names[best]
        confidence = float(probs[best])
        probabilities = {n: float(p) for n, p in zip(names, probs)}
        order = sorted(range(len(names)), key=lambda i: probs[i], reverse=True)[:3]
        record_id = None
        if save:
            record_id = app.state.db.add_prediction(
                filename, predicted, confidence, probabilities, elapsed_ms)
        return {
            "id": record_id,
            "filename": filename,
            "predicted_class": predicted,
            "label": CLASS_LABELS.get(predicted, predicted),
            "confidence": confidence,
            "low_confidence": confidence < LOW_CONFIDENCE,
            "top3": [{"class": names[i], "label": CLASS_LABELS.get(names[i], names[i]),
                      "probability": float(probs[i])} for i in order],
            "probabilities": probabilities,
            "processing_time_ms": round(elapsed_ms, 1),
            "message": build_message(predicted, confidence),
            "disclaimer": DISCLAIMER,
            "gradcam": cam,
        }

    # ------------------------------------------------------------ endpoints obligatoires
    @app.get("/health", summary="Vérifier que le serveur fonctionne")
    def health():
        p = app.state.predictor
        return {"status": "ok", "model_loaded": bool(p is not None and p.is_loaded)}

    @app.get("/model-info", summary="Informations sur le modèle")
    def model_info():
        p = app.state.predictor
        return {**app.state.info, "class_labels": CLASS_LABELS,
                "low_confidence_threshold": LOW_CONFIDENCE,
                "model_loaded": bool(p is not None and p.is_loaded),
                "disclaimer": DISCLAIMER}

    @app.post("/predict", summary="Classer une image")
    def predict(file: UploadFile = File(...),
                gradcam: bool = Query(False, description="Renvoyer la carte Grad-CAM"),
                save: bool = Query(True, description="Enregistrer dans l'historique")):
        return run_prediction(file.filename or "image", read_upload(file), gradcam, save)

    # ------------------------------------------------------------ fonctions complémentaires
    @app.post("/predict-batch", summary="Classer plusieurs images")
    def predict_batch(files: List[UploadFile] = File(...)):
        if len(files) > MAX_BATCH:
            raise ApiError(400, "too_many_files", f"Maximum {MAX_BATCH} images par lot.")
        results = []
        for f in files:
            name = f.filename or "image"
            try:
                results.append(run_prediction(name, read_upload(f), False, True))
            except ApiError as exc:
                if exc.code == "model_not_loaded":
                    raise
                results.append({"filename": name, "error": exc.code, "message": exc.message})
        failed = sum(1 for r in results if "error" in r)
        return {"count": len(results), "succeeded": len(results) - failed,
                "failed": failed, "results": results}

    @app.get("/history", summary="Historique des prédictions")
    def history(limit: int = Query(100, ge=1, le=1000)):
        return {"items": app.state.db.list_predictions(limit)}

    @app.get("/history/export.csv", summary="Exporter l'historique en CSV")
    def export_csv():
        names = app.state.predictor.class_names if app.state.predictor else DEFAULT_CLASSES
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "date_utc", "fichier", "classe_predite", "confiance",
                    *[f"proba_{n}" for n in names], "temps_ms", "retour", "classe_reelle"])
        for r in reversed(app.state.db.list_predictions(100000)):
            w.writerow([r["id"], r["created_at"], r["filename"], r["predicted_class"],
                        f"{r['confidence']:.4f}",
                        *[f"{r['probabilities'].get(n, 0):.4f}" for n in names],
                        f"{r['processing_time_ms']:.1f}", r["feedback"] or "", r["true_class"] or ""])
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),   # BOM : accents corrects dans Excel
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="historique_predictions.csv"'},
        )

    @app.post("/predictions/{pred_id}/feedback", summary="Indiquer si la prédiction était correcte")
    def feedback(pred_id: int, body: FeedbackIn):
        names = app.state.predictor.class_names if app.state.predictor else DEFAULT_CLASSES
        if body.true_class is not None and body.true_class not in names:
            raise ApiError(400, "invalid_class", f"Classe inconnue : {body.true_class}.")
        if not app.state.db.set_feedback(pred_id, body.correct, body.true_class):
            raise ApiError(404, "not_found", f"Prédiction {pred_id} introuvable.")
        return {"id": pred_id, "feedback": "correct" if body.correct else "incorrect"}

    @app.get("/stats", summary="Statistiques pour le tableau de bord")
    def stats():
        return {**app.state.db.stats(), "class_labels": CLASS_LABELS}

    return app


app = create_app()
