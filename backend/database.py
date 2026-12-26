"""Historique des prédictions, stocké dans SQLite (module standard, aucune dépendance).

Seules les métadonnées sont conservées : les images elles-mêmes ne sont pas
enregistrées sur le serveur.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,
    processing_time_ms REAL NOT NULL,
    feedback TEXT,          -- 'correct' | 'incorrect' | NULL
    true_class TEXT         -- classe réelle indiquée par l'utilisateur (si incorrect)
);
"""


class Database:
    def __init__(self, path):
        self.path = str(path)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _row(row):
        d = dict(row)
        d["probabilities"] = json.loads(d["probabilities"])
        return d

    def add_prediction(self, filename, predicted_class, confidence, probabilities, time_ms) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO predictions (created_at, filename, predicted_class, confidence,"
                " probabilities, processing_time_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    filename,
                    predicted_class,
                    float(confidence),
                    json.dumps(probabilities),
                    float(time_ms),
                ),
            )
            return cur.lastrowid

    def list_predictions(self, limit=100):
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def get_prediction(self, pred_id):
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
        return self._row(row) if row else None

    def set_feedback(self, pred_id, correct: bool, true_class=None) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE predictions SET feedback = ?, true_class = ? WHERE id = ?",
                ("correct" if correct else "incorrect", None if correct else true_class, pred_id),
            )
            return cur.rowcount > 0

    def stats(self):
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            by_class = {
                r["predicted_class"]: r["n"]
                for r in conn.execute(
                    "SELECT predicted_class, COUNT(*) AS n FROM predictions GROUP BY predicted_class"
                )
            }
            avg = conn.execute(
                "SELECT AVG(confidence), AVG(processing_time_ms) FROM predictions"
            ).fetchone()
            fb = {
                r["feedback"]: r["n"]
                for r in conn.execute(
                    "SELECT feedback, COUNT(*) AS n FROM predictions"
                    " WHERE feedback IS NOT NULL GROUP BY feedback"
                )
            }
            low = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE confidence < 0.7"
            ).fetchone()[0]
            daily = [
                dict(r)
                for r in conn.execute(
                    "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n FROM predictions"
                    " GROUP BY day ORDER BY day DESC LIMIT 7"
                )
            ]
        correct, incorrect = fb.get("correct", 0), fb.get("incorrect", 0)
        rated = correct + incorrect
        return {
            "total_predictions": total,
            "by_class": by_class,
            "average_confidence": avg[0],
            "average_processing_time_ms": avg[1],
            "low_confidence_count": low,
            "feedback": {
                "correct": correct,
                "incorrect": incorrect,
                "agreement_rate": (correct / rated) if rated else None,
            },
            "last_days": list(reversed(daily)),
        }
