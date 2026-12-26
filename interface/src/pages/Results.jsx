import { useState } from "react";
import ClassBadge from "../components/ClassBadge.jsx";
import FeedbackBox from "../components/FeedbackBox.jsx";
import ProbabilityChart from "../components/ProbabilityChart.jsx";
import { classColor, pct } from "../constants.js";

// Anneau de progression SVG : la confiance du modèle d'un coup d'œil.
function ConfidenceRing({ value, color }) {
  const r = 52, c = 2 * Math.PI * r;
  return (
    <div className="ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r={r} className="ring-bg" />
        <circle cx="60" cy="60" r={r} className="ring-fg" style={{ stroke: color }}
                strokeDasharray={`${c * value} ${c}`} transform="rotate(-90 60 60)" />
      </svg>
      <span className="confidence-value" style={{ color }}>{pct(value, 1)}</span>
    </div>
  );
}

// Écran 3 : Résultats
export default function Results({ last, classes, onNew }) {
  const [showCam, setShowCam] = useState(true);

  if (!last) {
    return (
      <div className="page">
        <h1>Résultats</h1>
        <p>Aucune analyse pour le moment.</p>
        <button className="btn btn-primary" onClick={onNew}>
          Analyser une image
        </button>
      </div>
    );
  }

  const { result, imageUrl } = last;
  const hasCam = Boolean(result.gradcam);

  return (
    <div className="page">
      <h1>Résultat de l'analyse</h1>

      <div className="grid-2">
        <div className="card">
          <img
            className="result-img"
            src={hasCam && showCam ? result.gradcam : imageUrl}
            alt={hasCam && showCam ? "Carte Grad-CAM superposée à l'image" : "Image analysée"}
          />
          {hasCam && (
            <label className="check">
              <input type="checkbox" checked={showCam} onChange={(e) => setShowCam(e.target.checked)} />
              Afficher Grad-CAM (zones rouges = zones les plus déterminantes)
            </label>
          )}
          <p className="muted">{result.filename}</p>
        </div>

        <div className="card">
          <ClassBadge cls={result.predicted_class} large />
          <div className="confidence">
            <ConfidenceRing value={result.confidence} color={classColor(result.predicted_class)} />
            <div>
              <div className="muted small">Niveau de confiance</div>
              <div className="confidence-label">du modèle pour cette classe</div>
            </div>
          </div>

          {result.low_confidence && (
            <div className="alert alert-warn">
              Confiance faible : le résultat est incertain. Une inspection humaine est recommandée.
            </div>
          )}

          <p className="message">{result.message}</p>

          <h3>Les trois classes les plus probables</h3>
          <ol className="top3">
            {result.top3.map((t) => (
              <li key={t.class}>
                {t.label} — <strong>{pct(t.probability)}</strong>
              </li>
            ))}
          </ol>

          <p className="muted">Temps de traitement : {result.processing_time_ms} ms</p>
        </div>
      </div>

      <div className="card">
        <h2>Probabilités par classe</h2>
        <ProbabilityChart probabilities={result.probabilities} />
      </div>

      <FeedbackBox
        key={result.id}
        predictionId={result.id}
        predictedClass={result.predicted_class}
        classes={classes}
      />

      <p className="note">{result.disclaimer}</p>
      <button className="btn btn-primary" onClick={onNew}>
        Nouvelle analyse
      </button>
    </div>
  );
}
