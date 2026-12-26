import { classColor, classLabel, pct } from "../constants.js";

// Graphique en barres horizontales des probabilités (CSS pur, aucune dépendance).
export default function ProbabilityChart({ probabilities }) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <div className="prob-chart" role="list" aria-label="Probabilités par classe">
      {rows.map(([cls, p]) => (
        <div className="prob-row" role="listitem" key={cls}>
          <div className="prob-label">{classLabel(cls)}</div>
          <div className="prob-track">
            <div
              className="prob-fill"
              style={{ width: `${Math.max(p * 100, 0.5)}%`, background: classColor(cls) }}
            />
          </div>
          <div className="prob-value">{pct(p)}</div>
        </div>
      ))}
    </div>
  );
}
