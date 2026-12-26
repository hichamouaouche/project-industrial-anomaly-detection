import { useEffect, useState } from "react";
import { getModelInfo } from "../api.js";
import { classColor, classLabel, pct } from "../constants.js";

// Écran 4 : Informations sur le modèle
export default function ModelInfo() {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModelInfo().then(setInfo).catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="page">
        <h1>Informations sur le modèle</h1>
        <p className="error">{error}</p>
      </div>
    );
  }
  if (!info) return <div className="page"><p>Chargement…</p></div>;

  const m = info.metrics;
  const labels = m?.confusion_matrix_labels ?? [];
  const cm = m?.confusion_matrix ?? [];

  return (
    <div className="page">
      <h1>Informations sur le modèle</h1>

      <div className="card">
        <dl className="kv">
          <dt>Framework</dt><dd>{info.framework}</dd>
          <dt>Architecture</dt><dd>{info.architecture}</dd>
          <dt>Entrée attendue</dt><dd>image {info.input_size?.join(" × ")}</dd>
          <dt>Normalisation</dt><dd>{info.normalization}</dd>
          <dt>Données</dt>
          <dd>
            {info.dataset?.name} — {info.dataset?.images} images
            {info.dataset?.split &&
              ` (train ${info.dataset.split.train} / val ${info.dataset.split.val} / test ${info.dataset.split.test})`}
            <br />
            <span className="muted">{info.dataset?.note}</span>
          </dd>
          <dt>État</dt><dd>{info.model_loaded ? "Modèle chargé" : "Modèle non chargé"}</dd>
        </dl>
      </div>

      <div className="card">
        <h2>Classes reconnues</h2>
        <div className="row">
          {info.classes.map((c) => (
            <span key={c} className="badge" style={{ background: classColor(c) }}>
              {classLabel(c)}
            </span>
          ))}
        </div>
      </div>

      <div className="card">
        <h2>Performances</h2>
        {m ? (
          <>
            <p className="muted">Mesurées sur le {m.evaluated_on}.</p>
            <div className="stat-grid">
              <Stat label="Accuracy" value={pct(m.accuracy)} />
              <Stat label="F1 macro" value={pct(m.macro_f1)} />
              <Stat label="Rappel « critique »" value={pct(m.recall_critique)} />
              <Stat label="Précision « critique »" value={pct(m.precision_critique)} />
            </div>

            <h3>Par classe</h3>
            <table>
              <thead>
                <tr><th>Classe</th><th>Précision</th><th>Rappel</th><th>F1</th><th>Images de test</th></tr>
              </thead>
              <tbody>
                {Object.entries(m.per_class ?? {}).map(([c, v]) => (
                  <tr key={c}>
                    <td>{classLabel(c)}</td>
                    <td>{pct(v.precision)}</td>
                    <td>{pct(v.recall)}</td>
                    <td>{pct(v["f1-score"])}</td>
                    <td>{v.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            {cm.length > 0 && (
              <>
                <h3>Matrice de confusion (lignes : classe réelle, colonnes : classe prédite)</h3>
                <table className="cm">
                  <thead>
                    <tr>
                      <th></th>
                      {labels.map((l) => <th key={l}>{classLabel(l)}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {cm.map((row, i) => {
                      const total = row.reduce((a, b) => a + b, 0) || 1;
                      return (
                        <tr key={labels[i]}>
                          <th>{classLabel(labels[i])}</th>
                          {row.map((v, j) => (
                            <td
                              key={j}
                              style={{ background: `rgba(31, 94, 170, ${(v / total) * 0.85})`,
                                       color: v / total > 0.45 ? "#fff" : "inherit" }}
                            >
                              {v}
                            </td>
                          ))}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </>
            )}

            {m.comparison?.length > 0 && (
              <>
                <h3>Modèle de référence et modèle amélioré</h3>
                <table>
                  <thead>
                    <tr>
                      <th>Modèle</th><th>Accuracy</th><th>F1 macro</th><th>Rappel critique</th>
                      <th>Paramètres</th>
                    </tr>
                  </thead>
                  <tbody>
                    {m.comparison.map((r) => (
                      <tr key={r.modele}>
                        <td>{r.modele}</td>
                        <td>{pct(r.accuracy)}</td>
                        <td>{pct(r.f1_macro)}</td>
                        <td>{pct(r.rappel_critique)}</td>
                        <td>{Number(r.parametres).toLocaleString("fr-FR")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </>
        ) : (
          <p className="muted">
            Les métriques seront affichées ici après l'entraînement du modèle (fichier{" "}
            <code>models/model_info.json</code>).
          </p>
        )}
      </div>

      <div className="card">
        <h2>Limites du modèle</h2>
        <ul>
          {info.limitations?.map((l) => <li key={l}>{l}</li>)}
        </ul>
      </div>

      <p className="note strong">{info.disclaimer}</p>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="muted">{label}</div>
    </div>
  );
}
