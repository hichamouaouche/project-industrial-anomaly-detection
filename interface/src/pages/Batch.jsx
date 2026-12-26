import { useState } from "react";
import { predictBatch } from "../api.js";
import ClassBadge from "../components/ClassBadge.jsx";
import { checkImageFile, pct } from "../constants.js";

const MAX_FILES = 20;

// Fonction complémentaire : analyse de plusieurs images en une seule requête
export default function Batch({ serverState }) {
  const [files, setFiles] = useState([]);
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const onPick = (e) => {
    const picked = Array.from(e.target.files);
    setReport(null);
    if (picked.length > MAX_FILES) {
      setError(`Maximum ${MAX_FILES} images par lot.`);
      setFiles([]);
      return;
    }
    const bad = picked.map((f) => [f, checkImageFile(f)]).find(([, p]) => p);
    setError(bad ? `${bad[0].name} : ${bad[1]}` : null);
    setFiles(bad ? [] : picked);
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      setReport(await predictBatch(files));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <h1>Analyser plusieurs images</h1>
      {serverState === "offline" && (
        <div className="alert alert-bad">L'API est injoignable : lancez le backend.</div>
      )}
      <div className="card">
        <label className="btn btn-ghost file-pick">
          Choisir des images
          <input type="file" multiple accept="image/jpeg,image/png,image/bmp,image/webp" onChange={onPick} />
        </label>
        <p className="muted">{files.length} image(s) sélectionnée(s) · maximum {MAX_FILES}</p>
        <button className="btn btn-primary" disabled={!files.length || loading} onClick={run}>
          {loading ? "Analyse en cours…" : "Analyser le lot"}
        </button>
        {error && <p className="error" role="alert">{error}</p>}
      </div>

      {report && (
        <div className="card">
          <h2>
            {report.succeeded} réussie(s) sur {report.count}
            {report.failed > 0 && ` · ${report.failed} en erreur`}
          </h2>
          <table>
            <thead>
              <tr><th>Fichier</th><th>Résultat</th><th>Confiance</th><th>Temps</th></tr>
            </thead>
            <tbody>
              {report.results.map((r, i) => (
                <tr key={i}>
                  <td>{r.filename}</td>
                  {r.error ? (
                    <td colSpan={3} className="error">{r.message}</td>
                  ) : (
                    <>
                      <td><ClassBadge cls={r.predicted_class} /></td>
                      <td>{pct(r.confidence)}{r.low_confidence && " ⚠"}</td>
                      <td>{r.processing_time_ms} ms</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">⚠ = confiance faible, inspection humaine recommandée.</p>
        </div>
      )}
    </div>
  );
}
