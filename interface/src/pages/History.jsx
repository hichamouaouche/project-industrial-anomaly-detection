import { useCallback, useEffect, useState } from "react";
import { exportCsvUrl, getHistory, getStats } from "../api.js";
import ClassBadge from "../components/ClassBadge.jsx";
import { classColor, classLabel, pct } from "../constants.js";

// Fonctions complémentaires : historique (SQLite), export CSV, tableau de bord
export default function History() {
  const [stats, setStats] = useState(null);
  const [items, setItems] = useState([]);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      const [s, h] = await Promise.all([getStats(), getHistory(100)]);
      setStats(s);
      setItems(h.items);
      setError(null);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (error) {
    return (
      <div className="page">
        <h1>Historique et statistiques</h1>
        <p className="error">{error}</p>
        <button className="btn" onClick={load}>Réessayer</button>
      </div>
    );
  }
  if (!stats) return <div className="page"><p>Chargement…</p></div>;

  const total = stats.total_predictions;
  const fb = stats.feedback;

  return (
    <div className="page">
      <div className="row space">
        <h1>Historique et statistiques</h1>
        <div className="row">
          <button className="btn btn-ghost" onClick={load}>Actualiser</button>
          <a className="btn" href={exportCsvUrl()} download>Exporter en CSV</a>
        </div>
      </div>

      <div className="stat-grid">
        <Stat label="Analyses effectuées" value={total} />
        <Stat label="Confiance moyenne" value={pct(stats.average_confidence)} />
        <Stat
          label="Temps moyen"
          value={stats.average_processing_time_ms == null ? "—" : `${stats.average_processing_time_ms.toFixed(0)} ms`}
        />
        <Stat label="Résultats incertains" value={stats.low_confidence_count} />
        <Stat
          label="Accord utilisateur"
          value={fb.agreement_rate == null ? "—" : pct(fb.agreement_rate, 0)}
          hint={`${fb.correct} correcte(s) · ${fb.incorrect} incorrecte(s)`}
        />
      </div>

      <div className="card">
        <h2>Répartition des classes prédites</h2>
        {total === 0 ? (
          <p className="muted">Aucune analyse enregistrée pour le moment.</p>
        ) : (
          Object.entries(stats.by_class).map(([c, n]) => (
            <div className="prob-row" key={c}>
              <div className="prob-label">{classLabel(c)}</div>
              <div className="prob-track">
                <div className="prob-fill" style={{ width: `${(n / total) * 100}%`, background: classColor(c) }} />
              </div>
              <div className="prob-value">{n}</div>
            </div>
          ))
        )}
      </div>

      <div className="card">
        <h2>Dernières analyses</h2>
        {items.length === 0 ? (
          <p className="muted">L'historique est vide.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>#</th><th>Date (UTC)</th><th>Fichier</th><th>Résultat</th><th>Confiance</th><th>Retour</th></tr>
              </thead>
              <tbody>
                {items.map((r) => (
                  <tr key={r.id}>
                    <td>{r.id}</td>
                    <td>{r.created_at.replace("T", " ").slice(0, 19)}</td>
                    <td>{r.filename}</td>
                    <td><ClassBadge cls={r.predicted_class} /></td>
                    <td>{pct(r.confidence)}</td>
                    <td>
                      {r.feedback === "correct" && "✔ correcte"}
                      {r.feedback === "incorrect" &&
                        `✖ incorrecte${r.true_class ? ` (réel : ${classLabel(r.true_class)})` : ""}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function Stat({ label, value, hint }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="muted">{label}</div>
      {hint && <div className="muted small">{hint}</div>}
    </div>
  );
}
