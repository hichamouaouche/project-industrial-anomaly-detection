import { useState } from "react";
import { sendFeedback } from "../api.js";
import { classLabel } from "../constants.js";

// Retour utilisateur : la prédiction était-elle correcte ?
export default function FeedbackBox({ predictionId, predictedClass, classes }) {
  const [mode, setMode] = useState(null); // null | "incorrect" | "sent"
  const [trueClass, setTrueClass] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  if (predictionId === null || predictionId === undefined) return null;

  const submit = async (correct) => {
    setBusy(true);
    setError(null);
    try {
      await sendFeedback(predictionId, { correct, true_class: correct ? null : trueClass || null });
      setMode("sent");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (mode === "sent") {
    return <p className="feedback-thanks">Merci pour votre retour, il est enregistré dans l'historique.</p>;
  }

  return (
    <div className="feedback">
      <strong>Cette prédiction vous semble-t-elle correcte ?</strong>
      <div className="row">
        <button className="btn btn-ghost" disabled={busy} onClick={() => submit(true)}>
          ✔ Correcte
        </button>
        <button className="btn btn-ghost" disabled={busy} onClick={() => setMode("incorrect")}>
          ✖ Incorrecte
        </button>
      </div>
      {mode === "incorrect" && (
        <div className="row">
          <label>
            Classe réelle (facultatif) :{" "}
            <select value={trueClass} onChange={(e) => setTrueClass(e.target.value)}>
              <option value="">Je ne sais pas</option>
              {classes
                .filter((c) => c !== predictedClass)
                .map((c) => (
                  <option key={c} value={c}>
                    {classLabel(c)}
                  </option>
                ))}
            </select>
          </label>
          <button className="btn" disabled={busy} onClick={() => submit(false)}>
            Envoyer
          </button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}
