import { useRef, useState } from "react";
import { predict } from "../api.js";
import { IconUpload } from "../components/Icons.jsx";
import { CLASS_STYLE, EXAMPLES, MAX_FILE_MB, checkImageFile } from "../constants.js";

// Écran 2 : Prédiction (sélection / dépôt d'image, aperçu, lancement)
export default function Predict({ onResult, serverState }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [withCam, setWithCam] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  const choose = (f) => {
    const problem = checkImageFile(f);
    if (problem) {
      setError(problem);
      return;
    }
    setError(null);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const loadExample = async (name) => {
    try {
      const blob = await (await fetch(`/examples/${name}`)).blob();
      choose(new File([blob], name, { type: blob.type || "image/jpeg" }));
    } catch {
      setError("Impossible de charger l'exemple.");
    }
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await predict(file, { gradcam: withCam });
      onResult(result, previewUrl);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files.length) choose(e.dataTransfer.files[0]);
  };

  return (
    <div className="page">
      <h1>Analyser une image</h1>

      {serverState === "offline" && (
        <div className="alert alert-bad">
          L'API est injoignable : lancez le backend (<code>uvicorn app:app</code>) avant d'analyser.
        </div>
      )}
      {serverState === "no-model" && (
        <div className="alert alert-warn">
          L'API fonctionne mais le modèle n'est pas chargé (fichier <code>models/best_model.keras</code>{" "}
          manquant).
        </div>
      )}

      <div className="grid-2">
        <div
          className={dragging ? "dropzone dragging" : "dropzone"}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png,image/bmp,image/webp"
            hidden
            onChange={(e) => e.target.files[0] && choose(e.target.files[0])}
          />
          {previewUrl ? (
            <img src={previewUrl} alt="Image sélectionnée" className="preview" />
          ) : (
            <>
              <div className="drop-icon" aria-hidden="true"><IconUpload width={34} height={34} /></div>
              <p>
                <strong>Glissez une image ici</strong> ou cliquez pour parcourir
              </p>
              <p className="muted">JPEG, PNG, BMP ou WEBP · {MAX_FILE_MB} Mo maximum</p>
            </>
          )}
        </div>

        <div className="card">
          <h2>Lancer la prédiction</h2>
          {file && (
            <p className="muted">
              Fichier : <strong>{file.name}</strong> ({(file.size / 1024).toFixed(0)} Ko)
            </p>
          )}
          <label className="check">
            <input type="checkbox" checked={withCam} onChange={(e) => setWithCam(e.target.checked)} />
            Afficher la carte Grad-CAM (zones qui ont influencé la décision)
          </label>
          <div className="row">
            <button className="btn btn-primary" disabled={!file || loading} onClick={run}>
              {loading ? "Analyse en cours…" : "Lancer la prédiction"}
            </button>
            {file && !loading && (
              <button
                className="btn btn-ghost"
                onClick={() => {
                  setFile(null);
                  setPreviewUrl(null);
                  setError(null);
                }}
              >
                Changer d'image
              </button>
            )}
          </div>
          {error && <p className="error" role="alert">{error}</p>}

          <h3>Pas d'image sous la main ?</h3>
          <div className="row">
            {EXAMPLES.map((ex) => (
              <button key={ex.file} className="btn btn-small" onClick={() => loadExample(ex.file)}>
                Exemple : {CLASS_STYLE[ex.cls].label.toLowerCase()}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
