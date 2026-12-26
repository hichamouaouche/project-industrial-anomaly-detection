import { useCallback, useEffect, useState } from "react";
import { getHealth, getModelInfo } from "./api.js";
import Home from "./pages/Home.jsx";
import Predict from "./pages/Predict.jsx";
import Results from "./pages/Results.jsx";
import ModelInfo from "./pages/ModelInfo.jsx";
import Batch from "./pages/Batch.jsx";
import History from "./pages/History.jsx";
import ServerStatus from "./components/ServerStatus.jsx";

const TABS = [
  { id: "home", label: "Accueil" },
  { id: "predict", label: "Prédiction" },
  { id: "results", label: "Résultats" },
  { id: "batch", label: "Plusieurs images" },
  { id: "history", label: "Historique & stats" },
  { id: "model", label: "Infos modèle" },
];

export default function App() {
  const [page, setPage] = useState("home");
  const [last, setLast] = useState(null); // { result, imageUrl }
  const [status, setStatus] = useState({ state: "checking" });
  const [classes, setClasses] = useState(["critique", "normal", "superficiel"]);

  const refreshStatus = useCallback(async () => {
    try {
      const h = await getHealth();
      setStatus({ state: h.model_loaded ? "ready" : "no-model" });
    } catch {
      setStatus({ state: "offline" });
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    const timer = setInterval(refreshStatus, 8000);
    return () => clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    getModelInfo()
      .then((info) => info.classes && setClasses(info.classes))
      .catch(() => {}); // l'API peut être éteinte : on garde les classes par défaut
  }, [status.state === "offline"]);

  const handleResult = (result, imageUrl) => {
    setLast({ result, imageUrl });
    setPage("results");
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand" onClick={() => setPage("home")} role="button" tabIndex={0}>
          <span className="brand-mark" aria-hidden="true">◈</span> SurfaceGuard
        </div>
        <nav aria-label="Navigation principale">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={page === t.id ? "tab active" : "tab"}
              onClick={() => setPage(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
        <ServerStatus status={status} />
      </header>

      <main>
        {page === "home" && <Home onStart={() => setPage("predict")} />}
        {page === "predict" && <Predict onResult={handleResult} serverState={status.state} />}
        {page === "results" && (
          <Results last={last} classes={classes} onNew={() => setPage("predict")} />
        )}
        {page === "batch" && <Batch serverState={status.state} />}
        {page === "history" && <History />}
        {page === "model" && <ModelInfo />}
      </main>

      <footer>
        Projet intégrateur Deep Learning & Machine Learning · Les prédictions sont produites par une
        intelligence artificielle et doivent être interprétées avec prudence.
      </footer>
    </div>
  );
}
