import { useCallback, useEffect, useState } from "react";
import { getHealth, getModelInfo } from "./api.js";
import Home from "./pages/Home.jsx";
import Predict from "./pages/Predict.jsx";
import Results from "./pages/Results.jsx";
import ModelInfo from "./pages/ModelInfo.jsx";
import Batch from "./pages/Batch.jsx";
import History from "./pages/History.jsx";
import ServerStatus from "./components/ServerStatus.jsx";
import { IconHome, IconScan, IconResult, IconLayers, IconChart, IconChip, IconShield } from "./components/Icons.jsx";

const TABS = [
  { id: "home", label: "Accueil", Icon: IconHome },
  { id: "predict", label: "Prédiction", Icon: IconScan },
  { id: "results", label: "Résultats", Icon: IconResult },
  { id: "batch", label: "Plusieurs images", Icon: IconLayers },
  { id: "history", label: "Historique & stats", Icon: IconChart },
  { id: "model", label: "Infos modèle", Icon: IconChip },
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
    <div className="shell">
      <aside className="sidebar">
        <div className="brand" onClick={() => setPage("home")} role="button" tabIndex={0}
             onKeyDown={(e) => e.key === "Enter" && setPage("home")}>
          <span className="brand-mark"><IconShield width={20} height={20} /></span>
          <span className="brand-name">SurfaceGuard</span>
        </div>
        <nav aria-label="Navigation principale">
          {TABS.map(({ id, label, Icon }) => (
            <button key={id} className={page === id ? "tab active" : "tab"} onClick={() => setPage(id)}>
              <Icon /> {label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <ServerStatus status={status} />
          <p>Prototype pédagogique · Deep Learning</p>
        </div>
      </aside>

      <div className="content">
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
    </div>
  );
}
