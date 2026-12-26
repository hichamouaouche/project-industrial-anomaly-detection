const TEXT = {
  checking: ["Vérification…", "status-wait"],
  ready: ["API connectée · modèle prêt", "status-ok"],
  "no-model": ["API connectée · modèle non chargé", "status-warn"],
  offline: ["API injoignable", "status-bad"],
};

export default function ServerStatus({ status }) {
  const [label, cls] = TEXT[status.state] ?? TEXT.checking;
  return (
    <div className={`status ${cls}`} role="status" aria-live="polite">
      <span className="dot" aria-hidden="true" /> {label}
    </div>
  );
}
