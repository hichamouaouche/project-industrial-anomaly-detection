// Client HTTP de l'API FastAPI : toutes les réponses sont en JSON.
export const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function request(path, options) {
  let res;
  try {
    res = await fetch(API_URL + path, options);
  } catch {
    throw new Error(
      "Impossible de joindre l'API. Vérifiez que le serveur est lancé (uvicorn app:app) et que l'adresse est correcte."
    );
  }
  if (!res.ok) {
    let message = `Erreur ${res.status}`;
    try {
      const body = await res.json();
      message = body.message || message;
    } catch {
      /* réponse sans JSON : on garde le message par défaut */
    }
    const err = new Error(message);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const getHealth = () => request("/health");
export const getModelInfo = () => request("/model-info");
export const getStats = () => request("/stats");
export const getHistory = (limit = 100) => request(`/history?limit=${limit}`);

export function predict(file, { gradcam = true } = {}) {
  const form = new FormData();
  form.append("file", file);
  return request(`/predict?gradcam=${gradcam}`, { method: "POST", body: form });
}

export function predictBatch(files) {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  return request("/predict-batch", { method: "POST", body: form });
}

export const sendFeedback = (id, body) =>
  request(`/predictions/${id}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const exportCsvUrl = () => `${API_URL}/history/export.csv`;
