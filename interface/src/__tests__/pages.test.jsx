import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import Home from "../pages/Home.jsx";
import Predict from "../pages/Predict.jsx";
import Results from "../pages/Results.jsx";
import Batch from "../pages/Batch.jsx";
import ModelInfo from "../pages/ModelInfo.jsx";
import History from "../pages/History.jsx";
import { imageFile, sampleResult } from "./helpers.js";

vi.mock("../api.js", () => ({
  predict: vi.fn(),
  predictBatch: vi.fn(),
  getModelInfo: vi.fn(),
  getStats: vi.fn(),
  getHistory: vi.fn(),
  sendFeedback: vi.fn(),
  exportCsvUrl: () => "http://api/history/export.csv",
}));
import { predict, predictBatch, getModelInfo, getStats, getHistory } from "../api.js";

const CLASSES = ["critique", "normal", "superficiel"];

describe("Écran 1 : Accueil", () => {
  it("présente l'application et mène à la prédiction", async () => {
    const onStart = vi.fn();
    render(<Home onStart={onStart} />);
    expect(screen.getByRole("heading", { name: "SurfaceGuard" })).toBeInTheDocument();
    expect(screen.getByText(/problème traité/i)).toBeInTheDocument();
    expect(screen.getAllByRole("img")).toHaveLength(3); // une illustration par classe
    await userEvent.click(screen.getByRole("button", { name: /Analyser une image/ }));
    expect(onStart).toHaveBeenCalledTimes(1);
  });
});

describe("Écran 2 : Prédiction", () => {
  const upload = (file) =>
    userEvent.upload(document.querySelector('input[type="file"]'), file);

  it("désactive le bouton tant qu'aucune image n'est choisie", () => {
    render(<Predict onResult={vi.fn()} serverState="ready" />);
    expect(screen.getByRole("button", { name: "Lancer la prédiction" })).toBeDisabled();
  });

  it("refuse un fichier déposé qui n'est pas une image (glisser-déposer)", async () => {
    render(<Predict onResult={vi.fn()} serverState="ready" />);
    const zone = screen.getByText(/Glissez une image ici/).closest("[role=button]");
    fireEvent.drop(zone, { dataTransfer: { files: [imageFile("notes.txt", "text/plain")] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/pas une image/);
    expect(screen.getByRole("button", { name: "Lancer la prédiction" })).toBeDisabled();
  });

  it("montre l'aperçu, lance la prédiction et transmet le résultat", async () => {
    predict.mockResolvedValue(sampleResult);
    const onResult = vi.fn();
    render(<Predict onResult={onResult} serverState="ready" />);
    await upload(imageFile());
    expect(screen.getByAltText("Image sélectionnée")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Lancer la prédiction" }));
    await waitFor(() => expect(onResult).toHaveBeenCalledWith(sampleResult, "blob:apercu-test"));
    expect(predict).toHaveBeenCalledWith(expect.any(File), { gradcam: true });
  });

  it("affiche l'erreur de l'API sans quitter l'écran", async () => {
    predict.mockRejectedValue(new Error("Le fichier n'est pas une image valide."));
    const onResult = vi.fn();
    render(<Predict onResult={onResult} serverState="ready" />);
    await upload(imageFile());
    await userEvent.click(screen.getByRole("button", { name: "Lancer la prédiction" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("n'est pas une image valide");
    expect(onResult).not.toHaveBeenCalled();
  });

  it("prévient l'utilisateur quand l'API est éteinte", () => {
    render(<Predict onResult={vi.fn()} serverState="offline" />);
    expect(screen.getByText(/API est injoignable/)).toBeInTheDocument();
  });
});

describe("Écran 3 : Résultats", () => {
  it("affiche classe, confiance, top 3, probabilités, temps et message", () => {
    render(<Results last={{ result: sampleResult, imageUrl: "blob:x" }} classes={CLASSES} onNew={vi.fn()} />);
    expect(screen.getAllByText("Défaut critique").length).toBeGreaterThan(0);
    expect(document.querySelector(".confidence-value")).toHaveTextContent("94.0 %");
    expect(screen.getByText(/Les trois classes les plus probables/)).toBeInTheDocument();
    expect(screen.getByText(/31.4 ms/)).toBeInTheDocument();
    expect(screen.getByText(sampleResult.message)).toBeInTheDocument();
    expect(screen.getByText(sampleResult.disclaimer)).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Probabilités par classe" })).toBeInTheDocument();
  });

  it("bascule entre l'image et la carte Grad-CAM", async () => {
    render(<Results last={{ result: sampleResult, imageUrl: "blob:x" }} classes={CLASSES} onNew={vi.fn()} />);
    expect(screen.getByAltText(/Grad-CAM/)).toHaveAttribute("src", sampleResult.gradcam);
    await userEvent.click(screen.getByRole("checkbox"));
    expect(screen.getByAltText("Image analysée")).toHaveAttribute("src", "blob:x");
  });

  it("signale un résultat incertain", () => {
    const uncertain = { ...sampleResult, confidence: 0.45, low_confidence: true };
    render(<Results last={{ result: uncertain, imageUrl: "blob:x" }} classes={CLASSES} onNew={vi.fn()} />);
    expect(screen.getByText(/Confiance faible/)).toBeInTheDocument();
  });

  it("propose de lancer une analyse quand il n'y a encore rien", async () => {
    const onNew = vi.fn();
    render(<Results last={null} classes={CLASSES} onNew={onNew} />);
    expect(screen.getByText(/Aucune analyse/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Analyser une image/ }));
    expect(onNew).toHaveBeenCalled();
  });
});

describe("Écran 4 : Informations sur le modèle", () => {
  const info = {
    framework: "TensorFlow 2.22 / Keras 3",
    architecture: "MobileNetV2",
    classes: CLASSES,
    input_size: [224, 224, 3],
    normalization: "Rescaling",
    model_loaded: true,
    dataset: { name: "Magnetic Tile", images: 1344, split: { train: 940, val: 202, test: 202 } },
    metrics: {
      evaluated_on: "jeu de test (202 images)",
      accuracy: 0.9851, macro_f1: 0.9835, recall_critique: 0.9487, precision_critique: 0.9737,
      per_class: { normal: { precision: 0.99, recall: 0.99, "f1-score": 0.99, support: 143 } },
      confusion_matrix: [[37, 2, 0], [1, 142, 0], [0, 0, 20]],
      confusion_matrix_labels: CLASSES,
    },
    limitations: ["Un seul type de surface."],
    disclaimer: "Prédiction produite par une intelligence artificielle.",
  };

  it("affiche framework, architecture, classes, métriques, limites et mention IA", async () => {
    getModelInfo.mockResolvedValue(info);
    render(<ModelInfo />);
    expect(await screen.findByText("TensorFlow 2.22 / Keras 3")).toBeInTheDocument();
    expect(screen.getByText("MobileNetV2")).toBeInTheDocument();
    expect(screen.getByText("98.5 %")).toBeInTheDocument();
    expect(screen.getByText("Un seul type de surface.")).toBeInTheDocument();
    expect(screen.getByText(/produite par une intelligence artificielle/)).toBeInTheDocument();
    expect(screen.getByText(/Matrice de confusion/)).toBeInTheDocument();
  });

  it("explique que les métriques manquent avant l'entraînement", async () => {
    getModelInfo.mockResolvedValue({ ...info, metrics: null });
    render(<ModelInfo />);
    expect(await screen.findByText(/seront affichées ici après l'entraînement/)).toBeInTheDocument();
  });

  it("affiche l'erreur quand l'API est injoignable", async () => {
    getModelInfo.mockRejectedValue(new Error("Impossible de joindre l'API."));
    render(<ModelInfo />);
    expect(await screen.findByText(/Impossible de joindre l'API/)).toBeInTheDocument();
  });
});

describe("Analyse par lot", () => {
  it("affiche le résultat de chaque image, y compris les erreurs", async () => {
    predictBatch.mockResolvedValue({
      count: 2, succeeded: 1, failed: 1,
      results: [
        { ...sampleResult, filename: "ok.jpg" },
        { filename: "cassee.jpg", error: "invalid_image", message: "Le fichier est vide." },
      ],
    });
    render(<Batch serverState="ready" />);
    await userEvent.upload(document.querySelector('input[type="file"]'), [imageFile("ok.jpg"), imageFile("cassee.jpg")]);
    await userEvent.click(screen.getByRole("button", { name: "Analyser le lot" }));
    expect(await screen.findByText(/1 réussie\(s\) sur 2/)).toBeInTheDocument();
    expect(screen.getByText("Le fichier est vide.")).toBeInTheDocument();
  });

  it("refuse plus de 20 images", async () => {
    render(<Batch serverState="ready" />);
    const files = Array.from({ length: 21 }, (_, i) => imageFile(`i${i}.jpg`));
    await userEvent.upload(document.querySelector('input[type="file"]'), files);
    expect(screen.getByRole("alert")).toHaveTextContent(/Maximum 20/);
    expect(screen.getByRole("button", { name: "Analyser le lot" })).toBeDisabled();
  });
});

describe("Historique et statistiques", () => {
  it("affiche les statistiques, l'historique et le lien d'export CSV", async () => {
    getStats.mockResolvedValue({
      total_predictions: 3, by_class: { normal: 2, critique: 1 },
      average_confidence: 0.9, average_processing_time_ms: 25,
      low_confidence_count: 1,
      feedback: { correct: 1, incorrect: 1, agreement_rate: 0.5 },
    });
    getHistory.mockResolvedValue({
      items: [{ id: 1, created_at: "2026-12-26T10:00:00+00:00", filename: "a.jpg",
                predicted_class: "normal", confidence: 0.97, feedback: "correct", true_class: null }],
    });
    render(<History />);
    expect(await screen.findByText("Analyses effectuées")).toBeInTheDocument();
    expect(screen.getByText("a.jpg")).toBeInTheDocument();
    expect(screen.getByText("50 %")).toBeInTheDocument(); // accord utilisateur
    expect(screen.getByRole("link", { name: "Exporter en CSV" })).toHaveAttribute(
      "href", "http://api/history/export.csv");
  });

  it("propose de réessayer en cas d'erreur", async () => {
    getStats.mockRejectedValue(new Error("Impossible de joindre l'API."));
    getHistory.mockRejectedValue(new Error("Impossible de joindre l'API."));
    render(<History />);
    expect(await screen.findByRole("button", { name: "Réessayer" })).toBeInTheDocument();
  });
});
