import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App.jsx";
import { imageFile, sampleResult } from "./helpers.js";

vi.mock("../api.js", () => ({
  getHealth: vi.fn(),
  getModelInfo: vi.fn(),
  getStats: vi.fn(),
  getHistory: vi.fn(),
  predict: vi.fn(),
  predictBatch: vi.fn(),
  sendFeedback: vi.fn(),
  exportCsvUrl: () => "#",
}));
import { getHealth, getModelInfo, predict } from "../api.js";

describe("Application complète (parcours utilisateur)", () => {
  beforeEach(() => {
    getHealth.mockResolvedValue({ status: "ok", model_loaded: true });
    getModelInfo.mockResolvedValue({ classes: ["critique", "normal", "superficiel"] });
  });

  it("démarre sur l'accueil et indique que l'API est prête", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "SurfaceGuard" })).toBeInTheDocument();
    expect(await screen.findByText(/API connectée · modèle prêt/)).toBeInTheDocument();
  });

  it("indique que l'API est injoignable", async () => {
    getHealth.mockRejectedValue(new Error("down"));
    render(<App />);
    expect(await screen.findByText("API injoignable")).toBeInTheDocument();
  });

  it("parcours complet : accueil → image → prédiction → résultats → nouvelle analyse", async () => {
    predict.mockResolvedValue(sampleResult);
    render(<App />);

    await userEvent.click(screen.getByRole("button", { name: /Analyser une image/ }));
    expect(screen.getByRole("heading", { name: "Analyser une image" })).toBeInTheDocument();

    await userEvent.upload(document.querySelector('input[type="file"]'), imageFile());
    await userEvent.click(screen.getByRole("button", { name: "Lancer la prédiction" }));

    expect(await screen.findByRole("heading", { name: "Résultat de l'analyse" })).toBeInTheDocument();
    expect(document.querySelector(".confidence-value")).toHaveTextContent("94.0 %");

    await userEvent.click(screen.getByRole("button", { name: "Nouvelle analyse" }));
    expect(screen.getByRole("heading", { name: "Analyser une image" })).toBeInTheDocument();
  });

  it("la navigation par onglets change d'écran", async () => {
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: "Plusieurs images" }));
    expect(screen.getByRole("heading", { name: "Analyser plusieurs images" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Résultats" }));
    expect(screen.getByText(/Aucune analyse pour le moment/)).toBeInTheDocument();
    await waitFor(() => expect(getHealth).toHaveBeenCalled());
  });
});
