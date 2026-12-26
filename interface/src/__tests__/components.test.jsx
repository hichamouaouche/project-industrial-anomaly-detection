import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import ProbabilityChart from "../components/ProbabilityChart.jsx";
import FeedbackBox from "../components/FeedbackBox.jsx";
import ServerStatus from "../components/ServerStatus.jsx";

vi.mock("../api.js", () => ({ sendFeedback: vi.fn() }));
import { sendFeedback } from "../api.js";

describe("ProbabilityChart", () => {
  it("affiche les classes par probabilité décroissante", () => {
    render(<ProbabilityChart probabilities={{ normal: 0.1, critique: 0.85, superficiel: 0.05 }} />);
    const items = screen.getAllByRole("listitem");
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent("Défaut critique");
    expect(items[0]).toHaveTextContent("85.0 %");
    expect(items[2]).toHaveTextContent("Défaut superficiel");
  });
});

describe("ServerStatus", () => {
  it.each([
    ["ready", /modèle prêt/],
    ["no-model", /modèle non chargé/],
    ["offline", /injoignable/],
  ])("affiche l'état %s", (state, text) => {
    render(<ServerStatus status={{ state }} />);
    expect(screen.getByRole("status")).toHaveTextContent(text);
  });
});

describe("FeedbackBox", () => {
  const classes = ["critique", "normal", "superficiel"];

  it("ne s'affiche pas si la prédiction n'a pas été enregistrée", () => {
    const { container } = render(
      <FeedbackBox predictionId={null} predictedClass="normal" classes={classes} />
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("envoie « correcte » puis remercie l'utilisateur", async () => {
    sendFeedback.mockResolvedValue({});
    render(<FeedbackBox predictionId={5} predictedClass="normal" classes={classes} />);
    await userEvent.click(screen.getByRole("button", { name: /Correcte/ }));
    expect(sendFeedback).toHaveBeenCalledWith(5, { correct: true, true_class: null });
    expect(await screen.findByText(/Merci pour votre retour/)).toBeInTheDocument();
  });

  it("propose la classe réelle (sans la classe prédite) quand c'est incorrect", async () => {
    sendFeedback.mockResolvedValue({});
    render(<FeedbackBox predictionId={5} predictedClass="normal" classes={classes} />);
    await userEvent.click(screen.getByRole("button", { name: /Incorrecte/ }));
    const select = screen.getByRole("combobox");
    expect(screen.queryByRole("option", { name: "État normal" })).not.toBeInTheDocument();
    await userEvent.selectOptions(select, "critique");
    await userEvent.click(screen.getByRole("button", { name: "Envoyer" }));
    expect(sendFeedback).toHaveBeenCalledWith(5, { correct: false, true_class: "critique" });
  });

  it("affiche l'erreur si l'envoi échoue", async () => {
    sendFeedback.mockRejectedValue(new Error("Prédiction 5 introuvable."));
    render(<FeedbackBox predictionId={5} predictedClass="normal" classes={classes} />);
    await userEvent.click(screen.getByRole("button", { name: /Correcte/ }));
    expect(await screen.findByText("Prédiction 5 introuvable.")).toBeInTheDocument();
  });
});
