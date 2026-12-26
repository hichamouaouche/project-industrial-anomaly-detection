import { getHealth, predict, predictBatch, sendFeedback } from "../api.js";
import { imageFile } from "./helpers.js";

const jsonResponse = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("client de l'API", () => {
  beforeEach(() => {
    globalThis.fetch = vi.fn();
  });

  it("getHealth appelle GET /health", async () => {
    fetch.mockResolvedValue(jsonResponse({ status: "ok", model_loaded: true }));
    const res = await getHealth();
    expect(res.model_loaded).toBe(true);
    expect(fetch.mock.calls[0][0]).toMatch(/\/health$/);
  });

  it("predict envoie l'image en multipart avec le paramètre gradcam", async () => {
    fetch.mockResolvedValue(jsonResponse({ predicted_class: "normal" }));
    await predict(imageFile(), { gradcam: true });
    const [url, options] = fetch.mock.calls[0];
    expect(url).toMatch(/\/predict\?gradcam=true$/);
    expect(options.method).toBe("POST");
    expect(options.body).toBeInstanceOf(FormData);
    expect(options.body.get("file").name).toBe("photo.jpg");
  });

  it("predictBatch envoie tous les fichiers sous le champ « files »", async () => {
    fetch.mockResolvedValue(jsonResponse({ count: 2 }));
    await predictBatch([imageFile("a.jpg"), imageFile("b.jpg")]);
    expect(fetch.mock.calls[0][1].body.getAll("files")).toHaveLength(2);
  });

  it("sendFeedback envoie du JSON", async () => {
    fetch.mockResolvedValue(jsonResponse({ id: 3, feedback: "incorrect" }));
    await sendFeedback(3, { correct: false, true_class: "normal" });
    const [url, options] = fetch.mock.calls[0];
    expect(url).toMatch(/\/predictions\/3\/feedback$/);
    expect(JSON.parse(options.body)).toEqual({ correct: false, true_class: "normal" });
  });

  it("remonte le message d'erreur JSON renvoyé par l'API", async () => {
    fetch.mockResolvedValue(
      jsonResponse({ error: "invalid_image", message: "Le fichier est vide." }, 400)
    );
    await expect(predict(imageFile())).rejects.toMatchObject({
      message: "Le fichier est vide.",
      status: 400,
    });
  });

  it("donne un message clair quand l'API est injoignable", async () => {
    fetch.mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(predict(imageFile())).rejects.toThrow(/Impossible de joindre l'API/);
  });

  it("garde un message par défaut si la réponse d'erreur n'est pas du JSON", async () => {
    fetch.mockResolvedValue(new Response("<html>oups</html>", { status: 502 }));
    await expect(getHealth()).rejects.toThrow("Erreur 502");
  });
});
