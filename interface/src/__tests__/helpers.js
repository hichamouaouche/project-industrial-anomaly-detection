// Données de test partagées : une réponse typique de POST /predict.
export const sampleResult = {
  id: 7,
  filename: "carreau.jpg",
  predicted_class: "critique",
  label: "Défaut critique",
  confidence: 0.94,
  low_confidence: false,
  top3: [
    { class: "critique", label: "Défaut critique", probability: 0.94 },
    { class: "superficiel", label: "Défaut superficiel", probability: 0.04 },
    { class: "normal", label: "État normal", probability: 0.02 },
  ],
  probabilities: { critique: 0.94, superficiel: 0.04, normal: 0.02 },
  processing_time_ms: 31.4,
  message: "Le modèle détecte un défaut critique avec une confiance de 94 %.",
  disclaimer: "Cette prédiction est produite par une intelligence artificielle.",
  gradcam: "data:image/png;base64,AAAA",
};

export const imageFile = (name = "photo.jpg", type = "image/jpeg", size = 2048) =>
  new File([new Uint8Array(size)], name, { type });
