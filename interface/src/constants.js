// Libellés et couleurs des classes (les clés correspondent aux classes du modèle).
export const CLASS_STYLE = {
  normal: { label: "État normal", color: "#1f9d63" },
  superficiel: { label: "Défaut superficiel", color: "#d99a00" },
  critique: { label: "Défaut critique", color: "#d6453d" },
};

export const classLabel = (c) => CLASS_STYLE[c]?.label ?? c;
export const classColor = (c) => CLASS_STYLE[c]?.color ?? "#6b7280";
export const pct = (x, digits = 1) =>
  x === null || x === undefined ? "—" : `${(x * 100).toFixed(digits)} %`;

export const MAX_FILE_MB = 10;
export const EXAMPLES = [
  { file: "exemple_normal.jpg", cls: "normal" },
  { file: "exemple_superficiel.jpg", cls: "superficiel" },
  { file: "exemple_critique.jpg", cls: "critique" },
];

// Vérification côté navigateur avant envoi (l'API refait ses propres contrôles).
export function checkImageFile(file) {
  if (!file) return "Aucun fichier sélectionné.";
  if (!file.type.startsWith("image/")) return "Ce fichier n'est pas une image (JPEG, PNG, BMP ou WEBP).";
  if (file.size === 0) return "Le fichier est vide.";
  if (file.size > MAX_FILE_MB * 1024 * 1024) return `Fichier trop lourd (maximum ${MAX_FILE_MB} Mo).`;
  return null;
}
