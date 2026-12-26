import { checkImageFile, classLabel, pct, MAX_FILE_MB } from "../constants.js";
import { imageFile } from "./helpers.js";

describe("pct", () => {
  it("formate une probabilité en pourcentage", () => {
    expect(pct(0.9437)).toBe("94.4 %");
    expect(pct(0.5, 0)).toBe("50 %");
  });
  it("affiche un tiret quand la valeur est absente", () => {
    expect(pct(null)).toBe("—");
    expect(pct(undefined)).toBe("—");
  });
});

describe("classLabel", () => {
  it("traduit les classes connues et laisse les autres telles quelles", () => {
    expect(classLabel("normal")).toBe("État normal");
    expect(classLabel("superficiel")).toBe("Défaut superficiel");
    expect(classLabel("critique")).toBe("Défaut critique");
    expect(classLabel("autre")).toBe("autre");
  });
});

describe("checkImageFile", () => {
  it("accepte une image valide", () => {
    expect(checkImageFile(imageFile())).toBeNull();
  });
  it("refuse l'absence de fichier", () => {
    expect(checkImageFile(null)).toMatch(/Aucun fichier/);
  });
  it("refuse un fichier qui n'est pas une image", () => {
    expect(checkImageFile(imageFile("notes.txt", "text/plain"))).toMatch(/pas une image/);
  });
  it("refuse un fichier vide", () => {
    expect(checkImageFile(imageFile("vide.png", "image/png", 0))).toMatch(/vide/);
  });
  it("refuse un fichier trop lourd", () => {
    const big = imageFile("gros.png", "image/png", MAX_FILE_MB * 1024 * 1024 + 1);
    expect(checkImageFile(big)).toMatch(/trop lourd/);
  });
});
