import "@testing-library/jest-dom/vitest";
import { afterEach, vi } from "vitest";
import { cleanup } from "@testing-library/react";

// jsdom n'implémente pas createObjectURL (utilisé pour l'aperçu des images).
URL.createObjectURL = vi.fn(() => "blob:apercu-test");
URL.revokeObjectURL = vi.fn();

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});
