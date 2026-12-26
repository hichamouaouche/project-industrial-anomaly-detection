"""Télécharge le dataset Magnetic Tile Surface Defects et le regroupe en 3 classes.

    python scripts/prepare_dataset.py

Résultat : data/dataset/{normal,superficiel,critique}/*.jpg

Regroupement (choix de l'équipe, à justifier dans le rapport) :
    normal      <- Free
    superficiel <- Uneven, Fray
    critique    <- Crack, Break, Blowhole
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/abin24/Magnetic-tile-defect-datasets./archive/refs/heads/master.zip"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MAPPING = {
    "MT_Free": "normal",
    "MT_Uneven": "superficiel",
    "MT_Fray": "superficiel",
    "MT_Crack": "critique",
    "MT_Break": "critique",
    "MT_Blowhole": "critique",
}


def prepare(data_dir: Path = DATA) -> Path:
    out = data_dir / "dataset"
    if out.exists() and any(out.rglob("*.jpg")):
        print(f"Dataset déjà prêt : {out}")
        return out

    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "dataset.zip"
    if not archive.exists():
        print("Téléchargement du dataset...")
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(raw)

    src = next(p for p in raw.iterdir() if p.is_dir())
    counts = {}
    for folder, cls in MAPPING.items():
        target = out / cls
        target.mkdir(parents=True, exist_ok=True)
        for f in sorted((src / folder / "Imgs").glob("*.jpg")):   # les .png sont des masques
            shutil.copy2(f, target / f"{folder}_{f.name}")
            counts[cls] = counts.get(cls, 0) + 1
    print("Images par classe :", counts)
    return out


if __name__ == "__main__":
    try:
        prepare()
    except Exception as exc:
        sys.exit(f"Échec de la préparation du dataset : {exc}")
