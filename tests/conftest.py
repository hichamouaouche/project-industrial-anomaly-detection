import sys
from pathlib import Path

# Permet d'importer les modules du backend (app, preprocessing, ...) depuis les tests.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
