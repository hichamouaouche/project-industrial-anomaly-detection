# SurfaceGuard — Classification d'anomalies industrielles

Projet intégrateur Deep Learning & Machine Learning.
Application complète qui analyse l'image d'une surface ou d'un équipement et prédit son état :

| Classe | Signification |
|---|---|
| `normal` | état normal |
| `superficiel` | défaut superficiel |
| `critique` | défaut critique |

**Équipe** : Hicham Ouaouche · Ait El Mahjoub Abdessamad

```
Utilisateur → Interface React → API FastAPI → Prétraitement → Modèle Keras → Prédiction → Résultat (JSON)
```

## Contenu du dépôt

```
backend/        API FastAPI (app.py), prétraitement, chargement du modèle + Grad-CAM, base SQLite
interface/      Interface React (Vite)
models/         best_model.keras, model_info.json (générés par le notebook)
notebooks/      entrainement_evaluation.ipynb (modèle de référence + modèle amélioré)
scripts/        prepare_dataset.py (téléchargement + regroupement des classes)
tests/          test_api.py (pytest)
samples/        images d'exemple (une par classe, tirées du jeu de test et bien classées)
results/        matrice de confusion, courbes, comparison.csv, exemples Grad-CAM
```

## Données

Jeu **Magnetic Tile Surface Defects** (1 344 images, 6 types de défauts d'origine).
Les types sont regroupés en 3 classes de gravité — **ce regroupement est un choix de l'équipe** :

| Classe | Types d'origine | Images |
|---|---|---|
| `normal` | Free | 952 |
| `superficiel` | Uneven, Fray | 135 |
| `critique` | Crack, Break, Blowhole | 257 |

Le jeu est donc petit et déséquilibré (voir *Limites*). Source : <https://github.com/abin24/Magnetic-tile-defect-datasets.>
Si vous utilisez ces données, citez l'article des auteurs : *« Saliency of magnetic tile surface defects »* (Huang et al.).

## Installation

### 1. Backend (Python 3.10 à 3.13 ; le modèle a été entraîné avec TensorFlow 2.22, utilisez une version proche)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload           # http://127.0.0.1:8000  (documentation : /docs)
```

Le modèle `models/best_model.keras` doit exister (voir *Entraînement*). Sans lui, l'API démarre mais
`/predict` répond `503` avec un message explicite.

### 2. Interface (Node.js 18+)

```bash
cd interface
npm install
npm run dev                         # http://localhost:5173
```

L'adresse de l'API se règle dans `interface/.env` (modèle : `.env.example`).

### 3. Entraînement du modèle

Ouvrir `notebooks/entrainement_evaluation.ipynb` sur **Google Colab** (*Exécution → Modifier le type d'exécution → GPU*) et tout exécuter.
Le notebook télécharge le dataset, entraîne le modèle de référence puis le modèle amélioré, évalue sur le jeu de test et génère :
`models/best_model.keras`, `models/model_info.json`, `results/confusion_matrix.png`, `results/comparison.csv`…
Décompresser les archives téléchargées à la racine du dépôt.

En local : `python scripts/prepare_dataset.py`, puis exécuter le notebook avec Jupyter (le GPU est fortement conseillé).

### 4. Tests

**API** (17 tests, `pytest`) :

```bash
pip install -r backend/requirements.txt
pytest tests/ -v
```

Ces tests utilisent un faux prédicteur : ils ne nécessitent ni le modèle ni le dataset.

**Interface** (44 tests, Vitest + Testing Library) :

```bash
cd interface
npm test
```

Ils couvrent le client HTTP, les composants, les 4 écrans, l'analyse par lot, l'historique et un parcours complet (accueil → image → prédiction → résultats), avec l'API simulée.

Un test de bout en bout avec le vrai modèle a aussi été fait à la main : API lancée avec `best_model.keras`, interface ouverte dans le navigateur, prédiction d'une image avec Grad-CAM, retour utilisateur, historique et export CSV.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du serveur et du modèle |
| GET | `/model-info` | framework, architecture, classes, métriques, limites |
| POST | `/predict` | image → classe, confiance, top 3, probabilités, temps, message (`?gradcam=true` pour la carte Grad-CAM) |
| POST | `/predict-batch` | jusqu'à 20 images en une requête |
| GET | `/history` | historique des prédictions (SQLite) |
| GET | `/history/export.csv` | export CSV de l'historique |
| POST | `/predictions/{id}/feedback` | retour utilisateur : correcte / incorrecte |
| GET | `/stats` | statistiques du tableau de bord |

Exemple :

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@samples/exemple_critique.jpg"
```

Les erreurs sont toujours renvoyées en JSON : `{"error": "<code>", "message": "<explication>"}`
(`400` image invalide, `413` fichier trop lourd, `422` requête incorrecte, `503` modèle non chargé).

## Fonctions de l'application

- **Écrans** : Accueil, Prédiction, Résultats (classe, confiance, top 3, graphique, temps, message), Infos modèle.
- **Fonctions complémentaires** : Grad-CAM, historique en base SQLite, export CSV, analyse de plusieurs images, retour utilisateur (correct / incorrect), tableau de bord de statistiques.
- Si la confiance est inférieure à 70 %, le résultat est signalé comme incertain.

## Résultats

Mesurés sur le **jeu de test** (202 images), utilisé une seule fois, après le choix du modèle sur la validation.
Entraînement : Google Colab, GPU T4, TensorFlow 2.22.

| Modèle | Accuracy | F1 macro | Rappel « critique » | Précision « critique » | Paramètres |
|---|---|---|---|---|---|
| CNN de référence | 70,8 % | 0,28 | 0 % | 0 % | 250 k |
| **MobileNetV2 amélioré** (retenu) | **98,5 %** | **0,98** | **94,9 %** | **97,4 %** | 2,26 M |

Matrice de confusion du modèle retenu (lignes : classe réelle) :

| | prédit critique | prédit normal | prédit superficiel |
|---|---|---|---|
| **critique** (39) | 37 | 2 | 0 |
| **normal** (143) | 1 | 142 | 0 |
| **superficiel** (20) | 0 | 0 | 20 |

À lire avec prudence :
- Le CNN de référence ne détecte aucun défaut : il prédit toujours « normal », son accuracy ne fait que refléter la part de la classe majoritaire.
- Le jeu de test contient seulement 20 défauts superficiels et 39 défauts critiques : une seule erreur change fortement les pourcentages.
- Un score aussi élevé est probablement **optimiste** : le découpage est aléatoire et des images très proches (même plaque) peuvent se trouver à la fois dans l'entraînement et dans le test.

Les courbes, matrices de confusion et exemples Grad-CAM sont dans `results/`.

## Choix techniques

- Le prétraitement est dans un seul fichier (`backend/preprocessing.py`), utilisé à la fois par le notebook et l'API : aucune différence entre entraînement et production.
- La mise à l'échelle des pixels est une couche du modèle (`Rescaling`) : l'API n'a qu'à redimensionner l'image.
- Le modèle est chargé **une seule fois**, au démarrage de l'API.
- Les images envoyées ne sont pas conservées : seules les métadonnées de la prédiction sont enregistrées.

## Limites

- Entraîné uniquement sur des carreaux magnétiques : pas de garantie sur d'autres équipements.
- Peu d'images de défauts superficiels (135) : les métriques de cette classe sont fragiles.
- Des images proches (même plaque) peuvent apparaître dans l'entraînement et le test : les scores peuvent être optimistes.
- Le regroupement en « superficiel » et « critique » est un choix de l'équipe, pas une norme industrielle.
- Prototype pédagogique : la prédiction est produite par une intelligence artificielle et ne remplace pas l'inspection d'un technicien.
