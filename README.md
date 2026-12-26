# SurfaceGuard — Classification d'anomalies industrielles

Projet intégrateur **Deep Learning & Machine Learning** (Projet 3).
Application complète qui analyse l'image d'une surface ou d'un équipement et prédit son état :

| Classe | Signification |
|---|---|
| `normal` | état normal |
| `superficiel` | défaut superficiel |
| `critique` | défaut critique |

**Équipe** : Hicham Ouaouche · Ait El Mahjoub Abdessamad — **Encadrante** : Pre. Asmae Ouhmida

![Accueil](results/captures/accueil.jpg)

```
Utilisateur → Interface React → API FastAPI → Prétraitement → Modèle Keras → Prédiction → Résultat (JSON)
```

## Sommaire

1. [Livrables](#1-livrables)
2. [Contexte et objectifs](#2-contexte-et-objectifs)
3. [Données](#3-données)
4. [Prétraitement](#4-prétraitement)
5. [Modèles : référence et amélioré](#5-modèles--référence-et-amélioré)
6. [Architecture](#6-architecture)
7. [API](#7-api)
8. [Interface](#8-interface)
9. [Résultats et tests](#9-résultats-et-tests)
10. [Installation et lancement](#10-installation-et-lancement)
11. [Limites et perspectives](#11-limites-et-perspectives)
12. [Structure du dépôt](#12-structure-du-dépôt)

## 1. Livrables

| Livrable | Fichier |
|---|---|
| Rapport (Word) | [`rapport.docx`](rapport.docx) |
| Rapport (PDF) | [`rapport.pdf`](rapport.pdf) |
| Présentation (10 diapositives) | [`presentation.pptx`](presentation.pptx) |
| Script de la vidéo (2 à 3 min) | [`docs/script_video.md`](docs/script_video.md) |
| Notebook d'entraînement et d'évaluation | [`notebooks/entrainement_evaluation.ipynb`](notebooks/entrainement_evaluation.ipynb) |
| Modèle retenu | `models/best_model.keras` (+ `baseline_model.keras`, `model_info.json`) |
| API FastAPI | [`backend/`](backend/) |
| Interface React | [`interface/`](interface/) |
| Tests | [`tests/`](tests/) (API) et [`interface/src/__tests__/`](interface/src/__tests__/) |

## 2. Contexte et objectifs

Le contrôle qualité visuel des surfaces est lent, répétitif et variable d'un opérateur à l'autre ; un défaut non détecté peut coûter cher, une fausse alerte ralentit la production.

**Problématique** : *comment concevoir une application complète — du modèle de Deep Learning jusqu'à l'interface — qui classe l'image d'un équipement en trois états, fournit un résultat interprétable avec sa confiance, et reste honnête sur ses limites ?*

Objectifs :
- **Fonctionnels** : fournir une image, lancer la prédiction, lire classe + confiance + top 3 + graphique + temps, consulter les informations du modèle (avec la mention « prédiction produite par une intelligence artificielle »), et au moins 3 fonctions complémentaires (5 réalisées).
- **Techniques** : modèle de référence et modèle amélioré comparés sur un jeu de test ; API FastAPI (`/health`, `/model-info`, `/predict`) avec modèle chargé une fois et erreurs gérées ; prétraitement identique à l'entraînement ; tests, README, `requirements.txt`.
- **Critère de réussite** : le **rappel de la classe « critique »** (rater un défaut critique est le pire cas), en plus de l'accuracy et du F1 macro.

## 3. Données

Jeu **Magnetic Tile Surface Defects** : 1 344 images de carreaux magnétiques (niveaux de gris), 6 types d'origine.
Source : <https://github.com/abin24/Magnetic-tile-defect-datasets> — si vous utilisez ces données, citez l'article des auteurs : *« Saliency of magnetic tile surface defects »* (Huang et al.).

Les types sont regroupés en 3 classes de gravité — **ce regroupement est un choix de l'équipe, pas une norme industrielle** :

| Classe | Types d'origine | Images | Part |
|---|---|---|---|
| `normal` | Free | 952 | 70,8 % |
| `superficiel` | Uneven, Fray | 135 | 10,0 % |
| `critique` | Crack, Break, Blowhole | 257 | 19,1 % |

| État normal | Défaut superficiel | Défaut critique |
|:---:|:---:|:---:|
| <img src="samples/exemple_normal.jpg" height="200"> | <img src="samples/exemple_superficiel.jpg" height="200"> | <img src="samples/exemple_critique.jpg" height="200"> |

Découpage **stratifié** 70 / 15 / 15 (graine 42) :

| Jeu | Total | critique | normal | superficiel | Usage |
|---|---|---|---|---|---|
| Entraînement | 940 | 180 | 666 | 94 | apprentissage |
| Validation | 202 | 38 | 143 | 21 | réglages, choix du modèle |
| Test | 202 | 39 | 143 | 20 | évaluation finale (utilisé une seule fois) |

Les images d'exemple de `samples/` sont tirées du **jeu de test** et correctement classées.

## 4. Prétraitement

Écrit **une seule fois** dans `backend/preprocessing.py` et importé par le notebook **et** par l'API : aucune différence entre entraînement et production.

| Étape | Détail |
|---|---|
| Validation (API) | non vide, ≤ 10 Mo, image décodable, JPEG / PNG / BMP / WEBP, côté ≥ 32 px |
| Conversion | RGB (3 canaux) |
| Redimensionnement | 224 × 224, interpolation bilinéaire (PIL) |
| Normalisation | couche `Rescaling` **dans le modèle** : 1/255 (référence), 1/127,5 − 1 (MobileNetV2) |
| Augmentation (entraînement) | flips horizontal / vertical, rotation ±5 %, zoom ±10 % |

Vérification : le chemin complet de l'API redonne les mêmes prédictions que le notebook sur 50 images de test (100 % d'accord).

## 5. Modèles : référence et amélioré

Entraînement : **TensorFlow 2.22 / Keras 3**, Google Colab (GPU T4). Choix du modèle sur le **F1 macro de validation**.

**Référence — petit CNN** (249 955 paramètres) : 3 blocs Conv + BatchNorm + MaxPooling, pooling global, `Dense(64)`, softmax. Ni augmentation ni poids de classes. Il prédit toujours « normal ».

**Amélioré — MobileNetV2** (2 261 827 paramètres) : MobileNetV2 pré-entraîné ImageNet + pooling global + `Dropout(0,3)` + `Dense(3, softmax)` ; augmentation géométrique ; poids de classes = racine carrée des poids « balanced » ; fine-tuning en 2 étapes (tête seule à lr 1e-3, puis tout le réseau, BatchNorm gelées, à lr 1e-4 avec arrêt anticipé et réduction du taux d'apprentissage).

![Courbes d'apprentissage du modèle amélioré](results/training_curves_improved.png)

**Itération.** Notre première version du modèle amélioré donnait 62,4 % d'accuracy (65 images normales sur 143 classées « critique »). Corrections : fine-tuning de tout le réseau à lr 1e-4, poids de classes atténués, retrait du contraste/luminosité aléatoires. Résultat : 98,5 %. Nous n'avons **pas** isolé l'effet de chaque modification (pas d'ablation) : c'est une hypothèse plausible, pas une preuve.

## 6. Architecture

| Couche | Technologie | Fichiers |
|---|---|---|
| Interface | React 18 + Vite, CSS pur | `interface/src/` |
| API | FastAPI, Uvicorn, Pydantic | `backend/app.py` |
| Prétraitement | Pillow, NumPy | `backend/preprocessing.py` |
| Modèle | TensorFlow / Keras, chargé une fois | `backend/model_service.py`, `models/best_model.keras` |
| Explicabilité | Grad-CAM | `backend/model_service.py`, `backend/gradcam.py` |
| Historique | SQLite | `backend/database.py` |
| Tests | pytest ; Vitest + Testing Library | `tests/`, `interface/src/__tests__/` |

Choix de conception :
- un seul prétraitement partagé entre notebook et API ;
- modèle chargé **une seule fois** au démarrage (`lifespan` de FastAPI) avec une inférence d'échauffement ;
- les images envoyées **ne sont pas conservées** : seules les métadonnées de la prédiction sont enregistrées ;
- l'interface ne connaît que le contrat JSON de l'API (adresse réglable par `VITE_API_URL`) ;
- TensorFlow n'est importé qu'au chargement du modèle : l'API se teste avec un faux prédicteur, sans modèle ni GPU.

## 7. API

Documentation interactive (Swagger) : <http://127.0.0.1:8000/docs>.

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du serveur et du modèle |
| GET | `/model-info` | framework, architecture, classes, métriques, limites, mention IA |
| POST | `/predict` | image → classe, confiance, top 3, probabilités, temps, message (`?gradcam=true` pour la carte Grad-CAM) |
| POST | `/predict-batch` | jusqu'à 20 images en une requête |
| GET | `/history` | historique des prédictions (SQLite) |
| GET | `/history/export.csv` | export CSV de l'historique |
| POST | `/predictions/{id}/feedback` | retour utilisateur : correcte / incorrecte |
| GET | `/stats` | statistiques du tableau de bord |

Exemple :

```bash
curl -X POST "http://127.0.0.1:8000/predict?gradcam=true" -F "file=@samples/exemple_critique.jpg"
```

```json
{ "id": 6, "predicted_class": "superficiel", "label": "Défaut superficiel",
  "confidence": 1.0, "low_confidence": false,
  "top3": [ {"class": "superficiel", "probability": 1.0}, "..." ],
  "probabilities": { "critique": 0.0, "normal": 0.0, "superficiel": 1.0 },
  "processing_time_ms": 126.5,
  "message": "Le modèle détecte un défaut superficiel avec une confiance de 100 %. ...",
  "disclaimer": "Cette prédiction est produite par une intelligence artificielle...",
  "gradcam": "data:image/png;base64,..." }
```

**Erreurs** — toujours en JSON `{"error": "<code>", "message": "<explication>"}` :

| Situation | HTTP | `error` |
|---|---|---|
| fichier vide, non image, format non pris en charge, image trop petite ou corrompue | 400 | `invalid_image` |
| fichier de plus de 10 Mo | 413 | `file_too_large` |
| champ `file` absent ou requête mal formée | 422 | `validation_error` |
| modèle non chargé | 503 | `model_not_loaded` |
| route inconnue | 404 | `http_error` |
| échec imprévu d'inférence | 500 | `inference_error` |

Dans l'analyse par lot, une image invalide n'interrompt pas le lot : elle est signalée dans la liste des résultats.

**Grad-CAM** : gradient du score de la classe prédite par rapport aux activations de la dernière couche convolutive, moyenné par canal et pondéré ; la zone rouge indique les régions qui ont le plus influencé la décision.

![Exemples Grad-CAM](results/gradcam_examples.png)

## 8. Interface

Application **React 18** (Vite), design de type console industrielle (barre latérale sombre, accent ambre, jauge de confiance). Un voyant indique l'état de l'API. Si la confiance est inférieure à 70 %, le résultat est signalé comme incertain.

### Accueil
Nom, finalité, problème traité, exemples illustrés, accès à la prédiction.

![Accueil](results/captures/accueil.jpg)

### Prédiction
Glisser-déposer ou parcourir, aperçu, option Grad-CAM, images d'exemple, lancement de l'analyse.

![Prédiction](results/captures/prediction.jpg)

### Résultats
Classe prédite, jauge de confiance, top 3, graphique des probabilités, temps de traitement, message pour non-spécialiste, Grad-CAM, retour utilisateur.

![Résultats](results/captures/resultats.jpg)

### Historique et statistiques
Historique en base SQLite, tableau de bord (analyses, confiance moyenne, temps moyen, résultats incertains, accord des utilisateurs, répartition des classes), export CSV.

![Historique](results/captures/historique.jpg)

### Infos modèle
Framework, architecture, entrée, normalisation, classes, performances, limites, mention « produite par une intelligence artificielle ».

![Infos modèle](results/captures/infos_modele.jpg)

### Fonctions complémentaires (5 réalisées, 3 demandées)
1. **Grad-CAM** (zones qui ont influencé la décision)
2. **Historique** des prédictions en **base SQLite**
3. **Export CSV** (UTF-8 avec BOM, lisible dans Excel)
4. **Analyse de plusieurs images** (jusqu'à 20)
5. **Retour utilisateur** (correcte / incorrecte) et **tableau de bord de statistiques**

## 9. Résultats et tests

Mesurés sur le **jeu de test** (202 images), utilisé une seule fois, après le choix du modèle sur la validation.

| Modèle | Accuracy | F1 macro | Rappel « critique » | Précision « critique » | Paramètres | Entraînement |
|---|---|---|---|---|---|---|
| CNN de référence | 70,8 % | 0,28 | 0 % | 0 % | 250 k | 96 s |
| **MobileNetV2 amélioré** (retenu) | **98,5 %** | **0,98** | **94,9 %** | **97,4 %** | 2,26 M | 507 s |

| Classe (modèle retenu) | Précision | Rappel | F1 | Images de test |
|---|---|---|---|---|
| critique | 97,4 % | 94,9 % | 0,96 | 39 |
| normal | 98,6 % | 99,3 % | 0,99 | 143 |
| superficiel | 100 % | 100 % | 1,00 | 20 |

| Modèle retenu | Modèle de référence (tout est prédit « normal ») |
|:---:|:---:|
| ![Matrice de confusion](results/confusion_matrix.png) | ![Matrice de confusion de référence](results/confusion_matrix_baseline.png) |

Sur 202 images, le modèle retenu commet **3 erreurs** : deux défauts critiques classés « normal » et une image normale classée « critique ». L'accuracy a été recalculée indépendamment à partir du modèle sauvegardé et d'un découpage reproduit avec la même graine : 98,51 %.

À lire avec prudence :
- Le CNN de référence ne détecte aucun défaut : son accuracy reflète seulement la part de la classe majoritaire.
- Avec 20 « superficiel » et 39 « critique » en test, une seule erreur change fortement les pourcentages.
- Un rappel « critique » de 94,9 % signifie qu'environ 1 défaut critique sur 20 est raté : insuffisant pour remplacer un contrôle humain.
- Le score est probablement **optimiste** : le découpage est aléatoire et des images très proches (même plaque) peuvent se trouver dans l'entraînement et dans le test.

### Tests

| Niveau | Outil | Tests | Ce qui est vérifié |
|---|---|---|---|
| API | pytest + faux prédicteur | 17 | routes, JPEG/PNG, Grad-CAM, confiance faible, fichiers invalides, modèle non chargé, lot, historique, retour, statistiques, CSV |
| Interface | Vitest + Testing Library | 44 | client HTTP, composants, 4 écrans, lot, historique, parcours complet accueil → prédiction → résultats |
| Modèle | notebook Colab | — | 100 % d'accord avec l'API sur 50 images ; Grad-CAM fonctionnel |
| Bout en bout | manuel, navigateur | — | API avec le vrai modèle + interface : prédiction, Grad-CAM, retour, historique, CSV |

Tous les tests automatisés passent. Sur le processeur d'un ordinateur personnel (sans GPU), une prédiction prend environ **90 à 130 ms**.

## 10. Installation et lancement

### Backend (Python 3.10 à 3.13 ; modèle entraîné avec TensorFlow 2.22, utilisez une version proche)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload           # http://127.0.0.1:8000  (documentation : /docs)
```

Le modèle `models/best_model.keras` doit exister. Sans lui, l'API démarre mais `/predict` répond `503` avec un message explicite.

### Interface (Node.js 18+)

```bash
cd interface
npm install
npm run dev                         # http://localhost:5173
```

L'adresse de l'API se règle dans `interface/.env` (modèle : `.env.example`).

### Entraînement du modèle

Ouvrir `notebooks/entrainement_evaluation.ipynb` sur **Google Colab** (*Exécution → Modifier le type d'exécution → GPU*) et tout exécuter. Le notebook télécharge le dataset, entraîne le modèle de référence puis le modèle amélioré, évalue sur le test et génère `models/best_model.keras`, `models/model_info.json`, `results/confusion_matrix.png`, `results/comparison.csv`… Décompresser les archives téléchargées à la racine du dépôt.
En local : `python scripts/prepare_dataset.py`, puis exécuter le notebook avec Jupyter (GPU fortement conseillé).

### Tests

```bash
pip install -r backend/requirements.txt
pytest tests/ -v                    # 17 tests API (sans modèle ni dataset)

cd interface && npm test            # 44 tests interface (API simulée)
```

## 11. Limites et perspectives

**Limites**
- Entraîné uniquement sur des carreaux magnétiques : pas de garantie sur d'autres équipements, caméras ou éclairages.
- Petite base, classes déséquilibrées : 135 images « superficiel » seulement, métriques fragiles (20 images de test).
- Le regroupement « superficiel » / « critique » est un choix de l'équipe, pas une norme industrielle.
- Score probablement optimiste (images proches entre entraînement et test) ; défauts critiques encore manqués (rappel 94,9 %).
- Confiance non calibrée : le modèle donne souvent 100 %, ce n'est pas une probabilité d'être correct.
- Pas d'étude d'ablation ; prototype sans authentification ni déploiement.
- La prédiction est produite par une intelligence artificielle et ne remplace pas l'inspection d'un technicien.

**Perspectives** : découpage par plaque et validation croisée ; plus de données et validation du regroupement par un expert ; détection d'anomalies non supervisée (MVTec AD) ; calibration et seuil de rejet ; segmentation avec les masques de vérité terrain ; caméra, authentification, Docker et déploiement.

## 12. Structure du dépôt

```
backend/        API FastAPI (app.py), preprocessing.py, model_service.py, gradcam.py, database.py
interface/      Interface React (Vite) : src/pages, src/components, src/__tests__
models/         best_model.keras, baseline_model.keras, model_info.json
notebooks/      entrainement_evaluation.ipynb (modèle de référence + modèle amélioré)
scripts/        prepare_dataset.py (téléchargement + regroupement des classes)
tests/          test_api.py, conftest.py (pytest)
samples/        images d'exemple (une par classe, issues du jeu de test)
results/        matrices de confusion, courbes, comparison.csv, Grad-CAM, captures/
docs/           rapport.html (source du PDF), script_video.md
rapport.docx · rapport.pdf · presentation.pptx
```
