<p align="center">
  <img src="assets/logos/enset.png" alt="ENSET Mohammedia" height="95">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/uh2c.png" alt="Université Hassan II de Casablanca" height="95">
</p>

<h1 align="center">SurfaceGuard</h1>
<h3 align="center">Classification d'anomalies industrielles à partir d'images</h3>

<p align="center">
  Projet intégrateur <b>Deep Learning &amp; Machine Learning</b> — Projet 3<br>
  École Normale Supérieure de l'Enseignement Technique de Mohammedia · Université Hassan II de Casablanca
</p>

<p align="center">
  <b>Équipe</b> : Hicham Ouaouche · Ait El Mahjoub Abdessamad &nbsp;—&nbsp; <b>Encadrante</b> : Pre. Asmae Ouhmida
</p>

![Accueil](results/captures/accueil.jpg)

SurfaceGuard est une application complète qui analyse l'image d'une surface ou d'un équipement et prédit son état :

| Classe | Signification |
|---|---|
| `normal` | état normal |
| `superficiel` | défaut superficiel |
| `critique` | défaut critique |

---

## Démonstration vidéo

Parcours complet de l'application, enregistré en direct : accueil, prédiction avec Grad-CAM, retour utilisateur, gestion d'erreur, analyse par lot, historique, informations du modèle et documentation de l'API.

[![Aperçu de la démonstration (accéléré ×4)](assets/demo/apercu_demo.gif)](assets/demo/demo_video.mp4)

*Aperçu accéléré (×4, 36 s). **[▶ Voir la vidéo complète (2 min 25, sans voix)](assets/demo/demo_video.mp4)** — le lecteur s'ouvre directement dans GitHub.*

---

## Résumé

Nous avons développé **SurfaceGuard**, une application web qui analyse l'image de la surface d'un équipement et indique s'il est en *état normal*, s'il présente un *défaut superficiel* ou un *défaut critique*, avec un niveau de confiance. Le modèle, un réseau **MobileNetV2** affiné avec **TensorFlow / Keras**, atteint **98,5 % d'accuracy** et un F1 macro de 0,98 sur un jeu de test de 202 images, contre 70,8 % et 0,28 pour un petit CNN de référence qui ne détecte aucun défaut.

Le modèle est exposé par une **API FastAPI** (`/health`, `/model-info`, `/predict`) et utilisé par une **interface React** qui affiche la classe prédite, la confiance, les trois classes les plus probables, un graphique des probabilités et une carte **Grad-CAM**. Cinq fonctions complémentaires ont été ajoutées : Grad-CAM, historique en base SQLite, export CSV, analyse par lot, retour utilisateur avec tableau de bord.

Le projet présente aussi honnêtement ses limites : jeu de données petit et déséquilibré, regroupement des classes décidé par l'équipe, score probablement optimiste, et défauts critiques encore manqués dans environ 1 cas sur 20.

### Chiffres clés

| Indicateur | Valeur |
|---|---|
| Images du jeu de données | 1 344 (6 types d'origine regroupés en 3 classes) |
| Accuracy sur le test (202 images) | **98,5 %** (référence : 70,8 %) |
| F1 macro sur le test | **0,98** (référence : 0,28) |
| Rappel « défaut critique » | **94,9 %** (37 sur 39) |
| Temps de prédiction (CPU) | ≈ 90 à 130 ms par image |
| Tests automatisés | 17 (API) + 44 (interface), tous réussis |

## Sommaire

0. [Démonstration vidéo](#démonstration-vidéo)
1. [Livrables](#1-livrables)
2. [Contexte et problématique](#2-contexte-et-problématique)
3. [Objectifs de l'application](#3-objectifs-de-lapplication)
4. [Données](#4-données)
5. [Prétraitement](#5-prétraitement)
6. [Modèle de référence et modèle amélioré](#6-modèle-de-référence-et-modèle-amélioré)
7. [Architecture générale](#7-architecture-générale)
8. [API](#8-api)
9. [Interface](#9-interface)
10. [Tests et résultats](#10-tests-et-résultats)
11. [Installation et lancement](#11-installation-et-lancement)
12. [Limites et perspectives](#12-limites-et-perspectives)
13. [Structure du dépôt](#13-structure-du-dépôt)
14. [Glossaire](#14-glossaire)
15. [Organisation du travail et références](#15-organisation-du-travail-et-références)

---

## 1. Livrables

| Livrable | Emplacement |
|---|---|
| Notebook d'entraînement et d'évaluation (référence + amélioré) | [`notebooks/entrainement_evaluation.ipynb`](notebooks/entrainement_evaluation.ipynb) |
| Modèle retenu | `models/best_model.keras` (+ `baseline_model.keras`, `model_info.json`) |
| API FastAPI | [`backend/`](backend/) |
| Interface React | [`interface/`](interface/) |
| Tests de l'API | [`tests/`](tests/) |
| Tests de l'interface | [`interface/src/__tests__/`](interface/src/__tests__/) |
| Résultats (matrices de confusion, courbes, Grad-CAM, comparaison) | [`results/`](results/) |
| Captures d'écran de l'interface | [`results/captures/`](results/captures/) |
| Vidéo de démonstration (2 min 25) | [`assets/demo/demo_video.mp4`](assets/demo/demo_video.mp4) |
| Dépendances | [`backend/requirements.txt`](backend/requirements.txt), [`interface/package.json`](interface/package.json) |

## 2. Contexte et problématique

Dans l'industrie, le contrôle qualité des surfaces (métal, céramique, matériaux magnétiques…) repose encore souvent sur l'inspection visuelle. Elle est lente, répétitive et variable d'un opérateur à l'autre. Un défaut non détecté peut provoquer une panne, un rebut coûteux ou un risque de sécurité, alors qu'une fausse alerte ralentit la production.

La vision par ordinateur et l'apprentissage profond permettent d'automatiser un premier tri : un réseau de neurones convolutif apprend à reconnaître la texture d'une surface saine et à distinguer différents types de défauts. L'enjeu n'est pas seulement de classer correctement, mais aussi de **rendre le résultat utilisable** : donner un niveau de confiance, expliquer où se trouve le défaut et signaler les cas incertains pour qu'un technicien intervienne.

> **Problématique.** *Comment concevoir une application complète — du modèle de Deep Learning jusqu'à l'interface utilisateur — qui classe l'image d'un équipement en trois états (normal, défaut superficiel, défaut critique), fournit un résultat interprétable avec son niveau de confiance, et reste honnête sur ses limites ?*

Le projet suit la consigne d'un « projet intégrateur » : passer d'un modèle expérimental à une application intelligente opérationnelle, selon la chaîne

```
Utilisateur → Interface → API → Prétraitement → Modèle → Prédiction → Résultat
```

**Utilisateurs visés**
- **L'opérateur de ligne** : dépose une image, lit le verdict et le message en langage simple.
- **Le responsable qualité** : consulte l'historique, les statistiques et l'accord entre le modèle et les opérateurs.
- **L'équipe technique** : lit les informations du modèle, ses métriques et ses limites, et appelle l'API depuis d'autres outils.

## 3. Objectifs de l'application

**Objectifs fonctionnels**
- Permettre à un utilisateur de fournir une image réelle, de lancer la prédiction depuis une interface et d'obtenir un résultat compréhensible par un non-spécialiste.
- Afficher la classe prédite, le niveau de confiance, les trois classes les plus probables, un graphique des probabilités et le temps de traitement.
- Présenter les informations du modèle : framework, architecture, classes, métriques, limites et mention indiquant que la prédiction est produite par une intelligence artificielle.
- Ajouter au moins trois fonctions complémentaires (cinq ont été réalisées).

**Objectifs techniques**
- Entraîner un **modèle de référence** et un **modèle amélioré**, les comparer sur un jeu de test et sauvegarder le meilleur (`best_model.keras`).
- Exposer le modèle par une API FastAPI (`GET /health`, `GET /model-info`, `POST /predict`) avec chargement du modèle une seule fois et gestion correcte des erreurs.
- Garantir un prétraitement identique à l'entraînement et en production.
- Fournir des tests automatisés, un `README.md`, un `requirements.txt` et un code organisé.

> **Critère de réussite choisi.** Dans un contexte industriel, rater un défaut critique est le pire cas. Nous suivons donc en priorité le **rappel de la classe « critique »**, en plus de l'accuracy et du F1 macro, qui tient compte du déséquilibre entre classes.

### Choix technologiques et justification

| Besoin | Choix | Pourquoi |
|---|---|---|
| Modèle | **MobileNetV2** pré-entraîné (ImageNet) | léger (2,3 M de paramètres), rapide sur CPU (≈ 100 ms), le transfert d'apprentissage compense la petite taille du jeu de données |
| Framework | **TensorFlow / Keras 3** | exigé par le sujet, format `.keras` unique contenant architecture, poids et normalisation |
| API | **FastAPI** | validation automatique, documentation Swagger générée, gestionnaires d'erreurs personnalisés |
| Interface | **React 18 + Vite** | composants réutilisables, démarrage instantané, tests avec Vitest |
| Historique | **SQLite** | module standard de Python : aucune installation, un seul fichier |
| Explicabilité | **Grad-CAM** | fonctionne avec n'importe quel CNN, sans réentraîner, et montre *où* le modèle a regardé |
| Entraînement | **Google Colab (GPU T4)** | GPU gratuit, notebook reproductible |

## 4. Données

Jeu **Magnetic Tile Surface Defects** : **1 344 images** de surfaces de carreaux magnétiques, en niveaux de gris et de tailles variables (par exemple 248 × 373 pixels), réparties en six types : une classe « sans défaut » (*Free*) et cinq types de défauts (*Blowhole, Break, Crack, Fray, Uneven*). Le jeu fournit aussi des masques de vérité terrain, que nous n'utilisons pas pour une classification.

Source : <https://github.com/abin24/Magnetic-tile-defect-datasets> — si vous utilisez ces données, citez l'article des auteurs : *« Saliency of magnetic tile surface defects »* (Huang et al.).

### 4.1 Regroupement en trois classes de gravité

L'énoncé demande trois classes ; le jeu d'origine ne contient pas ces étiquettes. Nous avons donc **regroupé les types de défauts selon leur gravité apparente**. **C'est un choix de l'équipe, pas une norme industrielle** :

| Classe | Types d'origine | Images | Part | Justification |
|---|---|---|---|---|
| `normal` | Free | 952 | 70,8 % | surface sans défaut |
| `superficiel` | Uneven, Fray | 135 | 10,0 % | irrégularité de texture ou effilochage en surface |
| `critique` | Crack, Break, Blowhole | 257 | 19,1 % | fissure, cassure ou trou : atteinte à la structure |

| État normal | Défaut superficiel | Défaut critique |
|:---:|:---:|:---:|
| <img src="samples/exemple_normal.jpg" height="200"> | <img src="samples/exemple_superficiel.jpg" height="200"> | <img src="samples/exemple_critique.jpg" height="200"> |

### 4.2 Découpage des données

Découpage **stratifié** (mêmes proportions de classes partout) avec une graine fixe (42) :

| Jeu | Total | critique | normal | superficiel | Usage |
|---|---|---|---|---|---|
| Entraînement (70 %) | 940 | 180 | 666 | 94 | apprentissage |
| Validation (15 %) | 202 | 38 | 143 | 21 | réglages et choix du modèle |
| Test (15 %) | 202 | 39 | 143 | 20 | évaluation finale, utilisé une seule fois |

> **Deux limites de la base.** (1) Elle est **déséquilibrée** : la classe « superficiel » ne compte que 135 images, dont 20 en test. (2) Le découpage est aléatoire : des images très proches (même plaque, zones voisines) peuvent se retrouver en entraînement et en test, ce qui peut rendre les scores **optimistes**. Nous n'avons pas d'information sur la plaque d'origine pour l'éviter.

Les images d'exemple de `samples/` sont tirées du **jeu de test** et correctement classées.

## 5. Prétraitement

Le prétraitement est écrit **une seule fois** dans [`backend/preprocessing.py`](backend/preprocessing.py) et **importé à la fois par le notebook d'entraînement et par l'API**. C'est la garantie que le modèle reçoit exactement les mêmes données à l'entraînement et en production (absence de *training/serving skew*).

| Étape | Détail | Où |
|---|---|---|
| Validation du fichier | non vide, ≤ 10 Mo, image décodable, JPEG / PNG / BMP / WEBP, côté ≥ 32 px | API |
| Conversion | RGB (3 canaux, attendus par MobileNetV2) | API et notebook |
| Redimensionnement | 224 × 224 pixels, interpolation bilinéaire (PIL) | API et notebook |
| Normalisation | couche `Rescaling` **intégrée au modèle** : 1/255 (référence) ou 1/127,5 − 1 pour [−1, 1] (MobileNetV2) | modèle |
| Augmentation | flips horizontal/vertical, rotation ±5 %, zoom ±10 % (entraînement uniquement) | notebook |

**Pourquoi la normalisation est dans le modèle ?** L'API n'a ainsi qu'à redimensionner l'image : elle ne peut pas appliquer une mise à l'échelle différente de celle de l'entraînement. Cette cohérence a été vérifiée : le chemin complet de l'API (`Predictor` + `preprocess_bytes`) redonne les mêmes prédictions que le notebook sur 50 images de test (**100 % d'accord**).

**Augmentation de données.** Seules des transformations géométriques sont utilisées. Notre première version modifiait aussi le contraste et la luminosité ; nous les avons retirés, car ces variations peuvent masquer l'information des défauts subtils (voir 6.3).

## 6. Modèle de référence et modèle amélioré

Entraînement : **TensorFlow 2.22 / Keras 3** sur **Google Colab (GPU T4)**, reproductible avec le notebook [`notebooks/entrainement_evaluation.ipynb`](notebooks/entrainement_evaluation.ipynb). Le meilleur modèle est choisi sur le **F1 macro de validation** (jamais sur le test).

### 6.1 Modèle de référence : petit CNN

- Entrée 224 × 224 × 3, `Rescaling(1/255)`.
- Trois blocs *Conv2D (32, 64, 128) → BatchNormalization → ReLU → MaxPooling*, puis une convolution 128 filtres, *GlobalAveragePooling*, `Dense(64)` et `Dense(3, softmax)`.
- 249 955 paramètres ; Adam (lr 1e-3), jusqu'à 40 époques, arrêt anticipé. **Ni augmentation, ni poids de classes.**

Il sert de point de comparaison. Il n'a pas appris à distinguer les défauts : il prédit toujours « normal ».

![Courbes d'apprentissage du modèle de référence](results/training_curves_baseline.png)

### 6.2 Modèle amélioré : transfert d'apprentissage MobileNetV2

- **Réseau pré-entraîné** MobileNetV2 (ImageNet) sans sa tête, suivi de *GlobalAveragePooling*, `Dropout(0,3)` et `Dense(3, softmax)` : 2 261 827 paramètres.
- **Augmentation géométrique** des images d'entraînement.
- **Poids de classes** égaux à la racine carrée des poids « balanced » (critique 1,32 ; normal 0,69 ; superficiel 1,82), pour compenser le déséquilibre sans trop pénaliser la classe normale.
- **Fine-tuning en deux étapes** : (1) tête seule, lr 1e-3, 10 époques ; (2) tout le réseau de base (couches BatchNorm gelées), lr 1e-4, jusqu'à 40 époques, avec *EarlyStopping* et *ReduceLROnPlateau*.

![Courbes d'apprentissage du modèle amélioré](results/training_curves_improved.png)

*Étape 1 puis fine-tuning à partir de l'époque 10. Les courbes d'entraînement et de validation convergent vers environ 98 % d'accuracy.*

### 6.3 Itération : ce qui a été corrigé

Notre première version du modèle amélioré donnait de mauvais résultats. Nous l'avons analysée puis corrigée :

| Version | Réglages | Accuracy test | F1 macro | Précision « critique » |
|---|---|---|---|---|
| V1 | fine-tuning des 40 dernières couches à lr 1e-5, poids « balanced », contraste et luminosité aléatoires | 62,4 % | 0,64 | 34,9 % |
| **Finale** | fine-tuning de tout le réseau à lr 1e-4 (40 époques max), poids atténués (racine carrée), augmentation géométrique seulement | **98,5 %** | **0,98** | **97,4 %** |

En V1, le modèle détectait presque tous les défauts critiques (rappel 94,9 %) mais classait **65 images normales sur 143 comme critiques** : beaucoup de fausses alertes. Le fine-tuning trop timide et les poids de classes trop agressifs en sont, selon nous, les causes principales. *Nous n'avons pas isolé l'effet de chaque modification* (pas d'étude d'ablation) : c'est une hypothèse plausible, pas une preuve.

## 7. Architecture générale

Chaque couche est indépendante et communique avec la suivante par HTTP et JSON.

```mermaid
flowchart LR
    U[Utilisateur] --> I[Interface React]
    I -->|HTTP + JSON| A[API FastAPI]
    A --> P[Prétraitement]
    P --> M[Modèle Keras]
    M --> R[Classe + confiance + Grad-CAM]
    R -->|JSON| I
    A --> D[(SQLite : historique)]
```

| Couche | Technologie | Fichiers |
|---|---|---|
| Interface | React 18 + Vite, CSS pur | `interface/src/` |
| API | FastAPI, Uvicorn, Pydantic | `backend/app.py` |
| Prétraitement | Pillow, NumPy | `backend/preprocessing.py` |
| Modèle | TensorFlow / Keras, chargé une fois au démarrage | `backend/model_service.py`, `models/best_model.keras` |
| Explicabilité | Grad-CAM | `backend/model_service.py`, `backend/gradcam.py` |
| Historique | SQLite (module standard Python) | `backend/database.py` |
| Tests | pytest (API), Vitest + Testing Library (interface) | `tests/`, `interface/src/__tests__/` |

### 7.1 Déroulé d'une prédiction

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant UI as Interface React
    participant API as API FastAPI
    participant PRE as Prétraitement
    participant MOD as Modèle Keras
    participant DB as SQLite
    U->>UI: choisit une image
    UI->>API: POST /predict (multipart, ?gradcam=true)
    API->>PRE: valider le fichier, convertir en RGB, redimensionner 224×224
    PRE-->>API: tableau 224×224×3
    API->>MOD: predict (le modèle est déjà en mémoire)
    MOD-->>API: probabilités des 3 classes
    opt carte demandée
        API->>MOD: Grad-CAM sur la classe prédite
        MOD-->>API: carte de chaleur superposée (PNG base64)
    end
    API->>DB: enregistrer les métadonnées (sans l'image)
    API-->>UI: JSON (classe, confiance, top 3, probabilités, temps, message)
    UI-->>U: résultat, jauge, graphique, Grad-CAM
```

### 7.2 Modules du backend

| Fichier | Rôle | Éléments principaux |
|---|---|---|
| `backend/app.py` | application FastAPI et routes | `create_app()`, gestionnaires d'erreurs JSON, `build_message()`, constantes `LOW_CONFIDENCE = 0.70` et `MAX_BATCH = 20` |
| `backend/preprocessing.py` | validation et prétraitement des images | `load_image()`, `preprocess()`, `preprocess_bytes()`, `InvalidImageError`, `ImageTooLargeError` |
| `backend/model_service.py` | chargement et inférence | classe `Predictor` : `load()`, `predict()`, `gradcam()` ; TensorFlow importé seulement au chargement |
| `backend/gradcam.py` | rendu de la carte de chaleur | palette de couleurs, superposition PNG encodée en base64 |
| `backend/database.py` | historique et statistiques | classe `Database` : ajout, liste, retour utilisateur, `stats()` |

### 7.3 Base de données

Une seule table SQLite, `predictions`. **Aucune image n'est stockée** :

| Colonne | Type | Contenu |
|---|---|---|
| `id` | INTEGER, clé primaire | identifiant de la prédiction |
| `created_at` | TEXT | date et heure UTC |
| `filename` | TEXT | nom du fichier envoyé |
| `predicted_class` | TEXT | `critique`, `normal` ou `superficiel` |
| `confidence` | REAL | probabilité de la classe prédite |
| `probabilities` | TEXT (JSON) | probabilités des trois classes |
| `processing_time_ms` | REAL | temps d'inférence |
| `feedback` | TEXT | `correct`, `incorrect` ou vide |
| `true_class` | TEXT | classe réelle indiquée par l'utilisateur (si incorrect) |

### 7.4 Choix de conception
- **Un seul prétraitement** partagé entre notebook et API (section 5).
- **Modèle chargé une seule fois** au démarrage de l'API (gestionnaire `lifespan` de FastAPI), avec une inférence d'échauffement : les requêtes suivantes ne paient pas le coût du chargement.
- **Pas de stockage des images** : seules les métadonnées de chaque prédiction (nom du fichier, classe, probabilités, temps) sont conservées dans l'historique.
- **Séparation nette** : l'interface n'importe aucun code Python ; elle ne connaît que le contrat JSON de l'API. L'adresse de l'API se règle par une variable d'environnement (`VITE_API_URL`).
- **Dépendances testables** : TensorFlow n'est importé qu'au chargement du modèle, ce qui permet de tester l'API avec un faux prédicteur, sans modèle ni GPU.

## 8. API

Documentation interactive (Swagger) : <http://127.0.0.1:8000/docs>.

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du serveur et du modèle : `{"status":"ok","model_loaded":true}` |
| GET | `/model-info` | framework, architecture, classes, taille d'entrée, normalisation, métriques, limites, mention IA |
| POST | `/predict` | image → classe, confiance, top 3, probabilités, temps, message (`?gradcam=true` pour la carte Grad-CAM) |
| POST | `/predict-batch` | jusqu'à 20 images en une requête |
| GET | `/history` | historique des prédictions (SQLite) |
| GET | `/history/export.csv` | export CSV de l'historique (UTF-8 avec BOM, lisible dans Excel) |
| POST | `/predictions/{id}/feedback` | retour utilisateur : correcte / incorrecte |
| GET | `/stats` | statistiques du tableau de bord |

**Exemple**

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

**Gestion des erreurs** — toujours en JSON `{"error": "<code>", "message": "<explication>"}`, jamais une page d'erreur brute :

| Situation | HTTP | `error` |
|---|---|---|
| fichier vide, non image, format non pris en charge, image trop petite ou corrompue | 400 | `invalid_image` |
| fichier de plus de 10 Mo (lu au plus 10 Mo + 1 octet) | 413 | `file_too_large` |
| champ `file` absent ou requête mal formée | 422 | `validation_error` |
| modèle non chargé (fichier absent) | 503 | `model_not_loaded` |
| route inconnue | 404 | `http_error` |
| échec imprévu d'inférence | 500 | `inference_error` |

Dans l'analyse par lot, une image invalide n'interrompt pas le lot : elle est signalée dans la liste des résultats pendant que les autres sont traitées.

**Configuration par variables d'environnement**

| Variable | Valeur par défaut | Rôle |
|---|---|---|
| `MODEL_PATH` | `models/best_model.keras` | fichier du modèle |
| `MODEL_INFO_PATH` | `models/model_info.json` | métadonnées affichées par `/model-info` |
| `DB_PATH` | `backend/predictions.db` | base SQLite de l'historique |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | origines autorisées (séparées par des virgules) |
| `VITE_API_URL` (interface) | `http://127.0.0.1:8000` | adresse de l'API |

**Contraintes de l'API** : fichier ≤ 10 Mo, formats JPEG / PNG / BMP / WEBP, côté minimal 32 px, 20 images maximum par lot (au-delà : `400 too_many_files`), seuil d'incertitude à 70 % (`low_confidence: true` en dessous).

### Interprétabilité : Grad-CAM

Pour chaque image, l'API peut renvoyer une carte de chaleur **Grad-CAM** : on calcule le gradient du score de la classe prédite par rapport aux activations de la dernière couche convolutive, on le moyenne par canal et on pondère les cartes d'activation. La zone rouge indique les régions qui ont le plus influencé la décision. Le calcul gère les deux architectures du projet (CNN simple et réseau imbriqué dans le modèle).

![Exemples Grad-CAM](results/gradcam_examples.png)

*Exemples sur des images de test. Pour le défaut critique, la zone rouge se place sur la rayure et la marque sombre ; pour le défaut superficiel, sur l'irrégularité de la surface.*

## 9. Interface

Application **React 18** (Vite) à quatre écrans obligatoires et deux écrans complémentaires. Elle communique avec l'API par des requêtes HTTP (`fetch`) et reçoit du JSON. Le graphique des probabilités est réalisé en CSS pur. Le design suit le style d'une console de contrôle industrielle : barre latérale sombre avec icônes, accent ambre, cartes lisibles, jauge de confiance circulaire. Un voyant en bas de la barre latérale indique en permanence l'état de l'API (connectée / modèle non chargé / injoignable).

| Écran | Contenu |
|---|---|
| **1. Accueil** | nom de l'application, finalité, problème traité, trois exemples illustrés, bouton d'accès à la prédiction |
| **2. Prédiction** | glisser-déposer ou parcourir, aperçu de l'image, option Grad-CAM, bouton de lancement, images d'exemple |
| **3. Résultats** | classe prédite, confiance, trois classes les plus probables, graphique des probabilités, temps de traitement, message pour non-spécialiste, Grad-CAM, retour utilisateur |
| **4. Infos modèle** | framework, architecture, classes, métriques, matrice de confusion, comparaison des modèles, limites, mention « produite par une intelligence artificielle » |
| Complémentaires | analyse par lot ; historique avec export CSV et tableau de bord |

**Structure du code de l'interface** (`interface/src/`)

| Dossier / fichier | Contenu |
|---|---|
| `App.jsx` | barre latérale, navigation entre écrans, état partagé (dernier résultat, état du serveur) |
| `api.js` | client HTTP (`fetch`) : prédiction, lot, historique, retour, statistiques, informations du modèle |
| `constants.js` | classes, libellés, couleurs, validation des fichiers, formatage des pourcentages |
| `pages/` | `Home`, `Predict`, `Results`, `Batch`, `History`, `ModelInfo` |
| `components/` | `ClassBadge`, `ProbabilityChart`, `FeedbackBox`, `ServerStatus`, `Icons` |
| `__tests__/` | 44 tests Vitest + Testing Library |

### 9.1 Accueil

Présente l'application et son but, avec un bandeau rappelant les technologies utilisées (MobileNetV2, Grad-CAM, API FastAPI, React), le problème traité et les trois classes illustrées par des images réelles.

![Accueil](results/captures/accueil.jpg)

### 9.2 Prédiction

L'utilisateur dépose une image (glisser-déposer ou « Parcourir »), voit un aperçu, choisit d'activer ou non la carte Grad-CAM, puis lance l'analyse. Trois boutons chargent directement des images d'exemple (une par classe). Les fichiers invalides sont refusés avec un message clair.

![Prédiction](results/captures/prediction.jpg)

### 9.3 Résultats

Après l'analyse, l'écran affiche la **classe prédite** (badge de couleur), une **jauge de confiance**, le **top 3** des classes, le **graphique des probabilités**, le temps de traitement, la carte **Grad-CAM** et un message adapté à un non-spécialiste. L'utilisateur peut enfin indiquer si la prédiction était correcte.

![Résultats](results/captures/resultats.jpg)

### 9.4 Historique et statistiques

Chaque prédiction est enregistrée en base SQLite (sans l'image). Le tableau de bord affiche le nombre d'analyses, la confiance moyenne, le temps moyen, le nombre de résultats incertains, l'accord des utilisateurs et la répartition des classes prédites. Un bouton exporte l'historique en CSV.

![Historique](results/captures/historique.jpg)

### 9.5 Infos modèle

Cet écran lit la route `/model-info` : framework, architecture, entrée attendue, normalisation, données, classes reconnues, performances sur le test, matrice de confusion, limites connues et mention indiquant que la prédiction est produite par une intelligence artificielle.

![Infos modèle](results/captures/infos_modele.jpg)

### 9.6 Fonctions complémentaires (5 réalisées, 3 demandées)

1. **Grad-CAM** : visualisation des zones qui ont influencé la décision.
2. **Historique des prédictions** et sauvegarde en **base de données SQLite**.
3. **Export CSV** de l'historique.
4. **Traitement de plusieurs images** (jusqu'à 20) avec tableau récapitulatif.
5. **Retour utilisateur** (correcte / incorrecte, avec la classe réelle) et **tableau de bord de statistiques**.

**Aide à la décision.** Lorsque la confiance est inférieure à 70 %, l'interface affiche : « le résultat est incertain, une inspection humaine est recommandée ». Les messages sont rédigés pour un non-spécialiste (« une inspection rapide par un technicien est recommandée » pour un défaut critique).

## 10. Tests et résultats

### 10.0 Protocole d'évaluation et définition des métriques

- Le **jeu de validation** sert à régler l'entraînement et à choisir le modèle (F1 macro) ; le **jeu de test** n'est utilisé qu'**une seule fois**, à la fin.
- **Accuracy** : part des images correctement classées.
- **Précision** d'une classe : parmi les images prédites dans cette classe, part de celles qui y appartiennent vraiment (mesure les fausses alertes).
- **Rappel** d'une classe : parmi les images qui appartiennent à cette classe, part de celles qui sont retrouvées (mesure les défauts manqués).
- **F1** : moyenne harmonique de la précision et du rappel ; **F1 macro** : moyenne des F1 des trois classes, qui donne le même poids à la classe rare « superficiel ».
- **Matrice de confusion** : lignes = classe réelle, colonnes = classe prédite.

### 10.1 Résultats du modèle

Mesurés sur le **jeu de test** (202 images), utilisé une seule fois, après le choix du modèle sur la validation.

| Modèle | Accuracy | F1 macro | Rappel « critique » | Précision « critique » | Paramètres | Entraînement |
|---|---|---|---|---|---|---|
| CNN de référence | 70,8 % | 0,28 | 0 % | 0 % | 249 955 | 96 s |
| **MobileNetV2 amélioré** (retenu) | **98,5 %** | **0,98** | **94,9 %** | **97,4 %** | 2 261 827 | 507 s |

| Classe (modèle retenu) | Précision | Rappel | F1 | Images de test |
|---|---|---|---|---|
| critique | 97,4 % | 94,9 % | 0,96 | 39 |
| normal | 98,6 % | 99,3 % | 0,99 | 143 |
| superficiel | 100 % | 100 % | 1,00 | 20 |

| Modèle retenu | Modèle de référence (tout est prédit « normal ») |
|:---:|:---:|
| ![Matrice de confusion](results/confusion_matrix.png) | ![Matrice de confusion de référence](results/confusion_matrix_baseline.png) |

Matrice de confusion du modèle retenu (lignes : classe réelle) :

| | prédit critique | prédit normal | prédit superficiel |
|---|---|---|---|
| **critique** (39) | 37 | 2 | 0 |
| **normal** (143) | 1 | 142 | 0 |
| **superficiel** (20) | 0 | 0 | 20 |

**Lecture.** Sur 202 images de test, le modèle retenu commet **3 erreurs** : deux défauts critiques classés « normal » et une image normale classée « critique ». Toutes les images « superficiel » sont correctement classées. L'accuracy de test a été recalculée indépendamment à partir du modèle sauvegardé et d'un découpage reproduit avec la même graine : 98,51 %, identique.

> **Interprétation prudente.**
> - Le CNN de référence ne détecte aucun défaut : son accuracy reflète seulement la part de la classe majoritaire.
> - Les deux défauts critiques manqués sont l'erreur la plus coûteuse : un rappel « critique » de 94,9 % signifie qu'environ 1 défaut critique sur 20 est raté, ce qui est insuffisant pour remplacer un contrôle humain.
> - Avec 20 images « superficiel » et 39 « critique » en test, une seule erreur change fortement les pourcentages.
> - Le risque de proximité entre images d'entraînement et de test (section 4) peut rendre ce score **optimiste**.

### 10.2 Tests logiciels

| Niveau | Outil | Tests | Ce qui est vérifié |
|---|---|---|---|
| API | pytest + faux prédicteur | 17 | `/health`, `/model-info`, `/predict` (JPEG/PNG, Grad-CAM, confiance faible), fichier vide / non image / format GIF / image trop petite / fichier trop lourd, champ absent, modèle non chargé, route inconnue, lot avec une image invalide, historique, retour utilisateur, statistiques, export CSV, prétraitement |
| Interface | Vitest + Testing Library | 44 | client HTTP (multipart, JSON, erreurs, API injoignable), utilitaires, composants (graphique, état du serveur, retour utilisateur), les 4 écrans, lot, historique, et un **parcours complet** accueil → image → prédiction → résultats → nouvelle analyse |
| Modèle | notebook Colab | — | le modèle sauvegardé est rechargé par le code de l'API : 100 % d'accord avec le notebook sur 50 images, Grad-CAM fonctionnel |
| Bout en bout | manuel, navigateur | — | API lancée avec le vrai `best_model.keras`, interface ouverte dans le navigateur : prédiction avec Grad-CAM, retour utilisateur, historique, export CSV, informations du modèle |

Tous les tests automatisés passent (17 sur 17 et 44 sur 44). Tests d'API manuels avec `curl` sur le vrai modèle : un fichier texte renvoie `400 invalid_image`, une requête sans fichier `422 validation_error`, un fichier vide `400 invalid_image`, et un lot de trois fichiers dont un texte renvoie deux résultats et une erreur ciblée.

**Performance.** Sur le processeur d'un ordinateur personnel (sans GPU), une prédiction prend environ **90 à 130 ms** (champ `processing_time_ms`, hors Grad-CAM) ; le chargement du modèle (27 Mo) n'a lieu qu'une fois au démarrage.

**Un exemple de démonstration mal classé, corrigé.** Lors du test de bout en bout, l'image d'exemple « superficiel » initialement choisie était prédite « normal » à 83 %. Il s'agissait d'une image d'**entraînement**, ce qui rappelle que le modèle n'est pas parfait. Les trois images d'exemple ont été remplacées par des images du **jeu de test** correctement classées.

## 11. Installation et lancement

### 11.1 Backend (Python 3.10 à 3.13 ; modèle entraîné avec TensorFlow 2.22, utilisez une version proche)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload           # http://127.0.0.1:8000  (documentation : /docs)
```

Le modèle `models/best_model.keras` doit exister. Sans lui, l'API démarre mais `/predict` répond `503` avec un message explicite. La base SQLite est créée automatiquement (`backend/predictions.db`, chemin réglable par la variable `DB_PATH`).

### 11.2 Interface (Node.js 18+)

```bash
cd interface
npm install
npm run dev                         # http://localhost:5173
```

L'adresse de l'API se règle dans `interface/.env` (modèle : `.env.example`, variable `VITE_API_URL`).

### 11.3 Entraînement du modèle

Ouvrir `notebooks/entrainement_evaluation.ipynb` sur **Google Colab** (*Exécution → Modifier le type d'exécution → GPU*) et tout exécuter. Le notebook télécharge le dataset, entraîne le modèle de référence puis le modèle amélioré, évalue sur le test et génère `models/best_model.keras`, `models/model_info.json`, `results/confusion_matrix.png`, `results/comparison.csv`… Décompresser les archives téléchargées à la racine du dépôt.

En local : `python scripts/prepare_dataset.py`, puis exécuter le notebook avec Jupyter (GPU fortement conseillé).

### 11.4 Tests

```bash
pip install -r backend/requirements.txt
pytest tests/ -v                    # 17 tests API (sans modèle ni dataset)

cd interface && npm test            # 44 tests interface (API simulée)
```

### 11.5 Reproductibilité

| Élément | Valeur |
|---|---|
| Graine du découpage | 42 (stratifié 70 / 15 / 15) |
| Entraînement | TensorFlow 2.22.0, Keras 3.15.1, Python 3.13 (Colab, GPU T4) |
| Environnement de test local | Python 3.12, TensorFlow 2.22.1 |
| Fichiers produits par le notebook | `models/best_model.keras`, `models/baseline_model.keras`, `models/model_info.json`, `results/comparison.csv`, matrices de confusion, courbes, exemples Grad-CAM |
| Vérification | le notebook recharge le modèle avec le code de l'API et compare 50 prédictions : 100 % d'accord |

### 11.6 Parcours de démonstration

1. Lancer l'API puis l'interface (11.1 et 11.2) et ouvrir <http://localhost:5173>.
2. **Prédiction** → bouton « Exemple : défaut critique » → *Lancer la prédiction* : classe, confiance, top 3, graphique et Grad-CAM.
3. Cliquer sur « Correcte » pour enregistrer un retour.
4. **Plusieurs images** : sélectionner les trois fichiers de `samples/` puis *Analyser le lot*.
5. Envoyer un fichier qui n'est pas une image pour voir la gestion d'erreur.
6. **Historique & stats** puis **Infos modèle**.

### 11.7 Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| Voyant « API injoignable » | l'API n'est pas lancée ou mauvaise adresse | lancer `uvicorn app:app`, vérifier `VITE_API_URL` |
| Voyant « modèle non chargé » / erreur 503 | `models/best_model.keras` absent | relancer l'entraînement ou récupérer le fichier |
| Erreur à l'installation de TensorFlow | version de Python non prise en charge | utiliser Python 3.10 à 3.13 |
| Erreur CORS dans le navigateur | interface servie sur un autre port que 5173 | utiliser le port 5173 ou adapter la configuration CORS de `backend/app.py` |

## 12. Limites et perspectives

**Limites**
- **Un seul type de surface.** Le modèle n'a vu que des carreaux magnétiques : aucune garantie sur d'autres équipements, d'autres caméras ou d'autres éclairages.
- **Petite base, classes déséquilibrées.** 1 344 images, dont seulement 135 « superficiel ». Les métriques de cette classe sont fragiles (20 images de test).
- **Regroupement des classes décidé par l'équipe.** La frontière « superficiel / critique » n'est pas issue d'une norme industrielle ni d'un expert du domaine.
- **Score probablement optimiste.** Découpage aléatoire sans information sur la plaque d'origine.
- **Défauts critiques manqués.** Rappel « critique » de 94,9 % : insuffisant pour remplacer un contrôle humain.
- **Confiance non calibrée.** Le modèle donne souvent 100 % ; ce nombre n'est pas une probabilité d'être correct.
- **Pas d'étude d'ablation** : nous ne savons pas quelle modification a le plus amélioré le modèle.
- **Prototype.** Pas d'authentification, historique non partagé entre utilisateurs, aucune image conservée, pas de déploiement en production.
- La prédiction est produite par une intelligence artificielle et **ne remplace pas l'inspection d'un technicien**.

**Perspectives**
- **Découpage par plaque** et validation croisée pour une évaluation plus fiable.
- **Plus de données** et **validation du regroupement** des classes avec un expert métier.
- **Détection d'anomalies non supervisée** (par exemple sur des jeux comme MVTec AD) pour repérer des défauts jamais vus.
- **Calibration des probabilités** et seuil de rejet pour envoyer les cas douteux à un humain.
- **Localisation des défauts** en exploitant les masques de vérité terrain (segmentation).
- **Capture par caméra**, **authentification**, conteneurisation (Docker) et déploiement.

**Conclusion.** Nous avons réalisé la chaîne complète demandée par le projet intégrateur : un modèle de Deep Learning entraîné et évalué, exposé par une API FastAPI testée, et utilisé par une interface React qui rend le résultat compréhensible et signale ses limites. Le passage d'un modèle expérimental à une application opérationnelle a surtout montré l'importance de trois points : un prétraitement unique pour l'entraînement et la production, une évaluation honnête (jeu de test réservé, limites clairement indiquées) et des tests automatisés à chaque niveau. L'itération sur la recette d'entraînement nous a aussi appris à diagnostiquer un modèle (fausses alertes, déséquilibre des classes) plutôt qu'à se fier à l'accuracy seule.

## 13. Structure du dépôt

```
assets/logos/   logos de l'ENSET et de l'Université Hassan II
assets/demo/    vidéo de démonstration (demo_video.mp4) et aperçu animé (apercu_demo.gif)
backend/        API FastAPI (app.py), preprocessing.py, model_service.py, gradcam.py, database.py
interface/      Interface React (Vite) : src/pages, src/components, src/__tests__
models/         best_model.keras, baseline_model.keras, model_info.json
notebooks/      entrainement_evaluation.ipynb (modèle de référence + modèle amélioré)
scripts/        prepare_dataset.py (téléchargement + regroupement des classes)
tests/          test_api.py, conftest.py (pytest)
samples/        images d'exemple (une par classe, issues du jeu de test)
results/        matrices de confusion, courbes, comparison.csv, Grad-CAM, captures/
```

## 14. Glossaire

| Terme | Définition |
|---|---|
| **CNN** | réseau de neurones convolutif, adapté aux images |
| **Transfert d'apprentissage** | réutiliser un réseau déjà entraîné sur un grand jeu (ImageNet) puis l'adapter à notre problème |
| **Fine-tuning** | réentraîner tout ou partie du réseau pré-entraîné avec un petit taux d'apprentissage |
| **Grad-CAM** | carte de chaleur montrant les zones de l'image qui ont le plus influencé la décision |
| **Softmax** | fonction qui transforme les scores du réseau en probabilités dont la somme vaut 1 |
| **Poids de classes** | coefficients qui donnent plus d'importance aux classes rares pendant l'entraînement |
| **Training/serving skew** | différence de traitement des données entre l'entraînement et la production, source d'erreurs silencieuses |
| **Rappel / précision** | défauts retrouvés / fausses alertes évitées (voir 10.0) |

## 15. Organisation du travail et références

| Membre | Parties principales |
|---|---|
| Hicham Ouaouche | préparation des données, notebook d'entraînement et évaluation des modèles, API FastAPI (prétraitement, chargement du modèle, Grad-CAM, base SQLite), tests de l'API, documentation |
| Ait El Mahjoub Abdessamad | interface React (écrans, composants, design), client HTTP, tests de l'interface, images d'exemple, captures d'écran, vidéo de démonstration |

**Références**
- Huang, Y., Qiu, C., Yuan, K. — jeu de données « Magnetic Tile Surface Defects » : <https://github.com/abin24/Magnetic-tile-defect-datasets>.
- Sandler, M. et al. — *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- Selvaraju, R. R. et al. — *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Documentation : TensorFlow / Keras, FastAPI, React, Vite, Vitest.
