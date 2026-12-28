# 🏺 ARCHA — Archaeological Recognition, Classification & Heritage Analysis

**ARCHA** is an end-to-end Deep Learning system and interactive Streamlit web studio for classifying ancient Egyptian monuments, statues, and Roman pottery vessels, retrieving visually similar pieces from a curated archive, and displaying structured archaeological context.

Every neural network in ARCHA — both the **24-class ResNet18 classifier** and the **128-D Siamese visual-similarity network** — is **implemented and trained completely from scratch in PyTorch** with **zero external pretrained weights**.

🔗 **Live Demo:** [https://archa-artifact-ai.streamlit.app/](https://archa-artifact-ai.streamlit.app/)

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Supported 24 Artifact Classes](#supported-24-artifact-classes)
- [Repository Structure](#repository-structure)
- [Detailed Breakdown of Every Component](#detailed-breakdown-of-every-component)
  - [1. Preprocessing Pipeline (`preprocessing/`)](#1-preprocessing-pipeline-preprocessing)
  - [2. Classification Module (`classification/`)](#2-classification-module-classification)
  - [3. Siamese Network & Visual Retrieval (`siamese_network/`)](#3-siamese-network--visual-retrieval-siamese_network)
  - [4. Interactive Web Studio (`app.py` & `.streamlit/`)](#4-interactive-web-studio-apppy--streamlit)
  - [5. Archaeological Knowledge Base (`artifact_info.py`)](#5-archaeological-knowledge-base-artifact_infopy)
  - [6. Pre-Trained Models & Gallery Index (`models/`)](#6-pre-trained-models--gallery-index-models)
  - [7. Built-In Gallery Thumbnails & Cloud Demo Assets (`assets/gallery/`)](#7-built-in-gallery-thumbnails--cloud-demo-assets-assetsgallery)
  - [8. Dataset Preparation & Management Scripts](#8-dataset-preparation--management-scripts)
  - [9. Evaluation Visualization (`show_confusion_matrix.py`)](#9-evaluation-visualization-show_confusion_matrixpy)
- [Dataset Overview](#dataset-overview)
- [Evaluation Results & Confusion Matrix](#evaluation-results--confusion-matrix)
- [How to Run](#how-to-run)
  - [Prerequisites](#prerequisites)
  - [1. Quick Start (Runs Without the Full Dataset)](#1-quick-start-runs-without-the-full-dataset)
  - [2. Using the Full Dataset (Evaluation, Training & Rebuilding Index/Thumbnails)](#2-using-the-full-dataset-evaluation-training--rebuilding-indexthumbnails)
  - [3. Use the Python Inference & Retrieval API](#3-use-the-python-inference--retrieval-api)
  - [4. Running Optional Dataset Utilities](#4-running-optional-dataset-utilities)
- [Telemetry Panel Reference](#telemetry-panel-reference)
- [Troubleshooting](#troubleshooting)
- [Limitations & Future Work](#limitations--future-work)

---

## Key Features

- **100% From-Scratch Deep Learning (Zero External Weights):** Custom PyTorch `ResNet18` initialized with Kaiming Normal initialization and trained end-to-end on the 24-class balanced dataset, achieving **92.71% test accuracy** (`890 / 960`) and **0.9271 Macro-F1** across 40 unseen test images per class.
- **Siamese Visual Similarity Search (Unseen-Test Safe):** Metric-learning `SiameseNetwork` trained with `ContrastiveLoss` (`margin = 1.2`) producing L2-normalized **128-D embeddings**. The retrieval index builds exclusively on `train` + `validation` splits and filters out `test/` paths so held-out test/demo specimens never match themselves.
- **Zero-Dataset Cloud & Local Execution:** Pre-trained checkpoints (`models/best_model.pth`, `models/siamese_best.pth`), search index files, **6,597 archive thumbnails** (`assets/gallery/train` + `val`), and **72 unseen demo samples** (`assets/gallery/test`, 3 per class) are bundled directly in the repository — so `streamlit run app.py` works out of the box without downloading the full dataset.
- **Damaged / Partial Fragment Simulator:** Built-in sherd simulation toggle in the UI that crops and masks input specimens to test robustness on broken or incomplete artifacts.
- **Low-Confidence Guard & Ground-Truth Verification:** Automatically flags predictions below **50% confidence** (warning when an uploaded photo may lie outside the 24 known classes) and displays normalized ground-truth match banners when testing random demo artifacts.
- **Interactive Archaeological Studio:** Dark obsidian-bronze and gold Egyptian-themed Streamlit UI featuring a 3D animated Tomb Gate landing screen, full artifact dossiers, Top-3 probability bars, Top-K visual archive cards, JSON report export, Graphviz similarity graphs, era-filterable heritage catalog, and interactive 24×24 confusion matrix analytics.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Artifact Image\n(User Upload / 72 Demo Samples / Sherd Sim)"] --> B["Preprocessing\nPadToSquare → 224×224 → Normalize"]
    B --> C["ResNet18 Classifier\n(From Scratch, 24 Classes)"]
    B --> D["Siamese Network\n(ResNet18 Backbone + 128-D L2 Head)"]
    C --> E["Top-3 Predictions, Low-Confidence Guard\n& Artifact Dossier (artifact_info.py)"]
    D --> F["Cosine / Euclidean Retrieval\n(Train+Val Archive, Test Excluded)"]
    F --> G["Thumbnail Resolver\nLocal IMAGES_ROOT → assets/gallery/"]
    E --> H["ARCHA Streamlit Studio (app.py)\nCards • Graphviz Map • JSON Export • 24×24 Analytics"]
    G --> H
```

---

## Supported 24 Artifact Classes

ARCHA classifies **21 Ancient Egyptian monuments, statues, temples, and pyramids** alongside **3 Roman Terra Sigillata pottery forms**:

| # | Class Name | Category | Historical Era |
|---|---|---|---|
| 1 | `Abu Simbel Temple` | Temple | New Kingdom — 19th Dynasty (c. 1264 BCE) |
| 2 | `Akhenaten` | Royal Statue | New Kingdom — 18th Dynasty, Amarna Period |
| 3 | `Amenhotep III` | Royal Statue | New Kingdom — 18th Dynasty (c. 1390–1352 BCE) |
| 4 | `Bent Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2600 BCE) |
| 5 | `Colossi of Memnon` | Monumental Statues | New Kingdom — 18th Dynasty (c. 1350 BCE) |
| 6 | `Goddess Isis` | Cult Sculpture | New Kingdom to Ptolemaic Period |
| 7 | `Great Sphinx` | Monumental Statue | Old Kingdom — 4th Dynasty (c. 2558–2532 BCE) |
| 8 | `Hatshepsut` | Royal Portrait | New Kingdom — 18th Dynasty (c. 1479–1458 BCE) |
| 9 | `Khafre Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2570 BCE) |
| 10 | `King Djoser Statue` | Seated Statue | Old Kingdom — 3rd Dynasty (c. 2650 BCE) |
| 11 | `Kom Ombo Temple` | Temple | Ptolemaic & Roman Periods (180 BCE – 217 CE) |
| 12 | `Mask of Tutankhamun` | Funerary Mask | New Kingdom — 18th Dynasty (c. 1323 BCE) |
| 13 | `Menkaure Pyramid` | Pyramid | Old Kingdom — 4th Dynasty (c. 2510 BCE) |
| 14 | `Nefertiti` | Painted Bust | New Kingdom — 18th Dynasty, Amarna Period |
| 15 | `Philae Temple` | Temple Complex | Late Period to Greco-Roman Era |
| 16 | `Pottery Dr18` | Roman Pottery (Dish) | Early to Mid Roman Imperial (c. 40–100 CE) |
| 17 | `Pottery Dr27` | Roman Pottery (Cup) | Early to Mid Roman Imperial (c. 15–160 CE) |
| 18 | `Pottery Dr29` | Roman Pottery (Bowl) | Early Roman Imperial (c. 15–85 CE) |
| 19 | `Pyramid of Djoser` | Step Pyramid | Old Kingdom — 3rd Dynasty (c. 2670 BCE) |
| 20 | `Ramesses II` | Colossal Statue | New Kingdom — 19th Dynasty (c. 1279–1213 BCE) |
| 21 | `Ramesseum` | Mortuary Temple | New Kingdom — 19th Dynasty (c. 1258 BCE) |
| 22 | `Temple of Hatshepsut` | Mortuary Temple | New Kingdom — 18th Dynasty (c. 1470 BCE) |
| 23 | `Thutmose III` | Royal Statue | New Kingdom — 18th Dynasty (c. 1479–1425 BCE) |
| 24 | `Tutankhamun & Ankhesenamun` | Royal Dyad / Relief | New Kingdom — Late 18th Dynasty |

---

## Repository Structure

```text
ARCHA-Artifact-AI/
├── app.py                                # Main Streamlit web application (Tomb Gate + 3-tab AI Studio)
├── artifact_info.py                      # Historical metadata & diagnostic visual cues for all 24 classes
├── hero_mask.png                         # Tutankhamun golden mask asset rendered on the Tomb Gate screen
├── confusion_matrix_plot.png             # Pre-rendered 24-class confusion matrix heatmap image
├── requirements.txt                      # CPU-only PyTorch, Streamlit, OpenCV-headless & ML dependencies
├── .streamlit/
│   └── config.toml                       # Dark gold/obsidian Streamlit UI theme configuration
│
├── assets/
│   └── gallery/                          # 6,669 committed JPEG thumbnails (~52.9 MB) for zero-dataset runs
│       ├── train/                        # 5,322 archive thumbnails across all 24 classes
│       ├── val/                          # 1,275 archive thumbnails across all 24 classes
│       └── test/                         # 72 unseen demo samples (3 per class) for 'Try a Random Artifact'
│
├── preprocessing/
│   └── preprocessing.py                  # PadToSquare, train/eval transforms, OpenCV loader, denormalize
│
├── classification/
│   ├── __init__.py
│   ├── config.py                         # Hyperparameters & path fallback (local_config -> env vars -> data/)
│   ├── local_config.example.py           # Template for machine-specific CSV_DIR and IMAGES_ROOT paths
│   ├── dataset.py                        # Label cleaning, CSV split loading, and fault-tolerant SherdDataset
│   ├── model.py                          # Active scratch-built ResNet18 (Kaiming init + Dropout 0.3)
│   ├── resnet.py                         # Minimal/legacy standalone ResNet18 reference implementation
│   ├── train.py                          # From-scratch classifier training loop (AMP, AdamW, Cosine LR)
│   ├── evaluate.py                       # Held-out test evaluation & confusion_matrix.csv generator
│   └── predict.py                        # Inference API: predict(), predict_topk(), get_embedding()
│
├── siamese_network/
│   ├── __init__.py
│   ├── siamese_network.py                # SiameseNetwork (ResNet18 backbone + 128-D L2 embedding head)
│   ├── train_siamese.py                  # Pair dataset, ContrastiveLoss(margin=1.2), and training pipeline
│   └── retrieval.py                      # Train+val gallery builder & test-excluding cosine similarity search
│
├── models/                               # Bundled pre-trained weights, search index, and evaluation results
│   ├── best_model.pth                    # Trained 24-class ResNet18 classifier weights (~44.8 MB)
│   ├── siamese_best.pth                  # Trained Siamese network checkpoint (~45.4 MB)
│   ├── classes.json                      # Ordered list of the 24 class labels
│   ├── gallery_embeddings.npz            # Compressed float32 L2-normalized gallery embeddings (~2.5 MB)
│   ├── gallery_meta.json                 # Archive metadata entries (label, pot_id, image_path, num_views)
│   └── confusion_matrix.csv              # 24×24 held-out test confusion matrix (960 unseen images)
│
├── dataset_management/
│   └── dataset_manager.py                # Excel-to-image audit & GroupShuffleSplit pipeline (Daxinzhuang-18K)
│
├── make_gallery_thumbs.py                # Builds 256px JPEG thumbnails under assets/gallery/ from gallery_meta.json
├── make_demo_samples.py                  # Selects N evenly spaced test samples/class into assets/gallery/test/
├── make_csv.py                           # Generates vessel-grouped train/val/test CSVs for Roman pottery
├── build_combined_dataset.py             # Merges 21 Egyptian classes + top 3 pottery classes into balanced splits
├── make_lite_zip.py                      # Resizes (≤384px) & compresses dataset into combined_dataset_lite.zip
├── show_confusion_matrix.py              # Colab/Jupyter helper to style and export the confusion matrix heatmap
├── .gitattributes                        # LF text normalization rules
└── .gitignore                            # Git ignore rules (excludes local_config.py, processed outputs, caches)
```

---

## Detailed Breakdown of Every Component

### 1. Preprocessing Pipeline (`preprocessing/`)

- **`preprocessing/preprocessing.py`**
  - Defines standard constants: `IMG_SIZE = 224`, channel `MEAN = [0.485, 0.456, 0.406]`, `STD = [0.229, 0.224, 0.225]`, and `cv2.setNumThreads(0)` to prevent OpenCV thread contention inside PyTorch `DataLoader` workers.
  - **`PadToSquare`:** Pads non-square photos onto a white `(255, 255, 255)` square canvas so resizing never stretches vessel or statue proportions.
  - **`train_transform`:** Applies `PadToSquare` → `Resize(224×224)` → `RandomHorizontalFlip(p=0.5)` → `RandomRotation(25°, fill=255)` → `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)` → `RandomResizedCrop(224, scale=(0.6, 1.0))` → `ToTensor` → `Normalize` → `RandomErasing(p=0.3, scale=(0.02, 0.2), value="random")` (random cropping and erasing simulate partial or damaged archaeological fragments).
  - **`eval_transform`:** Deterministic pipeline (`PadToSquare` → `Resize(224×224)` → `ToTensor` → `Normalize`).
  - **`load_image(path)` & `denormalize(t)`:** Reads images via OpenCV (`BGR → RGB` → `PIL.Image`) and reverses normalization for visual inspection.

---

### 2. Classification Module (`classification/`)

- **`classification/config.py` & `classification/local_config.example.py`**
  - Anchors `BASE_DIR` and `MODELS_DIR = BASE_DIR / "models"` relative to the repo root so the app works regardless of launch working directory.
  - Resolves data paths gracefully in order: `classification/local_config.py` → environment variables (`ARCHA_CSV_DIR`, `ARCHA_IMAGES_ROOT`) → `<repo>/data/...` — allowing the deployed web app to run cleanly **without** requiring `local_config.py` or the raw dataset.
  - Centralizes hyperparameters (`LABEL_COL = "label"`, `PATH_COL = "image_path"`, `BATCH_SIZE = 32`, `SEED = 42`, `LABEL_SMOOTHING = 0.1`, `WEIGHT_DECAY = 5e-4`, `NUM_WORKERS = 0` on Windows / `2` on Linux & macOS).

- **`classification/dataset.py`**
  - **`clean_label(x)`:** Strips whitespace, `?`, and underscores, and excludes ambiguous labels containing `_or_` or `/`.
  - **`load_split(name)`:** Loads `train.csv`, `validation.csv`, or `test.csv`, cleans labels, and joins relative image paths against `IMAGES_ROOT`.
  - **`build_classes(train_df, min_images)`:** Returns sorted class names meeting `MIN_IMAGES = 10`.
  - **`SherdDataset`:** Fault-tolerant PyTorch `Dataset` that skips corrupted/unreadable images by falling back to the next index.

- **`classification/model.py` (Active Model) & `classification/resnet.py` (Legacy Reference)**
  - `classification/model.py` builds **`ResNet18`** completely from scratch:
    - Stem: `7×7 Conv (stride 2) → BatchNorm → ReLU → 3×3 MaxPool (stride 2)`
    - 4 residual stages of 2 `BasicBlock`s each (`64 → 128 → 256 → 512` channels, with `1×1` projection downsampling when stride or channel count changes)
    - Head: `AdaptiveAvgPool2d(1) → Dropout(0.3) → Linear(512, num_classes)`
    - Initialization (`_init_weights`): Kaiming Normal (`fan_out`, ReLU) for convolutions, `1/0` for BatchNorm, and `Normal(0, 0.01)` for linear weights.
  - `classification/resnet.py` retains an earlier minimal `ResNet18` (without dropout or explicit `_init_weights`) for reference; all active training, evaluation, and prediction scripts import `build_model` from `classification/model.py`.

- **`classification/train.py`**
  - Trains `ResNet18` from scratch for up to **45 epochs** (`patience = 9` early stopping monitored on validation **Macro-F1**).
  - Uses inverse-frequency **class-weighted `CrossEntropyLoss`** (`label_smoothing = 0.1`), **`AdamW`** (`lr = 1e-3`, `weight_decay = 1e-4`), **`CosineAnnealingLR`**, and **Automatic Mixed Precision (AMP)** on CUDA.
  - Saves `models/classes.json` and best weights to `models/best_model.pth`.

- **`classification/evaluate.py`**
  - Evaluates `models/best_model.pth` on the held-out `test.csv` split, prints a full `scikit-learn` `classification_report`, and writes the 24×24 matrix to `models/confusion_matrix.csv`.

- **`classification/predict.py`**
  - Lazy-loaded CPU inference API:
    - `predict(image_path)` → `(class_name, confidence)`
    - `predict_topk(image_path, k=3)` → `[(class_name, probability), ...]`
    - `get_embedding(image_path)` → 512-D NumPy feature vector from the pre-`fc` pooling layer.

---

### 3. Siamese Network & Visual Retrieval (`siamese_network/`)

- **`siamese_network/siamese_network.py`**
  - Defines **`SiameseNetwork`**:
    - **Backbone:** Scratch-built `ResNet18` with `fc` replaced by `nn.Identity()`. Optionally warm-starts from ARCHA's *own* scratch-trained `models/best_model.pth` (dropping `fc.*`; still zero external pretrained weights).
    - **Embedding Head:** `Linear(512 → 256) → LayerNorm(256) → ReLU → Dropout(0.2) → Linear(256 → 128)`.
    - **Normalization:** L2-normalizes every 128-D embedding onto the unit hypersphere (`F.normalize(embeddings, p=2, dim=1)`).
    - **Checkpointing:** `save_checkpoint()` and `load_checkpoint()` validate `"ResNet18_Siamese"` architecture metadata and load with `weights_only=True`.

- **`siamese_network/train_siamese.py`**
  - **`ContrastiveLoss(margin=1.2)`:** Pulls positive (same-class) pairs together while pushing negative (different-class) pairs beyond Euclidean margin `1.2`.
  - **`SiamesePairDataset`:** Samples balanced 50% positive / 50% negative pairs dynamically during training and deterministically (`fixed_pairs=True`, `seed=42`) during validation.
  - **Optimization:** Differential learning rates via `AdamW` (`embedding_head`: `1e-3`, `backbone`: `1e-4`, `weight_decay = 5e-4`), `CosineAnnealingLR` over **18 epochs**, CUDA AMP, and early stopping (`patience = 5`) on validation loss. Saves `models/siamese_best.pth`.

- **`siamese_network/retrieval.py`**
  - **`build_gallery()`:** Encodes images from **`train` and `validation` only** (keeping `test` strictly unseen). Groups multi-view Roman `Pottery*` classes by `pot_id`, while grouping all other Egyptian artifact classes by unique `image_path` so distinct images sharing a sequential filename number across splits are never averaged together. Saves `models/gallery_embeddings.npz` and `models/gallery_meta.json`.
  - **`find_similar(image_path, top_k=5, filter_label=None)`:** Computes L2-normalized dot-product cosine similarity (`gallery_embs @ query_emb`), explicitly excludes any `test/` entries so demo samples never self-match, supports optional predicted-class filtering, and returns ranked matches with `cosine_similarity` and `similarity_pct`.

---

### 4. Interactive Web Studio (`app.py` & `.streamlit/`)

- **`.streamlit/config.toml`:** Configures the dark gold/obsidian theme (`primaryColor = "#D4AF37"`, `backgroundColor = "#0B0A09"`, `secondaryBackgroundColor = "#161412"`, `textColor = "#F3ECE1"`).
- **`app.py`:** Full interactive Streamlit studio styled with custom obsidian-bronze & gold CSS (`Cinzel`, `Plus Jakarta Sans`, `JetBrains Mono`):
  1. **Secret Tomb Stone Gate:** 3D rotating golden mask (`hero_mask.png`) inside a carved tomb niche; clicking opens the studio via `?enter=1`.
  2. **Sidebar Controls & Cloud-Ready Demo Samples:**
     - Upload any artifact photo (`png`, `jpg`, `jpeg`, `webp`, `bmp`).
     - Click **🎲 Try a Random Artifact** to sample from the **72 committed unseen test thumbnails** under `assets/gallery/test/` (works seamlessly both locally and on Streamlit Cloud!).
     - Toggle **Test as Damaged / Partial Piece** (`_simulate_broken_sherd()` crops to 66% and masks a corner polygon).
     - Toggle **Show Only Same Artifact Type** (`filter_by_pred`), adjust **Minimum Visual Match (%)** (`30%–95%`), select **Top Matching Artifacts** (`1–5`), and trigger manual refresh (`st.toast("Analysis refreshed ✓")`).
     - Automatic image fallback via `_resolve_gallery_image()` (full local dataset if present, else `assets/gallery/` thumbnails) + live **Engine Telemetry** panel.
  3. **Smart Verification & Safety Notices:**
     - **Normalized Ground-Truth Banner** (`_norm_label()` / `_pretty_label()`) when testing demo samples so folder slugs (`Pottery_Dr18`, `Tutankhamun_Ankhesenamun`) match display labels cleanly.
     - **Low-Confidence Warning:** Alerts users whenever classifier confidence is `< 50%` that the uploaded image may not belong to the 24 known artifact classes.
  4. **Three Studio Tabs:**
     - **Tab 1 — Classification & Similar Matches:** Query preview, full **Artifact Dossier**, Top-3 probability bars, Top-K visually similar archive cards (displaying Euclidean-distance similarity calibrated to the `1.2` contrastive margin: `max(0, 1 - d / 1.2) * 100`, labeled `Very High Similarity`, `High Similarity`, `Good Match`, or `Possible Match`), and one-click **Export JSON** report download.
     - **Tab 2 — Visual Similarity Map:** Interactive Graphviz directed graph (`st.graphviz_chart`) connecting the query specimen to its closest archive references with weighted similarity edges.
     - **Tab 3 — Heritage Archive & Analytics:** Era-filterable 24-artifact reference catalog, overall accuracy/F1 KPIs, per-class accuracy cards (40 unseen test images each), Top-6 most common AI mix-ups, and an expandable sticky-header **24×24 Confusion Matrix**.

---

### 5. Archaeological Knowledge Base (`artifact_info.py`)

- Provides `ARTIFACT_DB`, a curated structured catalog for all 24 classes containing `code`, `name_en`, `era`, `origin`, `material`, `usage`, `description`, and diagnostic `features`, plus `get_artifact_info(code)` with a safe fallback for unrecognized labels.

---

### 6. Pre-Trained Models & Gallery Index (`models/`)

All inference weights and metadata are already included in the repository:

| File | Size | Description |
|---|---|---|
| `models/best_model.pth` | ~44.8 MB | Trained 24-class from-scratch `ResNet18` classifier weights |
| `models/siamese_best.pth` | ~45.4 MB | Trained `ResNet18_Siamese` checkpoint (`embedding_dim = 128`) |
| `models/classes.json` | 508 B | Alphabetical list of the 24 class names |
| `models/gallery_embeddings.npz` | ~2.5 MB | Compressed `float32` L2-normalized gallery vectors (128-D) |
| `models/gallery_meta.json` | ~1.1 MB | Archive metadata entries (`train` + `val`: 6,597 records) |
| `models/confusion_matrix.csv` | 1.2 KB | 24×24 held-out test confusion matrix (960 unseen images) |

---

### 7. Built-In Gallery Thumbnails & Cloud Demo Assets (`assets/gallery/`)

To let the deployed Streamlit Cloud app display reference thumbnails and random demo artifacts without requiring a local dataset drive, this repository bundles **6,669 lightweight 256px JPEG thumbnails (~52.9 MB)** generated by two dedicated CLI tools:

- **`assets/gallery/train/` (`5,322` JPEGs)** & **`assets/gallery/val/` (`1,275` JPEGs):** Reference thumbnails matching the archive index across all 24 classes.
- **`assets/gallery/test/` (`72` JPEGs):** 3 evenly spaced unseen test thumbnails per class across all 24 classes powering the **🎲 Try a Random Artifact** button.
- **`make_gallery_thumbs.py`:** Reads `models/gallery_meta.json`, resizes each referenced source image to max side `256px` (`LANCZOS`, JPEG `quality = 75`), and saves it under `assets/gallery/`.
- **`make_demo_samples.py`:** Spreads picks evenly across every class folder in `<root>/test/` (`--per-class 3`, `--size 256`, `--quality 75`) and saves them under `assets/gallery/test/<ClassName>/`.

---

### 8. Dataset Preparation & Management Scripts

- **`make_csv.py`:** Scans a folder-structured Roman pottery dataset (`Images/<class>/<pot_id>/*.jpg`) and builds vessel-grouped splits (`~70% train / 15% val / 15% test` by `pot_id`) to prevent vessel leakage across splits.
- **`build_combined_dataset.py`:** Merges 21 Egyptian artifact folders (normalizing folder names via `CLASS_RENAME_MAP`) with the top 3 largest Roman pottery classes (`Dr18`, `Dr27`, `Dr29`), balances every class to **250 train / 60 val / 40 test**, writes shuffled CSVs, and packs `combined_dataset.zip`.
- **`make_lite_zip.py`:** Resizes `combined_dataset` images to max side `384px` (`LANCZOS`), re-encodes as optimized JPEG (`quality = 85`), updates CSV paths to `.jpg`, and creates `combined_dataset_lite.zip` (~152.6 MB).
- **`dataset_management/dataset_manager.py`:** Standalone data-engineering and quality-audit pipeline for the **Daxinzhuang-18K Archaeological Sherd Dataset** (Excel sheets `"Shandong"` and `"Specimens"`): recursively indexes images, parses multi-view Exterior/Interior references, flags missing/ambiguous/unreadable photos, performs `GroupShuffleSplit` (70/15/15) by `Sherd_ID`, verifies zero leakage (`check_data_leakage`), and exports clean CSV splits and audit reports under `dataset_management/processed/<sheet_name>/`.

---

### 9. Evaluation Visualization (`show_confusion_matrix.py`)

- A Google Colab / Jupyter helper script that loads `models/confusion_matrix.csv` and `models/classes.json` (locally or from Google Drive), displays a color-styled Pandas table (green diagonal, red errors), and exports the high-DPI (`220 DPI`) heatmap saved as `confusion_matrix_plot.png`.

---

## Dataset Overview

Because of GitHub's 100 MB per-file limit, the full balanced preprocessed dataset (`combined_dataset_lite.zip`, ~152.6 MB) is hosted on Google Drive:

- **Download Link:** [combined_dataset_lite.zip (Google Drive)](https://drive.google.com/file/d/1SLP2ZSJldyFYKX7aLcEDXoWCsTr4fYP9/view?usp=drivesdk)
- **Classes:** 24 balanced classes (21 Egyptian artifacts + 3 Roman Terra Sigillata pottery forms: `Pottery Dr18`, `Pottery Dr27`, `Pottery Dr29`)
- **Total Images:** **8,400** (`384×384` max side, JPEG quality 85)
- **Balanced Splits:**
  - **Train:** `6,000` images (`250` per class)
  - **Validation:** `1,440` images (`60` per class)
  - **Test:** `960` images (`40` per class)
- **Archive Layout:**
  ```text
  combined_dataset_lite/
  ├── csv/
  │   ├── train.csv
  │   ├── validation.csv
  │   └── test.csv
  └── images/
      ├── train/<Class_Slug>/*.jpg
      ├── val/<Class_Slug>/*.jpg
      └── test/<Class_Slug>/*.jpg
  ```

---

## Evaluation Results & Confusion Matrix

Evaluated on the held-out **960-image test split** (`40` unseen photos per class across all 24 classes, computed from `models/confusion_matrix.csv`):

| Metric | Score |
|---|---|
| **Overall Test Accuracy** | **92.71%** (`890 / 960` correct) |
| **Macro-Averaged F1-Score** | **92.71%** (`0.9271`) |
| **Test Split Size** | **960** images (`40` per class) |
| **Training Regime** | **100% From Scratch** (Kaiming Init, zero external weights) |

### Confusion Matrix Heatmap

![ARCHA 24-Class Confusion Matrix](confusion_matrix_plot.png)

### Most Common Mix-Ups

| Actual Artifact | Predicted As | Count (out of 40) | Likely Visual Reason |
|---|---|---:|---|
| `Colossi of Memnon` | `Amenhotep III` | 8 | Both depict Pharaoh Amenhotep III |
| `Amenhotep III` | `Colossi of Memnon` | 5 | Shared royal iconography & stone texture |
| `Akhenaten` | `Thutmose III` | 5 | 18th Dynasty carved royal statuary |
| `Nefertiti` | `Akhenaten` | 4 | Shared Amarna Period facial stylization |
| `Pottery Dr29` | `Pottery Dr27` / `Dr18` | 2 / 2 | Shared Roman Terra Sigillata red-slip ceramic finish |
| `Philae Temple` / `Kom Ombo Temple` | `Temple of Hatshepsut` | 2 / 2 | Sandstone temple colonnades & facades |

<details>
<summary><strong>Click to expand per-class test performance (all 24 classes)</strong></summary>

| Artifact Class | Correct / 40 | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Mask of Tutankhamun | 40 / 40 | 100.0% | 100.0% | **100.0%** |
| Ramesseum | 40 / 40 | 97.6% | 100.0% | **98.8%** |
| Abu Simbel Temple | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| King Djoser Statue | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| Tutankhamun & Ankhesenamun | 39 / 40 | 97.5% | 97.5% | **97.5%** |
| Menkaure Pyramid | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Pyramid of Djoser | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Ramesses II | 39 / 40 | 95.1% | 97.5% | **96.3%** |
| Kom Ombo Temple | 37 / 40 | 100.0% | 92.5% | **96.1%** |
| Pottery Dr27 | 39 / 40 | 92.9% | 97.5% | **95.1%** |
| Hatshepsut | 38 / 40 | 95.0% | 95.0% | **95.0%** |
| Temple of Hatshepsut | 39 / 40 | 90.7% | 97.5% | **94.0%** |
| Pottery Dr18 | 38 / 40 | 92.7% | 95.0% | **93.8%** |
| Philae Temple | 37 / 40 | 94.9% | 92.5% | **93.7%** |
| Bent Pyramid | 36 / 40 | 97.3% | 90.0% | **93.5%** |
| Great Sphinx | 36 / 40 | 94.7% | 90.0% | **92.3%** |
| Pottery Dr29 | 36 / 40 | 94.7% | 90.0% | **92.3%** |
| Goddess Isis | 38 / 40 | 88.4% | 95.0% | **91.6%** |
| Nefertiti | 35 / 40 | 94.6% | 87.5% | **90.9%** |
| Khafre Pyramid | 35 / 40 | 92.1% | 87.5% | **89.7%** |
| Thutmose III | 35 / 40 | 77.8% | 87.5% | **82.4%** |
| Colossi of Memnon | 32 / 40 | 84.2% | 80.0% | **82.1%** |
| Amenhotep III | 34 / 40 | 79.1% | 85.0% | **81.9%** |
| Akhenaten | 31 / 40 | 83.8% | 77.5% | **80.5%** |

</details>

---

## How to Run

### Prerequisites

- **Python 3.10+**
- **Git**
- *(Optional)* NVIDIA GPU with CUDA-enabled PyTorch if re-training models from scratch (`requirements.txt` installs lightweight CPU-only PyTorch wheels by default, which is all you need to run the Streamlit studio and inference).

---

### 1. Quick Start (Runs Without the Full Dataset)

Because the trained model weights (`models/`), archive thumbnails (`assets/gallery/train`, `val`), and 72 demo samples (`assets/gallery/test`) are already committed in the repository, **you can launch the full web app immediately without downloading the dataset**:

```bash
# 1. Clone the repository
git clone https://github.com/helzahar0/ARCHA-Artifact-AI.git
cd ARCHA-Artifact-AI

# 2. Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (CMD):
# .venv\Scripts\activate.bat
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies (includes Streamlit & CPU-only PyTorch)
pip install -r requirements.txt

# 4. Launch ARCHA Studio
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser:
1. Click the rotating **Pharaonic Golden Mask** on the Tomb Gate to enter ARCHA Studio.
2. Open the **left sidebar** to upload any artifact image or press **🎲 Try a Random Artifact** to test one of the 72 built-in unseen samples.
3. Explore **Test as Damaged / Partial Piece**, similarity threshold sliders, the **Visual Similarity Map**, and **Heritage Archive & Analytics**.

---

### 2. Using the Full Dataset (Evaluation, Training & Rebuilding Index/Thumbnails)

Only needed if you want to evaluate on `test.csv`, re-train the models from scratch, or rebuild the search index and thumbnails:

1. Download [combined_dataset_lite.zip](https://drive.google.com/file/d/1SLP2ZSJldyFYKX7aLcEDXoWCsTr4fYP9/view?usp=drivesdk) (~152.6 MB) and extract it (e.g., to `F:\combined_dataset_lite`).
2. Copy `classification/local_config.example.py` to `classification/local_config.py` and configure your extracted paths (or set `ARCHA_CSV_DIR` and `ARCHA_IMAGES_ROOT` environment variables):

   ```python
   from pathlib import Path

   CSV_DIR = Path(r"F:\combined_dataset_lite\csv")
   IMAGES_ROOT = Path(r"F:\combined_dataset_lite\images")
   ```

3. Run the desired pipeline step(s) from the repository root:

| Task | Command | Output |
|---|---|---|
| Train 24-class ResNet18 from scratch (up to 45 epochs) | `python -m classification.train` | `models/best_model.pth`, `models/classes.json` |
| Evaluate on held-out test split (960 images) | `python -m classification.evaluate` | Classification report + `models/confusion_matrix.csv` |
| Train Siamese Network (up to 18 epochs) | `python -m siamese_network.train_siamese` | `models/siamese_best.pth` |
| Rebuild Siamese search index (`train` + `val` only) | `python -m siamese_network.retrieval` | `models/gallery_embeddings.npz`, `models/gallery_meta.json` |
| Rebuild archive thumbnails (run after rebuilding index) | `python make_gallery_thumbs.py --root F:\combined_dataset_lite\images` | `assets/gallery/{train,val}/` |
| Rebuild 72 unseen cloud demo samples (3 per class) | `python make_demo_samples.py --root F:\combined_dataset_lite\images --per-class 3` | `assets/gallery/test/` |

*(Note: For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).)*

---

### 3. Use the Python Inference & Retrieval API

Call the trained classifier and Siamese retrieval engine directly from Python (run from the repository root):

```python
from classification.predict import predict, predict_topk, get_embedding
from siamese_network.retrieval import find_similar

image_path = "hero_mask.png"

# 1. Single top prediction -> (class_name, confidence)
label, confidence = predict(image_path)
print(f"Predicted: {label} ({confidence * 100:.1f}%)")

# 2. Top-3 predictions -> [(class_name, probability), ...]
for cls_name, prob in predict_topk(image_path, k=3):
    print(f"  {cls_name}: {prob * 100:.1f}%")

# 3. Extract 512-D classifier embedding
embedding_512 = get_embedding(image_path)

# 4. Find Top-5 visually similar archive pieces (Siamese 128-D cosine search)
matches = find_similar(image_path, top_k=5, filter_label=None)
for m in matches:
    print(m["label"], m["pot_id"], f"{m['similarity_pct']:.1f}%")
```

---

### 4. Running Optional Dataset Utilities

Update the source/output paths at the top of each script before running:

```bash
# Build vessel-grouped train/validation/test CSVs from raw Roman pottery folders
python make_csv.py

# Merge 21 Egyptian classes + top 3 Roman pottery classes into balanced splits
python build_combined_dataset.py

# Resize (<=384px) & JPEG-compress dataset into combined_dataset_lite.zip
python make_lite_zip.py

# Audit and split Daxinzhuang-18K Excel metadata + sherd photos (requires: pip install openpyxl)
python dataset_management/dataset_manager.py

# Style and render confusion matrix plot in Colab/Jupyter (requires: pip install matplotlib)
python show_confusion_matrix.py
```

---

## Telemetry Panel Reference

The sidebar **Engine Telemetry** widget reports runtime status at a glance:

| Field | Meaning |
|---|---|
| **Status** | `Full dataset images found` when local `IMAGES_ROOT` exists; `Using built-in thumbnails` on cloud or without the full dataset |
| **Classes** | Number of recognized classes loaded from `models/classes.json` (`24`) |
| **Test Accuracy** | Overall accuracy computed dynamically from `models/confusion_matrix.csv` (`92.7%`) |
| **Gallery Archive** | Total reference items indexed in `models/gallery_meta.json` |

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| `IndexError` during visual similarity search | `models/gallery_embeddings.npz` and `models/gallery_meta.json` are out of sync (different entry counts) | Re-run `python -m siamese_network.retrieval` and commit/upload **both** `gallery_embeddings.npz` and `gallery_meta.json` together, then run `make_gallery_thumbs.py`. |
| `"No demo images found"` under Random Artifact | `assets/gallery/test/` is missing or not cloned | Ensure `assets/gallery/test/` exists, or regenerate it via `python make_demo_samples.py --root <IMAGES_ROOT> --per-class 3`. |
| Match cards show `"Preview not available"` | Neither local `IMAGES_ROOT` nor matching thumbnail in `assets/gallery/` was found | Run `python make_gallery_thumbs.py --root <IMAGES_ROOT>` or configure `IMAGES_ROOT` in `classification/local_config.py`. |
| Slow training on CPU | `requirements.txt` installs CPU-only PyTorch for fast lightweight deployment | Install CUDA-enabled PyTorch for local GPU training or run training in Google Colab with GPU runtime. |

---

## Limitations & Future Work

- **Similarity Is Not Identity:** High visual similarity percentages indicate embedding proximity in the Siamese space, not proof that two photos or fragments originate from the exact same physical object.
- **Closed-Set 24 Classes (No "Unknown" Class):** The softmax classifier always assigns an input image to one of the 24 known classes. The UI displays a low-confidence warning below **50%** to help flag out-of-distribution images.
- **Fragment Domain Gap:** Most training images depict intact monuments, statues, or whole vessels. Severely eroded or very small archaeological sherds remain harder to classify reliably.
- **Possible Near-Duplicates:** Some train/validation thumbnails are visually near-identical; strict perceptual deduplication across splits would provide an even more conservative real-world benchmark.
- **Index Synchronization & Scaling:** Always keep `models/gallery_embeddings.npz`, `models/gallery_meta.json`, and `assets/gallery/` generated from the same `python -m siamese_network.retrieval` run. For much larger museum archives (100k+ items), NumPy dot-product search can be upgraded to FAISS or HNSW.
