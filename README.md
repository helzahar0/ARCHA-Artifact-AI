# 🏺 ARCHA: Archaeological Artifact Recognition and Visual Search

ARCHA classifies a photo into one of 24 classes (Egyptian monuments and statues, plus three Roman Terra Sigillata forms: Dr18, Dr27, Dr29) and shows the most visually similar images in its archive.

**Live demo:** https://archa-artifact-ai.streamlit.app/

## How it works

1. **Preprocessing:** pad to square, resize to 224×224, ImageNet mean/std normalization.
2. **Classification:** a ResNet18 implemented in this repo and trained from scratch (no external weights).
3. **Retrieval:** a Siamese network produces 128-D embeddings; the archive is ranked by cosine similarity.
4. **App:** a Streamlit studio with predictions, similar images, a similarity graph, JSON export and test-set analytics.

## How to run

Requires Python 3.10 or newer. The trained models and thumbnails are in the repo, so **the app runs without the dataset**.

```bash
git clone https://github.com/helzahar0/ARCHA-Artifact-AI.git
cd ARCHA-Artifact-AI
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## Using the full dataset (evaluation and training)

1. Download [combined_dataset_lite.zip](https://drive.google.com/file/d/1SLP2ZSJldyFYKX7aLcEDXoWCsTr4fYP9/view?usp=drivesdk) and extract it, for example to `F:\combined_dataset_lite`.
2. Copy `classification/local_config.example.py` to `classification/local_config.py` and set:

```python
from pathlib import Path

CSV_DIR = Path(r"F:\combined_dataset_lite\csv")
IMAGES_ROOT = Path(r"F:\combined_dataset_lite\images")
```

A deployed (cloud) app cannot read a drive on your computer; it uses the committed thumbnails.

| Task | Command |
|---|---|
| Evaluate on the test split | `python -m classification.evaluate` |
| Train the classifier | `python -m classification.train` |
| Train the Siamese network | `python -m siamese_network.train_siamese` |
| Rebuild the search index | `python -m siamese_network.retrieval` |
| Rebuild thumbnails (after the index) | `python make_gallery_thumbs.py --root F:\combined_dataset_lite\images` |

## Results

| Metric | Value |
|---|---|
| Test accuracy | 92.7% (890 / 960) |
| Macro F1 | 0.927 |
| Test images | 40 per class |

These figures are computed from `models/confusion_matrix.csv`. Run the evaluation command to reproduce them from the model weights.

## Dataset

24 classes. The 21 Egyptian classes are capped at 250 train, 60 validation and 40 test images each.

## Project structure

| Path | Content |
|---|---|
| `app.py` | Streamlit app |
| `artifact_info.py` | Description of each class |
| `preprocessing/` | Image transforms |
| `classification/` | ResNet18, training, evaluation, prediction |
| `siamese_network/` | Siamese training and similarity search |
| `models/` | Weights, class list, confusion matrix, search index |
| `assets/gallery/` | Thumbnails used when the dataset is not available |

## Telemetry panel

| Field | Meaning |
|---|---|
| Status | Whether the full image folder was found, or thumbnails are used |
| Classes | Number of classes in `classes.json` |
| Test Accuracy | Computed from the confusion matrix |
| Gallery Archive | Number of entries in the search index |

## Limitations

- **Similarity is not identity.** The percentage is `(cosine + 1) / 2`, so it looks high even for moderately similar images. It does not prove two pieces belong to the same object.
- **Broken fragments** are harder: most training images show complete objects.
- **Possible near-duplicates:** some train and validation thumbnails look identical. If the test split also has duplicates, real-world accuracy will be lower than reported.
- **Search index:** an index built before the grouping fix averages unrelated images that share a file number (1,260 entries). Rebuild it with the command above.
- **No "unknown" class:** any photo is assigned to one of the 24 classes.
