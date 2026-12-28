import json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from classification import config as C
from classification.dataset import load_split
from preprocessing.preprocessing import load_image, eval_transform
from siamese_network.siamese_network import load_checkpoint

_siamese_model = None
_gallery_embs = None
_gallery_meta = None


class _SimpleImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return eval_transform(load_image(self.paths[i])), i


def build_gallery(device=None):
    """يبني فهرس Embeddings لمتوسط زوايا كل قطعة كاملة (162 قطعة) لتسريع المطابقة."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(str(C.MODELS_DIR / "siamese_best.pth"), device=device)
    model.eval()

    dfs = [load_split(s) for s in ["train", "validation"]]  # test stays unseen
    full_df = pd.concat(dfs, ignore_index=True)

    ds = _SimpleImageDataset(full_df["path"].tolist())
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=C.NUM_WORKERS)

    all_embs = np.zeros((len(full_df), model.embedding_dim), dtype=np.float32)
    with torch.inference_mode():
        for imgs, idxs in loader:
            embs = model.get_embedding(imgs.to(device)).cpu().numpy()
            all_embs[idxs.numpy()] = embs

    # تجميع حسب (النوع، رقم القطعة) عشان الـ Top-5 يرجعوا 5 قطع مختلفة مش نفس القطعة متكررة
    pot_groups = defaultdict(list)
    for row_idx, row in full_df.iterrows():
        pot_id = str(row["pot_id"]) if "pot_id" in row else str(row_idx)
        # Only pottery has real multi-view pot ids. In the other classes the same
        # file number repeats in every split, so group those by image path.
        key = pot_id if str(row["label"]).startswith("Pottery") else str(row[C.PATH_COL])
        pot_groups[(row["label"], key)].append(row_idx)

    gallery_embs = []
    gallery_meta = []
    for (label, _), indices in sorted(pot_groups.items()):
        first = full_df.iloc[indices[0]]
        pot_id = str(first["pot_id"]) if "pot_id" in first else str(indices[0])
        mean_emb = all_embs[indices].mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm
        # نختار صورة مرجعية ممثلة للقطعة بمسار نسبي يشتغل على Colab و Windows معاً
        rep_row = full_df.iloc[indices[len(indices) // 2]]
        gallery_embs.append(mean_emb)
        gallery_meta.append({
            "label": label,
            "pot_id": pot_id,
            "image_path": rep_row[C.PATH_COL],
            "num_views": len(indices),
        })

    gallery_embs = np.vstack(gallery_embs).astype(np.float32)
    np.savez_compressed(C.MODELS_DIR / "gallery_embeddings.npz", embeddings=gallery_embs)
    (C.MODELS_DIR / "gallery_meta.json").write_text(json.dumps(gallery_meta, indent=2))
    print(f"Gallery built successfully: {len(gallery_meta)} unique vessels saved to {C.MODELS_DIR}")


def _load_retrieval_assets():
    global _siamese_model, _gallery_embs, _gallery_meta
    if _siamese_model is None:
        _siamese_model = load_checkpoint(str(C.MODELS_DIR / "siamese_best.pth"), device="cpu")
        _siamese_model.eval()
        _gallery_embs = np.load(C.MODELS_DIR / "gallery_embeddings.npz")["embeddings"]
        _gallery_meta = json.loads((C.MODELS_DIR / "gallery_meta.json").read_text())
    return _siamese_model, _gallery_embs, _gallery_meta


def find_similar(image_path, top_k=5, filter_label=None):
    """يحسب Cosine Similarity ويرجع أقرب top_k قطع أثرية كاملة مع نسب التشابه."""
    model, gallery_embs, gallery_meta = _load_retrieval_assets()
    tensor = eval_transform(load_image(str(image_path))).unsqueeze(0)
    query_emb = model.get_embedding(tensor).cpu().numpy()[0]  # L2-normalized

    # بما أن الـ Embeddings معمولها L2-Normalization، الضرب النقطي = Cosine Similarity
    sims = gallery_embs @ query_emb

    # Never return test images: the demo samples come from the test split.
    indices = [
        i for i, m in enumerate(gallery_meta)
        if not m["image_path"].startswith("test/")
    ]
    if filter_label is not None:
        filtered = [i for i in indices if gallery_meta[i]["label"] == filter_label]
        if filtered:
            indices = filtered

    ranked = sorted(indices, key=lambda i: float(sims[i]), reverse=True)[:top_k]
    results = []
    for i in ranked:
        item = dict(gallery_meta[i])
        # تحويل Cosine Similarity من [-1, 1] لنسبة مئوية مقروءة [0, 1]
        raw_sim = float(sims[i])
        item["cosine_similarity"] = raw_sim
        item["similarity_pct"] = max(0.0, min(100.0, ((raw_sim + 1.0) / 2.0) * 100.0))
        results.append(item)
    return results


if __name__ == "__main__":
    build_gallery()
