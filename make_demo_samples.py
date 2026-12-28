"""Create demo samples for the 'Try a Random Artifact' button, covering ALL classes.

Run once on the machine that has the dataset:

    python make_demo_samples.py --root "F:\\combined_dataset_lite" --per-class 3

--root is the folder that contains test/<ClassName>/*.jpg (same folder as IMAGES_ROOT).
Thumbnails are written to assets/gallery/test/<ClassName>/ and must be committed.
"""
import argparse
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=75)
    args = ap.parse_args()

    test_dir = Path(args.root) / "test"
    if not test_dir.exists():
        raise SystemExit(f"No 'test' folder inside {args.root}. Check --root.")

    out_root = BASE / "assets" / "gallery" / "test"
    total = 0
    for cls_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        files = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in EXTS)
        if not files:
            continue
        # spread the picks evenly across the class instead of taking the first N
        step = max(1, len(files) // args.per_class)
        picks = files[::step][: args.per_class]
        for f in picks:
            dst = out_root / cls_dir.name / (f.stem + ".jpg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(f) as im:
                im = im.convert("RGB")
                im.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
                im.save(dst, format="JPEG", quality=args.quality, optimize=True)
            total += 1
        print(f"{cls_dir.name}: {len(picks)}")
    print(f"\nDone: {total} demo samples in {out_root}")


if __name__ == "__main__":
    main()
