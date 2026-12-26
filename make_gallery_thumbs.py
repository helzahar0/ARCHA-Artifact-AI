import argparse
import json
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset folder (IMAGES_ROOT)")
    ap.add_argument("--size", type=int, default=256, help="max side in pixels")
    ap.add_argument("--quality", type=int, default=75, help="JPEG quality")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = BASE / "assets" / "gallery"
    meta = json.loads((BASE / "models" / "gallery_meta.json").read_text(encoding="utf-8"))

    ok, missing, total_bytes = 0, [], 0
    for i, item in enumerate(meta, 1):
        rel = item["image_path"]
        src = root / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
            im.save(dst, format="JPEG", quality=args.quality, optimize=True)
        total_bytes += dst.stat().st_size
        ok += 1
        if i % 500 == 0:
            print(f"{i}/{len(meta)} ...")

    print(f"\nDone: {ok} thumbnails, total {total_bytes / 1e6:.1f} MB")
    if missing:
        print(f"Missing {len(missing)} source images, e.g. {missing[:3]}")
        print("-> check that --root points to the right folder.")


if __name__ == "__main__":
    main()
