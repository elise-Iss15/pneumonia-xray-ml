
import argparse
import random
from pathlib import Path

from PIL import Image

CLASSES = ["NORMAL", "PNEUMONIA"]
SUFFIXES = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing train/ val/ test/ each with NORMAL/ PNEUMONIA/")
    ap.add_argument("--dst", default="data")
    ap.add_argument("--fraction", type=float, default=0.2, help="share of each class in each split to keep")
    ap.add_argument("--max-side", type=int, default=256, help="downscale so the longest side is at most this")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    total = 0
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            files = sorted(f for f in (Path(a.src) / split / cls).glob("*") if f.suffix.lower() in SUFFIXES)
            keep = rng.sample(files, max(1, round(len(files) * a.fraction))) if files else []
            out = Path(a.dst) / split / cls
            out.mkdir(parents=True, exist_ok=True)
            for f in keep:
                with Image.open(f) as img:
                    img = img.convert("L")
                    img.thumbnail((a.max_side, a.max_side))
                    img.save(out / f"{f.stem}.jpeg", quality=90)
            total += len(keep)
            print(f"{split:5s} {cls:10s} {len(keep):5d} / {len(files)}")
    print(f"Wrote {total} images to {a.dst}")


if __name__ == "__main__":
    main()
