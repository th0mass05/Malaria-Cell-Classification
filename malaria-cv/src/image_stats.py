# Summarise how much the raw cell images vary in size, per class.
# Uses splits.csv rather than globbing DATA_DIR, because the Kaggle download
# contains a nested duplicate cell_images/ folder that would double-count.
# Run: python -m src.image_stats
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import CLASSES, DATA_DIR, IMG_SIZE, RESULTS_DIR
from src.data import load_splits


def collect_sizes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fn, label in tqdm(zip(df["filename"], df["label"]), total=len(df), desc="reading"):
        img = cv2.imread(str(DATA_DIR / fn), cv2.IMREAD_UNCHANGED)
        if img is None:
            print("unreadable:", fn)
            continue
        h, w = img.shape[:2]
        rows.append({"filename": fn, "class": CLASSES[label], "h": h, "w": w})
    out = pd.DataFrame(rows)
    out["aspect"] = out["w"] / out["h"]
    out["area"] = out["h"] * out["w"]
    return out


def summarise(sizes: pd.DataFrame) -> pd.DataFrame:
    def stats(g):
        return pd.Series({
            "n": len(g),
            "h_min": g["h"].min(), "h_max": g["h"].max(),
            "h_mean": g["h"].mean(), "h_std": g["h"].std(), "h_median": g["h"].median(),
            "w_min": g["w"].min(), "w_max": g["w"].max(),
            "w_mean": g["w"].mean(), "w_std": g["w"].std(), "w_median": g["w"].median(),
            "aspect_min": g["aspect"].min(), "aspect_max": g["aspect"].max(),
            "aspect_mean": g["aspect"].mean(),
            f"pct_upscaled_to_{IMG_SIZE}": 100 * (g[["h", "w"]].max(axis=1) < IMG_SIZE).mean(),
        })

    per_class = {c: stats(g) for c, g in sizes.groupby("class")}
    per_class["All"] = stats(sizes)
    return pd.DataFrame(per_class).T.round(2)


def main():
    df = load_splits()
    sizes = collect_sizes(df)
    table = summarise(sizes)

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(table)
    q = sizes[["h", "w"]].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print("\nquantiles (h, w):\n", q)

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "image_size_stats.csv")
    print("\nsaved", RESULTS_DIR / "image_size_stats.csv")


if __name__ == "__main__":
    main()
