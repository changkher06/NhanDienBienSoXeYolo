"""Tạo bộ crop OCR chung cho biển 1 dòng và 2 dòng (không tách dòng).

Giữ nguyên split của data/processed (seed 42, chia theo nhóm). Mỗi crop lấy
từ ảnh gốc với biên 15% quanh bbox xyxy để còn chỗ cho jitter khi huấn luyện;
toạ độ bbox bên trong crop được ghi vào CSV. Không sửa dữ liệu gốc.

Chạy:  python src/build_ocr_crops.py
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ocr_common import OCR_DIR, PROCESSED, PROJECT_ROOT, plate_format_ok

MARGIN = 0.15


def crop_one(row, source, output):
    a, b, c, d = (int(row[k]) for k in "abcd")
    with Image.open(source / row["path"]) as im:
        im = im.convert("RGB")
        W, H = im.size
        bw, bh = c - a, d - b
        x1 = max(0, int(np.floor(a - MARGIN * bw)))
        y1 = max(0, int(np.floor(b - MARGIN * bh)))
        x2 = min(W, int(np.ceil(c + MARGIN * bw)))
        y2 = min(H, int(np.ceil(d + MARGIN * bh)))
        crop = im.crop((x1, y1, x2, y2))
        rel = Path(row["split"]) / f"{row['image_id']}.png"
        (output / rel).parent.mkdir(parents=True, exist_ok=True)
        crop.save(output / rel, compress_level=3)
    return {
        "image_id": row["image_id"], "split": row["split"], "crop_path": rel.as_posix(),
        "text": row["normalized_text"], "layout": row["layout"], "folder": row["folder"],
        "box_x1": a - x1, "box_y1": b - y1, "box_x2": c - x1, "box_y2": d - y1,
        "box_w": bw, "box_h": bh, "source_path": row["path"], "yolo_image": row["yolo_image"],
        "src_a": a, "src_b": b, "src_c": c, "src_d": d,
        "format_ok": plate_format_ok(row["normalized_text"]),
        "review_status": row.get("review_status", ""),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED / "crnn" / "manifest.csv")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "raw" / "detection")
    parser.add_argument("--output", type=Path, default=OCR_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="chỉ để chạy thử")
    args = parser.parse_args()

    m = pd.read_csv(args.manifest, keep_default_na=False, dtype=str)
    m = m[(m["status"] == "exported") & (m["crop_path"] != "") & (m["split"].isin(["train", "val", "test"]))]
    if args.limit:
        m = m.groupby("split").head(args.limit)
    print(f"Số mẫu: {len(m)}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = m.to_dict("records")
    with ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(lambda r: crop_one(r, args.source, args.output), rows))
    df = pd.DataFrame(out)
    for split, part in df.groupby("split"):
        part.to_csv(args.output / f"{split}.csv", index=False, encoding="utf-8")
    chars = sorted(set("".join(df[df.split == "train"].text)))
    unseen = sorted(set("".join(df[df.split != "train"].text)) - set(chars))
    (args.output / "charset.json").write_text(json.dumps({"characters": chars}, indent=2), encoding="utf-8")
    summary = {
        "margin": MARGIN, "counts": df.groupby(["split", "layout"]).size().unstack(fill_value=0).to_dict(),
        "charset_size": len(chars), "unseen_eval_chars": unseen,
        "format_ok_rate": df.groupby("split").format_ok.mean().to_dict(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
