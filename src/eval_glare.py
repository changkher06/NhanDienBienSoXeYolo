"""So sánh các mô hình OCR khi biển bị loá / cháy sáng.

  python src/eval_glare.py --runs results/ocr/A6_plateformer_60ep results/ocr/A7_glare_ft \
      --video-reads results/ocr_glare/video_reads/A6

1) Tập test gốc thêm loá tổng hợp (cố định seed, mỗi ảnh một kiểu loá; có bản biển vàng + loá).
2) Ảnh cắt thật từ video (do dump_video_reads.py lưu): đọc lại cùng các ảnh đó bằng từng mô hình,
   đếm số lần đọc đúng cho các track đã biết biển thật (--truth "31,40=29E07465;12,41=30G43375").
Kết quả: results/ocr_glare/glare_eval.json
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from eval_ocr import load_run
from ocr_common import OCR_DIR, PROJECT_ROOT, cer
from ocr_dataset import BASE_MARGIN, crop_box, glare, load_split, normalize, prepare_input, to_tensor, to_yellow
from train_ocr import predict_batch

OUT = PROJECT_ROOT / "results" / "ocr_glare"


@torch.no_grad()
def read_all(model, cfg, charset, crops_rgb, device, bs=256):
    texts, confs = [], []
    for i in range(0, len(crops_rgb), bs):
        x = torch.stack([to_tensor(prepare_input(c, cfg["input_mode"], cfg["height"], cfg["width"]))
                         for c in crops_rgb[i:i + bs]])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            t, c, _ = predict_batch(model, cfg["model"], charset, normalize(x.to(device)))
        texts += t; confs += c
    return texts, confs


def test_sets(seed=0):
    df = load_split("test")
    rng = random.Random(seed)
    clean, glared, yel = [], [], []
    for r in df.itertuples():
        img = cv2.cvtColor(cv2.imread(str(OCR_DIR / r.crop_path)), cv2.COLOR_BGR2RGB)
        c = crop_box(img, (r.box_x1, r.box_y1, r.box_x2, r.box_y2), BASE_MARGIN)
        clean.append(c)
        glared.append(glare(c, rng))
        yel.append(glare(to_yellow(c, rng), rng))
    return df, {"sach": clean, "loa": glared, "vang_loa": yel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--video-reads", type=Path, default=OUT / "video_reads" / "A6")
    ap.add_argument("--truth", default="31,40=29E07465;12,41=30G43375")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, sets = test_sets()
    reads = pd.read_csv(args.video_reads / "reads.csv", dtype={"text": str}, keep_default_na=False)
    vcrops = [cv2.cvtColor(cv2.imread(str(args.video_reads / p)), cv2.COLOR_BGR2RGB) for p in reads.crop]
    truth = {}
    for part in args.truth.split(";"):
        ids, plate = part.split("=")
        for t in ids.split(","):
            truth[int(t)] = plate

    report = {}
    for run in args.runs:
        model, cfg, charset = load_run(run, device)
        res = {}
        for name, crops in sets.items():
            pred, _ = read_all(model, cfg, charset, crops, device)
            ok = np.array([p == g for p, g in zip(pred, df.text)])
            two = (df.layout == "two_lines").to_numpy()
            res[f"test_{name}"] = {"acc": float(ok.mean()), "acc_2dong": float(ok[two].mean()),
                                   "cer": cer(pred, df.text.tolist())}
        pred, conf = read_all(model, cfg, charset, vcrops, device)
        r = reads.assign(pred=pred, pconf=conf)
        vid = {}
        for t, plate in truth.items():
            g = r[r.track == t]
            vc = g.pred.value_counts()
            vid[f"track{t}"] = {"that": plate, "n": int(len(g)), "dung": int((g.pred == plate).sum()),
                                "top5": {k: int(v) for k, v in vc.head(5).items()}}
        res["video"] = vid
        report[run.name] = res
        print(run.name, json.dumps(res, ensure_ascii=False, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "glare_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
