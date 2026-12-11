"""Đánh giá mô hình OCR trên tập test và xuất số liệu cho bảng ablation.

  python src/eval_ocr.py --run results/ocr/A6_plateformer
  python src/eval_ocr.py --run results/ocr/A6_plateformer --yolo models/yolo/<run>/best.pt   (thêm end-to-end)
  python src/eval_ocr.py --summary            (gộp mọi run thành results/ocr/ablation_table.csv)

Báo cáo trên 2 tập: "all" (mọi ảnh test) và "clean" (nhãn khớp luật định dạng biển VN,
đã áp dụng label_corrections.csv nếu có).
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ocr_common import OCR_DIR, PROCESSED, RESULTS_OCR, Charset, cer, expected_calibration_error, risk_coverage
from ocr_dataset import BASE_MARGIN, PlateOCRDataset, collate, crop_box, load_split, normalize, prepare_input, to_tensor
from ocr_models import build_model, count_params
from train_ocr import predict_batch


def load_run(run, device):
    ckpt = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    charset = Charset(cfg["charset"])
    model = build_model(cfg["model"], charset, **cfg.get("model_kw", {})).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()
    return model, cfg, charset


def size_bin(h):
    return "nho_<40px" if h < 40 else ("vua_40-80px" if h < 80 else "lon_>=80px")


def group_metrics(df):
    rows = []
    def add(name, part):
        if len(part):
            rows.append({"group": name, "n": len(part), "acc": part.correct.mean(),
                         "cer": cer(part.pred.tolist(), part.text.tolist())})
    add("tat_ca", df)
    for k, p in df.groupby("layout"): add(f"layout={k}", p)
    for k, p in df.groupby("folder"): add(f"folder={k}", p)
    for k, p in df.groupby("size"): add(f"size={k}", p)
    return rows


@torch.no_grad()
def latency_ms(model, cfg, charset, device, n=None):
    n = n or (200 if device.type == "cuda" else 5)
    x = torch.randn(1, 3, cfg["height"], cfg["width"], device=device)
    amp = device.type == "cuda"
    for _ in range(20 if device.type == "cuda" else 1):
        with torch.autocast(device.type, enabled=amp):
            predict_batch(model, cfg["model"], charset, x)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        with torch.autocast(device.type, enabled=amp):
            predict_batch(model, cfg["model"], charset, x)
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def contact_sheet(df, data_root, path, limit=120):
    """Ảnh lưới các ca dự đoán khác nhãn, để kiểm tra nhãn bằng mắt."""
    tiles = []
    for r in df.head(limit).itertuples():
        img = cv2.imread(str(Path(data_root) / r.crop_path))
        img = cv2.resize(img, (200, int(200 * img.shape[0] / img.shape[1])))
        img = img[:140]
        img = cv2.copyMakeBorder(img, 0, 180 - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, f"#{r.Index} nhan:{r.text}", (2, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1)
        cv2.putText(img, f"du doan:{r.pred}", (2, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 120, 0), 1)
        tiles.append(img)
    if not tiles:
        return
    cols = 6
    while len(tiles) % cols: tiles.append(np.full_like(tiles[0], 255))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.concatenate(rows, 0))


def end_to_end(model, cfg, charset, test_df, yolo_path, device, conf=0.25):
    from ultralytics import YOLO
    det = YOLO(str(yolo_path))
    preds = []
    for r in test_df.itertuples():
        img = cv2.imread(str(PROCESSED / r.yolo_image))
        res = det.predict(img, conf=conf, verbose=False, device=0 if device.type == "cuda" else "cpu")[0]
        if len(res.boxes) == 0:
            preds.append(""); continue
        b = res.boxes[int(res.boxes.conf.argmax())].xyxy[0].tolist()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        crop = crop_box(rgb, b, BASE_MARGIN)
        x = normalize(to_tensor(prepare_input(crop, cfg["input_mode"], cfg["height"], cfg["width"]))[None].to(device))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            t, _, _ = predict_batch(model, cfg["model"], charset, x)
        preds.append(t[0])
    return preds


def summarize(out_root):
    rows = []
    for m in sorted(Path(out_root).glob("*/test_metrics.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        for subset in ("all", "clean"):
            g = {x["group"]: x for x in d[subset]["groups"]}
            rows.append({
                "run": m.parent.name, "subset": subset, "params_M": round(d["params"] / 1e6, 2),
                "acc_1dong": g.get("layout=one_line", {}).get("acc"),
                "acc_2dong": g.get("layout=two_lines", {}).get("acc"),
                "acc_xemay": g.get("folder=two_rows_label_xe_may", {}).get("acc"),
                "acc_nho": g.get("size=nho_<40px", {}).get("acc"),
                "acc_tatca": g["tat_ca"]["acc"], "cer": g["tat_ca"]["cer"],
                "ece": d[subset]["ece"], "acc@cov95": d[subset]["risk_coverage"]["acc@cov95"],
                "e2e_acc": d.get("e2e_acc"), "ms_per_plate": d["latency_ms"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(Path(out_root) / "ablation_table.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--yolo", type=Path)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", type=Path, default=OCR_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.summary:
        return summarize(RESULTS_OCR)

    device = torch.device(args.device)
    model, cfg, charset = load_run(args.run, device)
    df = load_split(args.split, args.data)
    ds = PlateOCRDataset(df, charset, train=False, input_mode=cfg["input_mode"],
                         height=cfg["height"], width=cfg["width"], root=args.data)
    dl = DataLoader(ds, 256, shuffle=False, num_workers=args.workers, collate_fn=collate)
    preds, confs = [], []
    for batch in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            t, c, _ = predict_batch(model, cfg["model"], charset, normalize(batch["image"].to(device)))
        preds += t; confs += c
    df["pred"], df["conf"] = preds, confs
    df["correct"] = df.pred == df.text
    df["size"] = df.box_h.astype(int).map(size_bin)
    df.to_csv(args.run / f"{args.split}_predictions.csv", index=False, encoding="utf-8-sig")

    result = {"params": count_params(model), "latency_ms": latency_ms(model, cfg, charset, device)}
    for name, part in (("all", df), ("clean", df[df.format_ok.astype(str) == "True"])):
        result[name] = {"groups": group_metrics(part),
                        "ece": expected_calibration_error(part.conf, part.correct),
                        "risk_coverage": risk_coverage(part.conf, part.correct)}
    if args.yolo:
        e2e = end_to_end(model, cfg, charset, df, args.yolo, device)
        result["e2e_acc"] = float(np.mean([p == g for p, g in zip(e2e, df.text)]))
    (args.run / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    wrong = df[~df.correct].sort_values("conf", ascending=False)
    wrong.to_csv(args.run / f"{args.split}_disagreements.csv", index=True, encoding="utf-8-sig")
    contact_sheet(wrong[wrong.layout == "two_lines"], args.data, args.run / f"{args.split}_disagreements_2dong.jpg")
    for name in ("all", "clean"):
        g = {x["group"]: x for x in result[name]["groups"]}
        print(f"[{name}] acc {g['tat_ca']['acc']:.4f}  1 dòng {g.get('layout=one_line', {}).get('acc', float('nan')):.4f}  "
              f"2 dòng {g.get('layout=two_lines', {}).get('acc', float('nan')):.4f}  CER {g['tat_ca']['cer']:.4f}  "
              f"ECE {result[name]['ece']:.4f}")
    print(f"{result['latency_ms']:.2f} ms/biển, {result['params'] / 1e6:.2f}M tham số")


if __name__ == "__main__":
    main()
