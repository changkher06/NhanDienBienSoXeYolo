"""Chẩn đoán nhận dạng biển số trên một video thật (chỉ đọc video).

Lấy mẫu N khung cách đều, chạy YOLO với nhiều cấu hình, thống kê số biển, kích thước hộp, độ tin cậy,
thời gian; rồi chạy OCR trên các biển của cấu hình tìm được nhiều nhất và lưu lưới ảnh biển cắt.

    python src/diag_video.py --video D:/.../video1080p.mp4 --frames 40
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_webcam as dw  # noqa: E402
from ocr_common import PROJECT_ROOT, plate_format_ok  # noqa: E402

OUT = PROJECT_ROOT / "results" / "diag"


def sample_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(total * 0.02, total * 0.98, n).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append((int(i), f))
    cap.release()
    return frames


def predict(model, img, imgsz, conf, dev):
    r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False, device=dev)[0]
    if len(r.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


def detect(cfg, model, frame, dev):
    """Trả về hộp ở toạ độ khung GỐC."""
    kind = cfg["kind"]
    if kind == "resize":
        small, s = dw.fit_width(frame, cfg["width"])
        b, c = predict(model, small, cfg["imgsz"], cfg["conf"], dev)
        return b / s, c
    if kind == "full":
        return predict(model, frame, cfg["imgsz"], cfg["conf"], dev)
    # tiles 2x2, chồng lấn
    H, W = frame.shape[:2]
    ov = cfg["overlap"]
    tw, th = int(W / (2 - ov)), int(H / (2 - ov))
    boxes, confs = [], []
    for y0 in (0, H - th):
        for x0 in (0, W - tw):
            b, c = predict(model, frame[y0:y0 + th, x0:x0 + tw], cfg["imgsz"], cfg["conf"], dev)
            if len(b):
                b = b + np.array([x0, y0, x0, y0])
                boxes.append(b)
                confs.append(c)
    if cfg.get("with_full"):
        b, c = predict(model, frame, cfg.get("full_imgsz", 1280), cfg["conf"], dev)
        if len(b):
            boxes.append(b)
            confs.append(c)
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    b = np.concatenate(boxes)
    c = np.concatenate(confs)
    keep = torchvision.ops.nms(torch.tensor(b, dtype=torch.float32), torch.tensor(c, dtype=torch.float32), 0.5).numpy()
    return b[keep], c[keep]


CONFIGS = {
    "a_demo_1280_640": dict(kind="resize", width=1280, imgsz=640, conf=0.15),
    "b_goc_1280": dict(kind="full", imgsz=1280, conf=0.15),
    "c_goc_1920": dict(kind="full", imgsz=1920, conf=0.10),
    "d_tile2x2_960": dict(kind="tile", imgsz=960, conf=0.15, overlap=0.15),
    "e_tile2x2_1280": dict(kind="tile", imgsz=1280, conf=0.15, overlap=0.15),
}


def stats(vals):
    if not len(vals):
        return {}
    v = np.array(vals)
    return {"min": float(v.min()), "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
            "p75": float(np.percentile(v, 75)), "max": float(v.max())}


def draw_boxes(frame, boxes, confs, label):
    img = frame.copy()
    for b, c in zip(boxes, confs):
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{c:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def plate_color(crop):
    """Ước lượng nền biển: 'vang' nếu phần lớn điểm ảnh có màu vàng."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] > 15) & (hsv[..., 0] < 40) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90)).mean()
    return "vang" if yellow > 0.25 else "trang"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--yolo", type=Path, default=PROJECT_ROOT / "results/yolo/full_20261126_152824/train/weights/best.pt")
    ap.add_argument("--ocr-run", type=Path, default=PROJECT_ROOT / "results/ocr/A6_plateformer_60ep")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--tag", default="", help="tiền tố tên file kết quả, để so sánh nhiều mô hình")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.yolo))
    frames = sample_frames(args.video, args.frames)
    print(f"lay {len(frames)} khung")
    show_ids = [0, len(frames) // 3, 2 * len(frames) // 3]

    results, dets_by_cfg = {}, {}
    for name in args.configs.split(","):
        cfg = CONFIGS[name]
        try:
            detect(cfg, model, frames[0][1], dev)  # khởi động
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            all_b, times = [], []
            for k, (i, f) in enumerate(frames):
                t0 = time.perf_counter()
                b, c = detect(cfg, model, f, dev)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                all_b.append((b, c))
                if k in show_ids:
                    cv2.imwrite(str(OUT / f"det_{args.tag}{name}_{k:02d}.jpg"), draw_boxes(f, b, c, f"{name}: {len(b)} bien, khung {i}"))
        except torch.cuda.OutOfMemoryError:
            print(name, "het VRAM")
            torch.cuda.empty_cache()
            continue
        hs = [float(b[3] - b[1]) for bb, _ in all_b for b in bb]
        ws = [float(b[2] - b[0]) for bb, _ in all_b for b in bb]
        cs = [float(x) for _, cc in all_b for x in cc]
        n = sum(len(bb) for bb, _ in all_b)
        results[name] = {"cfg": cfg, "so_bien": n, "trung_binh_moi_khung": n / len(frames),
                         "conf>=0.35": int(sum(x >= 0.35 for x in cs)),
                         "cao_px": stats(hs), "rong_px": stats(ws), "conf": stats(cs),
                         "yolo_ms": 1000 * float(np.mean(times))}
        dets_by_cfg[name] = all_b
        r = results[name]
        print(f"{name:18s} bien={n:4d} ({r['trung_binh_moi_khung']:.1f}/khung) conf>=.35={r['conf>=0.35']:4d} "
              f"cao_median={r['cao_px'].get('median', 0):.0f}px yolo={r['yolo_ms']:.0f}ms")

    best = max(results, key=lambda k: results[k]["so_bien"])
    print("OCR tren cau hinh:", best)
    reader = dw.PlateReader(args.ocr_run, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    tiles, rows = [], []
    for (i, f), (bb, cc) in zip(frames, dets_by_cfg[best]):
        if not len(bb):
            continue
        outs = reader.read(f, [b for b in bb], scale=1.0)
        for b, c, (txt, q) in zip(bb, cc, outs):
            crop = dw.crop_box(f, tuple(float(v) for v in b), dw.BASE_MARGIN)
            crop = np.ascontiguousarray(crop)
            color = plate_color(crop)
            rows.append({"khung": i, "box": [round(float(v)) for v in b], "cao": float(b[3] - b[1]), "det_conf": float(c),
                         "text": txt, "ocr_conf": q, "format_ok": bool(plate_format_ok(txt)), "mau": color})
            t = cv2.resize(crop, (240, max(40, int(240 * crop.shape[0] / max(1, crop.shape[1])))), interpolation=cv2.INTER_CUBIC)
            t = cv2.resize(t, (240, 120)) if t.shape[0] > 120 else cv2.copyMakeBorder(t, 0, 120 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            pad = np.zeros((44, 240, 3), np.uint8)
            cv2.putText(pad, f"{len(rows)-1} {txt}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(pad, f"h{int(b[3]-b[1])} d{c:.2f} o{q:.2f} {color}", (4, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255) if color == "vang" else (200, 200, 200), 1)
            tiles.append(np.vstack([t, pad]))
    per = 30
    for g in range(0, len(tiles), per):
        chunk = tiles[g:g + per]
        while len(chunk) % 6:
            chunk.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(chunk[r:r + 6]) for r in range(0, len(chunk), 6)])
        cv2.imwrite(str(OUT / f"ocr_grid_{args.tag}{g // per:02d}.jpg"), grid)
    json.dump({"video": str(args.video), "yolo": str(args.yolo), "best": best, "configs": results, "ocr": rows},
              open(OUT / f"diag{('_' + args.tag.rstrip('_')) if args.tag else ''}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = sum(r["format_ok"] for r in rows)
    print(f"OCR: {len(rows)} bien, dung dinh dang {ok}; vang {sum(r['mau']=='vang' for r in rows)}")


if __name__ == "__main__":
    main()
