"""Huấn luyện OCR biển số: CRNN baseline hoặc PlateFormer-2D.

Ví dụ (các cấu hình trong bảng ablation):
  A0  python src/train_ocr.py --name A0_crnn_split  --model crnn --input-mode split32
  A1  python src/train_ocr.py --name A1_crnn_nosplit --model crnn --input-mode unified
  A2  python src/train_ocr.py --name A2_attn1d      --model plateformer --collapse-height
  A3  python src/train_ocr.py --name A3_nopos2d     --model plateformer --no-pos2d
  A4  python src/train_ocr.py --name A4_64x192      --model plateformer --height 64 --width 192
  A5  python src/train_ocr.py --name A5_nojitter    --model plateformer --no-jitter
  A6  python src/train_ocr.py --name A6_plateformer --model plateformer
Chạy thử nhanh: thêm  --epochs 1 --limit 512
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ocr_common import OCR_DIR, RESULTS_OCR, Charset, cer
from ocr_dataset import PlateOCRDataset, collate, load_split, normalize
from ocr_models import build_model, count_params


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    # Mỗi worker chỉ dùng 1 luồng cho OpenCV/torch: tránh các worker tranh CPU nhau (hay gây chậm trên Windows).
    import cv2
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    s = torch.initial_seed() % 2**32
    random.seed(s + worker_id); np.random.seed((s + worker_id) % 2**32)


def predict_batch(model, kind, charset, images):
    """Trả về list chuỗi dự đoán và độ tự tin cấp biển (min xác suất ký tự)."""
    if kind == "crnn":
        p = model(images).float().softmax(-1)          # B,T,K
        conf, ids = p.max(-1)
        texts, confs = [], []
        for row_ids, row_conf in zip(ids.cpu().tolist(), conf.cpu().tolist()):
            texts.append(charset.decode_ctc(row_ids))
            keep = [c for i, c, prev in zip(row_ids, row_conf, [0] + row_ids[:-1]) if i != 0 and i != prev]
            confs.append(min(keep) if keep else 0.0)
        return texts, confs, None
    tokens, probs, attn = model.greedy(images)
    texts, confs = [], []
    for t, p in zip(tokens.cpu().tolist(), probs.cpu().tolist()):
        texts.append(charset.decode_attn(t))
        n = t.index(2) + 1 if 2 in t else len(t)        # tính cả xác suất EOS
        confs.append(min(p[:n]))
    return texts, confs, attn


def compute_loss(model, kind, batch, device, smoothing):
    x = normalize(batch["image"].to(device, non_blocking=True))
    if kind == "crnn":
        logits = model(x)                                 # B,T,K
        logp = logits.float().log_softmax(-1).transpose(0, 1)
        T = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
        return F.ctc_loss(logp, batch["ctc_target"], T, batch["ctc_len"], blank=0, zero_infinity=True)
    y = batch["attn_target"].to(device, non_blocking=True)
    logits = model(x, y)
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                           ignore_index=0, label_smoothing=smoothing)


@torch.no_grad()
def evaluate(model, kind, charset, loader, device, amp):
    model.eval()
    preds, gts = [], []
    for batch in loader:
        with torch.autocast(device.type, enabled=amp):
            texts, _, _ = predict_batch(model, kind, charset, normalize(batch["image"].to(device)))
        preds += texts; gts += batch["text"]
    acc = float(np.mean([p == g for p, g in zip(preds, gts)]))
    return {"acc": acc, "cer": cer(preds, gts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=["crnn", "plateformer"], default="plateformer")
    ap.add_argument("--input-mode", choices=["unified", "split32"], default="unified")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--no-pos2d", action="store_true")
    ap.add_argument("--collapse-height", action="store_true")
    ap.add_argument("--no-jitter", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=2.0, help="số epoch warmup")
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=min(8, max(2, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--profile", action="store_true",
                    help="chạy 60 bước, in thời gian chờ dữ liệu và thời gian GPU rồi thoát (không train)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--cache", action="store_true", help="nạp crop vào RAM")
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N mẫu mỗi split (chạy thử)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--init", type=Path, default=None,
                    help="fine-tune: nạp trọng số từ checkpoint này (vd. results/ocr/A6_plateformer_60ep/best.pt); "
                         "kiến trúc lấy theo config của checkpoint")
    ap.add_argument("--glare-p", type=float, default=0.0, help="xác suất tăng cường loá/cháy sáng (0 = tắt)")
    ap.add_argument("--occlude-p", type=float, default=0.0, help="xác suất che khuất một phần (vệt bẩn / mép dưới)")
    ap.add_argument("--yellow-p", type=float, default=0.0, help="xác suất đổi biển trắng thành biển vàng (0 = tắt)")
    ap.add_argument("--data", type=Path, default=OCR_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_OCR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.model == "crnn" and args.input_mode == "split32":
        args.height = 32
    init_ckpt = None
    if args.init:
        init_ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        c = init_ckpt["config"]
        for k in ("model", "input_mode", "height", "width", "no_pos2d", "collapse_height"):
            setattr(args, k, c[k])
        print(f"Fine-tune từ {args.init} (epoch {init_ckpt.get('epoch')}, val {init_ckpt.get('val')})")

    set_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)

    charset = Charset.load(args.data / "charset.json")
    train_df, val_df = load_split("train", args.data), load_split("val", args.data)
    if args.limit:
        train_df, val_df = train_df.head(args.limit), val_df.head(max(64, args.limit // 4))
    if args.cache and args.workers > 0:
        # Mỗi worker nhận một bản sao cache (hàng GB RAM, khởi động chậm); cache của hệ điều hành đã đủ nhanh.
        # Chỉ dùng --cache khi --workers 0.
        print("Bỏ qua --cache vì đang dùng nhiều worker (không giúp ích, còn tốn RAM).")
        args.cache = False
    common = dict(charset=charset, input_mode=args.input_mode, height=args.height, width=args.width,
                  root=args.data, cache=args.cache)
    train_ds = PlateOCRDataset(train_df, train=True, jitter=not args.no_jitter,
                               glare_p=args.glare_p, yellow_p=args.yellow_p, occlude_p=args.occlude_p, **common)
    val_ds = PlateOCRDataset(val_df, train=False, **common)
    kw = dict(num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0, worker_init_fn=worker_init)
    if args.workers > 0:
        kw["prefetch_factor"] = 4
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, args.batch * 2, shuffle=False, **kw)

    model_kw = {} if args.model == "crnn" else dict(pos2d=not args.no_pos2d, collapse_height=args.collapse_height)
    model = build_model(args.model, charset, **model_kw)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["model"])
        del init_ckpt
    model = model.to(device).to(memory_format=torch.channels_last)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (KHÔNG có GPU, sẽ rất chậm)"
    print(f"Thiết bị: {gpu_name}, workers {args.workers}, AMP {amp}, batch {args.batch}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    warm = int(args.warmup * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)

    config = vars(args) | {"params": count_params(model), "charset": charset.chars, "model_kw": model_kw,
                           "train_size": len(train_ds), "val_size": len(val_ds)}
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.name}: {config['params'] / 1e6:.2f}M tham số, train {len(train_ds)}, val {len(val_ds)}, thiết bị {device}")

    if args.profile:
        model.train(); it = iter(train_dl); wait = comp = 0.0; counted = 0
        for step in range(60):
            t = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_dl); batch = next(it)
            d = time.perf_counter() - t
            t = time.perf_counter()
            with torch.autocast(device.type, enabled=amp):
                loss = compute_loss(model, args.model, batch, device, args.smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            c = time.perf_counter() - t
            if step >= 10:                      # bỏ 10 bước khởi động
                wait += d; comp += c; counted += 1
        wait, comp = wait / counted, comp / counted
        print(f"Mỗi bước: chờ dữ liệu {wait * 1000:.0f} ms, tính toán GPU {comp * 1000:.0f} ms. "
              f"Ước lượng ~{(wait + comp) * len(train_dl):.0f}s/epoch ({len(train_dl)} bước).")
        print("Kết luận:", "nghẽn ở nạp dữ liệu/CPU (thử tăng --workers)" if wait > 1.5 * comp
              else "nghẽn ở GPU/mô hình (thử giảm --batch hoặc kích thước ảnh)" if comp > 1.5 * wait
              else "dữ liệu và GPU cân bằng")
        return

    log = open(out / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log); writer.writerow(["epoch", "loss", "val_acc", "val_cer", "lr", "seconds"])
    best, bad = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); total, n = torch.zeros((), device=device), 0
        for batch in train_dl:
            with torch.autocast(device.type, enabled=amp):
                loss = compute_loss(model, args.model, batch, device, args.smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.detach().float(); n += 1      # không .item() mỗi bước, GPU khỏi chờ CPU
        total = total.item()
        metrics = evaluate(model, args.model, charset, val_dl, device, amp)
        secs = time.time() - t0
        writer.writerow([epoch, total / max(n, 1), metrics["acc"], metrics["cer"], opt.param_groups[0]["lr"], round(secs, 1)])
        log.flush()
        print(f"epoch {epoch:3d}  loss {total / max(n, 1):.4f}  val_acc {metrics['acc']:.4f}  val_cer {metrics['cer']:.4f}  {secs:.0f}s")
        state = {"model": model.state_dict(), "config": config, "epoch": epoch, "val": metrics}
        torch.save(state, out / "last.pt")
        if metrics["acc"] > best:
            best, bad = metrics["acc"], 0
            torch.save(state, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Dừng sớm: {args.patience} epoch không cải thiện.")
                break
    log.close()
    (out / "best_val.json").write_text(json.dumps({"val_acc": best}, indent=2), encoding="utf-8")
    print(f"Xong. val_acc tốt nhất {best:.4f}. Kết quả ở {out}")


if __name__ == "__main__":
    main()
