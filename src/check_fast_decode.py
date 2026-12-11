"""Kiểm tra giải mã có cache cho ra đúng kết quả như giải mã cũ, và đo tốc độ.

  python src/check_fast_decode.py --run results/ocr/A6_plateformer --n 512

Chạy trên ảnh test thật với trọng số đã train. Nếu GPU đang bận train thì số ms chỉ mang tính tương đối.
"""

import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from eval_ocr import load_run
from ocr_common import OCR_DIR
from ocr_dataset import PlateOCRDataset, collate, load_split, normalize


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    model, cfg, charset = load_run(args.run, device)
    df = load_split("test", OCR_DIR).head(args.n)
    ds = PlateOCRDataset(df, charset, train=False, input_mode=cfg["input_mode"], height=cfg["height"],
                         width=cfg["width"], root=OCR_DIR)
    amp = device.type == "cuda"
    same = total = 0
    max_dp = 0.0
    with torch.no_grad():
        for batch in DataLoader(ds, 128, collate_fn=collate, num_workers=0):
            x = normalize(batch["image"].to(device))
            with torch.autocast(device.type, enabled=amp):
                t_old, p_old, _ = model.greedy(x, need_weights=True)   # đường cũ
                t_new, p_new, _ = model.greedy(x)                       # đường có cache
            for a, b in zip(t_old.cpu().tolist(), t_new.cpu().tolist()):
                same += charset.decode_attn(a) == charset.decode_attn(b)
                total += 1
            n = min(p_old.size(1), p_new.size(1))
            max_dp = max(max_dp, (p_old[:, :n] - p_new[:, :n]).abs().max().item())
    print(f"Chuỗi giống nhau: {same}/{total}, chênh xác suất lớn nhất {max_dp:.4g}")

    x = torch.randn(1, 3, cfg["height"], cfg["width"], device=device)

    def bench(fn, reps=40):
        with torch.no_grad(), torch.autocast(device.type, enabled=amp):
            for _ in range(5):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps * 1000

    print(f"1 biển: cũ {bench(lambda: model.greedy(x, need_weights=True)):.1f} ms, "
          f"có cache {bench(lambda: model.greedy(x)):.1f} ms")


if __name__ == "__main__":
    main()
