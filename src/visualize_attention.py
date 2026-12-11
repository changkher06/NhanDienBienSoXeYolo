"""Vẽ bản đồ cross-attention của PlateFormer-2D cho từng ký tự, và tự tách dòng.

  python src/visualize_attention.py --run results/ocr/A6_plateformer --n 8

Mỗi hàng của hình: ảnh đầu vào, rồi một ô cho mỗi ký tự dự đoán với vùng mô hình
"nhìn" vào. Tâm theo trục y của attention cho biết ký tự ở dòng trên hay dòng dưới,
từ đó in kết quả theo định dạng 2 dòng mà không cần nhãn tách dòng.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from eval_ocr import load_run
from ocr_common import OCR_DIR
from ocr_dataset import PlateOCRDataset, load_split, normalize


def line_split(text, attn_rows, feat_h):
    """Gán mỗi ký tự vào dòng trên/dưới theo tâm y của attention."""
    ys = []
    for a in attn_rows[: len(text)]:
        m = a.reshape(feat_h, -1).sum(1)
        ys.append(float((m * torch.arange(feat_h)).sum() / m.sum().clamp_min(1e-6)))
    if not ys or max(ys) - min(ys) < feat_h * 0.15:
        return text, None
    thr = (max(ys) + min(ys)) / 2
    top = "".join(c for c, y in zip(text, ys) if y < thr)
    bottom = "".join(c for c, y in zip(text, ys) if y >= thr)
    return top, bottom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--layout", default="two_lines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=OCR_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    model, cfg, charset = load_run(args.run, device)
    if cfg["model"] != "plateformer" or cfg["model_kw"].get("collapse_height"):
        raise SystemExit("Chỉ vẽ được cho PlateFormer 2D.")
    df = load_split("test", args.data)
    df = df[df.layout == args.layout].sample(args.n, random_state=args.seed)
    ds = PlateOCRDataset(df, charset, train=False, input_mode="unified", height=cfg["height"],
                         width=cfg["width"], root=args.data)
    x = normalize(torch.stack([ds[i]["image"] for i in range(len(ds))]).to(device))
    tokens, probs, attn = model.greedy(x, need_weights=True)
    fh, fw = model.feat_hw
    max_chars = 10
    fig, axes = plt.subplots(len(ds), max_chars + 1, figsize=(1.6 * (max_chars + 1), 1.0 * len(ds) + 0.5))
    axes = np.atleast_2d(axes)
    lines_out = []
    for i in range(len(ds)):
        img = (x[i].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1)
        text = charset.decode_attn(tokens[i].tolist())
        top, bottom = line_split(text, attn[i].float().cpu(), fh)
        shown = f"{top} / {bottom}" if bottom is not None else text
        lines_out.append(f"{df.iloc[i].text}\t{text}\t{shown}")
        axes[i, 0].imshow(img); axes[i, 0].set_title(f"nhãn {df.iloc[i].text}\n{shown}", fontsize=7)
        for j in range(max_chars):
            ax = axes[i, j + 1]
            ax.axis("off")
            if j < len(text):
                a = attn[i, j].float().reshape(1, 1, fh, fw)
                a = F.interpolate(a, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                ax.imshow(img); ax.imshow(a / (a.max() + 1e-8), cmap="jet", alpha=0.45)
                ax.set_title(f"{text[j]} ({probs[i, j]:.2f})", fontsize=8)
        axes[i, 0].axis("off")
    plt.tight_layout()
    out = args.run / f"attention_{args.layout}.png"
    plt.savefig(out, dpi=160)
    (args.run / f"attention_{args.layout}.txt").write_text("nhan\tdu_doan\ttach_dong\n" + "\n".join(lines_out), encoding="utf-8")
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()
