"""So sánh hai mô hình trên cùng tập test: có khác biệt thật hay chỉ là nhiễu?

  python src/compare_runs.py --a results/ocr/A0_crnn_split --b results/ocr/A6_plateformer_60ep
  python src/compare_runs.py --a results/ocr/A1_crnn_nosplit --b results/ocr/A6_plateformer_60ep --subset clean

Dùng test_predictions.csv do eval_ocr.py tạo ra. Báo cáo:
- độ chính xác từng mô hình và hiệu (b - a), khoảng tin cậy 95% bằng bootstrap ghép cặp
- kiểm định McNemar chính xác (hai phía) trên các biển hai mô hình đọc khác kết quả
Làm riêng cho: tất cả, 1 dòng, 2 dòng, xe máy. Không cần scipy.
"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from ocr_common import RESULTS_OCR


def load(run):
    df = pd.read_csv(Path(run) / "test_predictions.csv", keep_default_na=False,
                     dtype={"image_id": str, "text": str, "pred": str})
    df["ok"] = df["pred"] == df["text"]
    return df.set_index("image_id")


def mcnemar_exact(only_a, only_b):
    """p-value hai phía: dưới H0 mỗi biển 'khác kết quả' nghiêng về a hoặc b với xác suất 1/2."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a_ok, b_ok, seed=0, boots=5000):
    n = len(a_ok)
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    rng = np.random.default_rng(seed)
    diffs = np.empty(boots)
    d = b_ok.astype(float) - a_ok.astype(float)
    for i in range(boots):
        diffs[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n": n, "acc_a": float(a_ok.mean()), "acc_b": float(b_ok.mean()),
        "diff_b_minus_a": float(d.mean()), "ci95": [float(lo), float(hi)],
        "only_a_right": only_a, "only_b_right": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--subset", choices=["all", "clean"], default="all")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    common = A.index.intersection(B.index)
    if len(common) != len(A) or len(common) != len(B):
        print(f"Cảnh báo: chỉ {len(common)} biển chung (A {len(A)}, B {len(B)}).")
    A, B = A.loc[common], B.loc[common]
    if (A["text"] != B["text"]).any():
        print("Cảnh báo: nhãn hai bên khác nhau ở một số biển; dùng nhãn của A.")
    mask = np.ones(len(A), bool)
    if args.subset == "clean":
        mask = (A["format_ok"].astype(str) == "True").to_numpy()
    groups = {
        "tat_ca": mask,
        "1_dong": mask & (A["layout"] == "one_line").to_numpy(),
        "2_dong": mask & (A["layout"] == "two_lines").to_numpy(),
        "xe_may": mask & (A["folder"] == "two_rows_label_xe_may").to_numpy(),
    }
    result = {}
    print(f"A = {args.a.name}   B = {args.b.name}   (tập {args.subset})\n")
    print(f"{'nhóm':8} {'n':>5} {'acc A':>8} {'acc B':>8} {'B-A':>8} {'CI95 của B-A':>20} {'A đúng/B sai':>13} {'B đúng/A sai':>13} {'p McNemar':>10}")
    for name, m in groups.items():
        if not m.any():
            continue
        r = compare(A["ok"].to_numpy()[m], B["ok"].to_numpy()[m])
        result[name] = r
        ci = f"[{r['ci95'][0] * 100:+.2f}, {r['ci95'][1] * 100:+.2f}]"
        print(f"{name:8} {r['n']:5d} {r['acc_a'] * 100:8.2f} {r['acc_b'] * 100:8.2f} {r['diff_b_minus_a'] * 100:+8.2f} "
              f"{ci:>20} {r['only_a_right']:13d} {r['only_b_right']:13d} {r['mcnemar_p']:10.4f}")
    print("\nĐọc kết quả: p < 0,05 và CI không chứa 0 nghĩa là hai mô hình khác nhau thật; ngược lại chỉ nên nói 'tương đương'.")
    out = args.b / f"compare_vs_{args.a.name}_{args.subset}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()
