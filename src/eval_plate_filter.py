"""Đo bộ lọc nhận nhầm (biển báo, chữ trên thân xe, cửa sổ...) trên một video: chạy pipeline demo_webcam (không hiện
cửa sổ, không ghi kho biển số, không ghi video) và lưu thống kê MỌI track ra JSON + ảnh cắt rõ nhất của mỗi track.

  python src/eval_plate_filter.py --out results/plate_filter/truoc --video D:/Test/Deeplearning/DataTest/video1080p.mp4
  (mọi tham số khác giống demo_webcam.py, vd. --no-plate-filter)

tracks.json: mỗi track có số khung thấy, tỉ lệ rộng/cao (theo khung gốc), chiều cao, độ tin cậy YOLO, các chuỗi đọc,
chuỗi đã chốt. Dùng để chỉnh ngưỡng tỉ lệ khung và đếm biển đúng / biển rác trước và sau khi lọc.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_webcam as dw  # noqa: E402


def main():
    argv = sys.argv[1:]
    if "--out" not in argv:
        raise SystemExit("cần --out <thư mục>")
    i = argv.index("--out")
    out = Path(argv[i + 1])
    del argv[i:i + 2]
    (out / "crops").mkdir(parents=True, exist_ok=True)
    stats = {}
    state = {"scale": 1.0}

    def rec(t):
        return stats.setdefault(t.id, {"id": t.id, "boxes": [], "reads": [], "locks": [], "best": {}})

    orig_init, orig_update, orig_add = dw.Track.__init__, dw.Track.update, dw.Track.add

    def init(self, tid, box, frame_idx, history):
        orig_init(self, tid, box, frame_idx, history)
        r = rec(self)
        r["first"] = frame_idx
        b = np.array(box, float) / state["scale"]
        r["boxes"].append([round(float(b[2] - b[0]), 1), round(float(b[3] - b[1]), 1)])

    def update(self, box, frame_idx, alpha=0.7):
        orig_update(self, box, frame_idx, alpha)
        b = np.array(box, float) / state["scale"]
        r = rec(self)
        r["boxes"].append([round(float(b[2] - b[0]), 1), round(float(b[3] - b[1]), 1)])
        r["last"] = frame_idx

    def add(self, text, conf, clear=None, evidence=None):
        was = self.locked
        res = orig_add(self, text, conf, clear=clear, evidence=evidence)
        r = rec(self)
        r["reads"].append([text, round(float(conf), 3)])
        if evidence is not None and text and (text not in r["best"] or evidence[0] > r["best"][text][0]):
            r["best"][text] = (float(evidence[0]), evidence[1])
        if self.locked and self.locked != was:
            r["locks"].append(self.locked)
        return res

    dw.Track.__init__, dw.Track.update, dw.Track.add = init, update, add
    orig_fit = dw.fit_width

    def fit(frame, width):
        small, scale = orig_fit(frame, width)
        state["scale"] = scale
        return small, scale

    dw.fit_width = fit
    sys.argv = [sys.argv[0], "--no-show", "--no-db"] + argv
    try:
        dw.main()
    finally:
        rows = []
        for tid, r in sorted(stats.items()):
            wh = np.array(r["boxes"]) if r["boxes"] else np.zeros((0, 2))
            asp = wh[:, 0] / np.maximum(wh[:, 1], 1) if len(wh) else np.zeros(0)
            texts = Counter(t for t, _ in r["reads"] if t)
            top = texts.most_common(1)[0][0] if texts else ""
            crop_name = ""
            key = r["locks"][-1] if r["locks"] else top
            if key in r["best"]:
                crop_name = f"crops/t{tid}_{key}.png"
                cv2.imwrite(str(out / crop_name), r["best"][key][1])
            rows.append({
                "id": tid, "first": r.get("first"), "last": r.get("last", r.get("first")), "hits": len(wh),
                "aspect_med": round(float(np.median(asp)), 2) if len(asp) else None,
                "h_med": round(float(np.median(wh[:, 1])), 1) if len(wh) else None,
                "n_reads": len(r["reads"]), "top": top, "top_n": texts[top] if top else 0,
                "fmt_ok": sum(1 for t, _ in r["reads"] if t and dw.plate_format_ok(t)),
                "strict_ok": sum(1 for t, _ in r["reads"] if t and getattr(dw, "vn_plate_ok", dw.plate_format_ok)(t)),
                "locks": r["locks"], "crop": crop_name,
                "texts": texts.most_common(5),
                "seq": [t for t, _ in r["reads"]],
                "conf_seq": [c for _, c in r["reads"]],
                "asp_seq": [round(w / max(h, 1), 2) for w, h in r["boxes"]],
            })
        (out / "tracks.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[eval] {len(rows)} track -> {out / 'tracks.json'}")


if __name__ == "__main__":
    main()
