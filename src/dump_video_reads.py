"""Chạy pipeline demo trên video (không hiện cửa sổ, không ghi kho biển số) và lưu MỌI lượt đọc OCR:
ảnh cắt + track + khung + chuỗi đọc + độ tin cậy. Dùng để đo OCR trên biển thật của video và so sánh mô hình.

  python src/dump_video_reads.py --out results/ocr_glare/video_reads/A6 --video D:/.../video1080p.mp4 --max-frames 3000
  (mọi tham số khác giống demo_webcam.py, vd. --ocr-run results/ocr/A7_glare_ft)
"""
import csv
import sys
from pathlib import Path

import cv2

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
    rows = []
    orig_add = dw.Track.add

    def add(self, text, conf, clear=None, evidence=None):
        if evidence is not None:
            q, crop, frame_idx = evidence[0], evidence[1], evidence[2]
            name = f"t{self.id}_f{frame_idx:05d}.png"
            cv2.imwrite(str(out / "crops" / name), crop)
            rows.append({"track": self.id, "frame": frame_idx, "text": text, "conf": round(float(conf), 4),
                         "sharp": round(float(q), 4), "crop": f"crops/{name}"})
        return orig_add(self, text, conf, clear=clear, evidence=evidence)

    dw.Track.add = add
    sys.argv = [sys.argv[0], "--no-show", "--no-db"] + argv
    try:
        dw.main()
    finally:
        with open(out / "reads.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["track", "frame", "text", "conf", "sharp", "crop"])
            w.writeheader()
            w.writerows(rows)
        print(f"[dump] {len(rows)} lượt đọc -> {out / 'reads.csv'}")


if __name__ == "__main__":
    main()
