"""Tiện ích dùng chung cho phần nhận dạng ký tự (OCR) biển số.

Bộ ký tự, mã hoá nhãn, luật định dạng biển Việt Nam, letterbox ảnh và các chỉ số.
"""

import json
import re
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OCR_DIR = PROCESSED / "ocr_unified"
RESULTS_OCR = PROJECT_ROOT / "results" / "ocr"

# Biển VN sau khi bỏ dấu "-" và ".":
#   ô tô     : 2 số tỉnh + 1-2 chữ seri + 4-5 số   (36A38576, 51LD12345)
#   xe máy   : 2 số tỉnh + 1 chữ + 1 chữ/số + 4-5 số (29X160139, 29AB12345)
# Đây là luật lọc nhãn nghi sai, không phải quy định pháp lý đầy đủ.
PLATE_RE = re.compile(r"^\d{2}[A-Z][A-Z0-9]?\d{4,5}$")


def plate_format_ok(text):
    return bool(PLATE_RE.match(str(text)))


# Luật CHẶT dùng để lọc nhận nhầm khi chạy thật (biển báo, chữ trên thân xe, chữ sơn trên đường, cửa sổ...):
# - mã tỉnh phải là mã đang cấp (11-99, trừ các số không dùng 13, 42, 44, 45, 46, 87, 91, 96);
# - chữ seri không dùng I, J, O, Q, W (dễ nhầm với 1, 0);
# - seri: 1 chữ (ô tô 30G-433.75), 2 chữ (51LD-123.45, xe máy 29AB-123.45) hoặc chữ + số (xe máy 29Y7-539.32);
# - 4 hoặc 5 số cuối (biển cũ 4 số vẫn còn lưu hành, biển mới 5 số).
VN_PROVINCES = frozenset(range(11, 100)) - {13, 42, 44, 45, 46, 87, 91, 96}
_SERI = "ABCDEFGHKLMNPRSTUVXYZ"
VN_PLATE_RE = re.compile(rf"^(\d{{2}})([{_SERI}])([{_SERI}0-9]?)(\d{{4,5}})$")


def vn_plate_ok(text):
    m = VN_PLATE_RE.match(str(text))
    return bool(m) and int(m.group(1)) in VN_PROVINCES


class Charset:
    """PAD=0, BOS=1, EOS=2 cho decoder; CTC dùng blank=0 và ký tự từ 1."""

    PAD, BOS, EOS = 0, 1, 2

    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def load(cls, path=OCR_DIR / "charset.json"):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["characters"])

    def __len__(self):
        return len(self.chars)

    # Attention decoder
    def encode_attn(self, text, max_len):
        ids = [self.index[c] + 3 for c in text][:max_len] + [self.EOS]
        return ids + [self.PAD] * (max_len + 1 - len(ids))

    def decode_attn(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.EOS:
                break
            if i >= 3:
                out.append(self.chars[i - 3])
        return "".join(out)

    @property
    def attn_classes(self):
        return len(self.chars) + 3

    # CTC
    def encode_ctc(self, text):
        return [self.index[c] + 1 for c in text]

    def decode_ctc(self, ids):
        out, prev = [], 0
        for i in ids:
            i = int(i)
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    @property
    def ctc_classes(self):
        return len(self.chars) + 1


def letterbox(img, height, width, align="center"):
    """Resize giữ tỉ lệ vào khung height x width, pad xám 127. img: HxWx3 uint8."""
    import cv2
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((height, width, 3), 127, dtype=np.uint8)
    top = (height - nh) // 2
    left = (width - nw) // 2 if align == "center" else 0
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def split_two_lines(img, height=32):
    """Heuristic baseline: cắt ngang giữa biển 2 dòng rồi ghép trái-phải."""
    import cv2
    h = img.shape[0]
    parts = [img[: h // 2], img[h // 2:]]
    resized = []
    for p in parts:
        ph, pw = p.shape[:2]
        nw = max(1, round(pw * height / max(ph, 1)))
        resized.append(cv2.resize(p, (nw, height), interpolation=cv2.INTER_AREA))
    return np.concatenate(resized, axis=1)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(preds, gts):
    errors = sum(edit_distance(p, g) for p, g in zip(preds, gts))
    return errors / max(1, sum(len(g) for g in gts))


def expected_calibration_error(conf, correct, bins=15):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def risk_coverage(conf, correct, coverages=(0.8, 0.9, 0.95, 1.0)):
    """Độ chính xác khi chỉ giữ các biển tự tin nhất; kèm AURC (thấp là tốt)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    order = np.argsort(-conf)
    sorted_correct = correct[order]
    n = len(conf)
    cum_risk = 1 - np.cumsum(sorted_correct) / np.arange(1, n + 1)
    out = {"aurc": float(cum_risk.mean()) if n else float("nan")}
    for c in coverages:
        k = max(1, int(round(c * n)))
        out[f"acc@cov{int(c * 100)}"] = float(sorted_correct[:k].mean())
    return out
