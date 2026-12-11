"""Dataset OCR: đọc crop, jitter bbox, augmentation và chuẩn bị đầu vào.

input_mode:
  unified  : letterbox cả biển (1 hoặc 2 dòng) vào height x width  (PlateFormer, CRNN-A1)
  split32  : biển có tỉ lệ rộng/cao < 2 bị cắt đôi và ghép ngang, cao 32 (CRNN-A0)
"""

from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ocr_common import OCR_DIR, letterbox, split_two_lines

BASE_MARGIN = 0.06   # biên cố định quanh bbox khi đánh giá
JITTER = 0.08        # lệch tối đa mỗi cạnh khi train, theo tỉ lệ kích thước bbox


def load_split(split, root=OCR_DIR, corrections=True):
    df = pd.read_csv(Path(root) / f"{split}.csv", keep_default_na=False, dtype={"text": str, "image_id": str})
    fix = Path(root) / "label_corrections.csv"
    if corrections and fix.exists():
        c = pd.read_csv(fix, dtype=str, keep_default_na=False)
        mapping = dict(zip(c.image_id, c.text))
        df["text_original"] = df["text"]
        df["text"] = [mapping.get(i, t) for i, t in zip(df.image_id, df.text)]
        df = df[df.text != "DROP"].reset_index(drop=True)
    return df


def crop_box(img, box, margin, jitter=0.0, rng=random):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    d = [margin + (rng.uniform(-jitter, jitter) if jitter else 0.0) for _ in range(4)]
    nx1 = int(round(x1 - d[0] * bw)); ny1 = int(round(y1 - d[1] * bh))
    nx2 = int(round(x2 + d[2] * bw)); ny2 = int(round(y2 + d[3] * bh))
    H, W = img.shape[:2]
    nx1, ny1 = max(0, nx1), max(0, ny1)
    nx2, ny2 = min(W, max(nx2, nx1 + 2)), min(H, max(ny2, ny1 + 2))
    return img[ny1:ny2, nx1:nx2]


def to_yellow(img, rng=random):
    """Đổi biển nền trắng chữ đen thành nền vàng chữ đen (biển kinh doanh vận tải): ánh xạ độ sáng
    từ màu chữ tối sang màu vàng. Ảnh RGB uint8."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g = g ** rng.uniform(0.7, 1.3)
    yellow = np.array([rng.uniform(215, 255), rng.uniform(165, 225), rng.uniform(0, 70)], np.float32)
    dark = np.array([rng.uniform(10, 50)] * 3, np.float32)
    out = dark + g[..., None] * (yellow - dark)
    return np.clip(out, 0, 255).astype(np.uint8)


def glare(img, rng=random):
    """Loá / cháy sáng cục bộ: kéo một dải ngang (thường là một dòng chữ) hoặc một đốm về phía màu trắng,
    nét chữ nhạt đi nhưng vẫn còn chút tương phản (k <= 0.92), kèm nhoè sáng (bloom)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.6:   # dải ngang: dòng dưới hay bị hơn
        y0 = rng.uniform(0.45, 1.0) * h if rng.random() < 0.65 else rng.uniform(0.0, 0.55) * h
        sig = rng.uniform(0.12, 0.4) * h
        mask = np.exp(-((yy - y0) ** 2) / (2 * sig ** 2))
    else:                    # đốm loá
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sx, sy = rng.uniform(0.15, 0.6) * w, rng.uniform(0.2, 0.7) * h
        mask = np.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    mask = mask * rng.uniform(0.55, 0.92)
    tint = np.array([255, 255, rng.uniform(200, 255)], np.float32)   # trắng hoặc hơi ngả vàng
    f = img.astype(np.float32)
    f = f + mask[..., None] * (tint - f)
    if rng.random() < 0.6:   # bloom: vùng sáng loang ra, làm mất nét mảnh
        s = rng.uniform(0.6, 2.0) * max(1.0, h / 48)
        b = cv2.GaussianBlur(f, (0, 0), s)
        m2 = (mask * rng.uniform(0.4, 1.0))[..., None]
        f = f * (1 - m2) + np.maximum(f, b) * m2
    return np.clip(f, 0, 255).astype(np.uint8)


def occlude(img, rng=random):
    """Che khuất một phần: vệt bẩn/mờ xám đè lên vài ký tự (vẫn còn vết, alpha <= 0.8) hoặc mép dưới biển bị
    khung/bóng che (vài phần trăm chiều cao). Ảnh RGB uint8."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    if rng.random() < 0.7:   # vệt bẩn / nhoè cục bộ
        cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.3, 0.9) * h
        ax, ay = rng.uniform(0.06, 0.18) * w, rng.uniform(0.1, 0.3) * h
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(ax)), max(1, int(ay))), rng.uniform(-30, 30), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.35 * min(ax, ay))) * rng.uniform(0.45, 0.8)
        local = cv2.GaussianBlur(f, (0, 0), max(1.0, h / 20))
        color = np.array([rng.uniform(110, 200)] * 3, np.float32) if rng.random() < 0.5 else local
        f = f * (1 - m[..., None]) + (color * m[..., None] if color.ndim == 1 else color * m[..., None])
    else:                    # mép dưới bị che
        k = int(rng.uniform(0.04, 0.14) * h)
        if k > 0:
            f[h - k:] = f[h - k:] * rng.uniform(0.2, 0.5) + rng.uniform(20, 60)
    return np.clip(f, 0, 255).astype(np.uint8)


def augment(img, rng=random, glare_p=0.0, yellow_p=0.0, occlude_p=0.0):
    # glare_p / yellow_p: mặc định 0 = như cũ (train_ocr.py --glare-p/--yellow-p). Lý do thêm: biển vàng 2 dòng
    # 29E07465 trong video thật bị loá nắng ở dòng dưới, OCR đọc 7/6 thành 0.
    if yellow_p and rng.random() < yellow_p:
        img = to_yellow(img, rng)
    if glare_p and rng.random() < glare_p:
        img = glare(img, rng)
    if occlude_p and rng.random() < occlude_p:
        img = occlude(img, rng)
    h, w = img.shape[:2]
    if rng.random() < 0.5:   # xoay nhỏ + phối cảnh nhẹ
        ang = rng.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        M[0, 1] += rng.uniform(-0.1, 0.1)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:   # thu nhỏ rồi phóng lại: giả lập biển xa
        f = rng.uniform(0.3, 0.8)
        small = cv2.resize(img, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.15:  # motion blur ngang
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), np.float32); kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    if rng.random() < 0.8:
        alpha, beta = rng.uniform(0.6, 1.4), rng.uniform(-40, 40)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        noise = np.random.normal(0, rng.uniform(3, 12), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.1:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 90)])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def to_tensor(img):
    """Trả tensor uint8 CxHxW; chuẩn hoá sang float làm trên GPU bằng normalize()."""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()


def normalize(x):
    """uint8 -> float trong [-1, 1] (giống (x/255-0.5)/0.5), kênh cuối cho nhanh. Gọi nhiều lần vẫn an toàn."""
    if x.dtype == torch.uint8:
        x = x.float().div_(127.5).sub_(1.0)
    return x.contiguous(memory_format=torch.channels_last)


def prepare_input(crop, input_mode, height, width):
    if input_mode == "split32":
        h, w = crop.shape[:2]
        if w / max(h, 1) < 2.0:          # quyết định theo tỉ lệ ảnh, không dùng nhãn layout
            crop = split_two_lines(crop, 32)
        return letterbox(crop, 32, width, align="left")
    return letterbox(crop, height, width)


class PlateOCRDataset(Dataset):
    def __init__(self, frame, charset, train, input_mode="unified", height=96, width=256,
                 jitter=True, max_len=10, root=OCR_DIR, cache=False, glare_p=0.0, yellow_p=0.0, occlude_p=0.0):
        self.df = frame.reset_index(drop=True)
        self.charset, self.train = charset, train
        self.input_mode, self.height, self.width = input_mode, height, width
        self.jitter, self.max_len, self.root = jitter, max_len, Path(root)
        self.glare_p, self.yellow_p, self.occlude_p = glare_p, yellow_p, occlude_p
        # Lấy sẵn ra list/mảng: df.iloc[i] trong __getitem__ rất chậm.
        self.paths = self.df.crop_path.tolist()
        self.boxes = self.df[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(dtype=float).tolist()
        self.texts = self.df.text.tolist()
        self.cache = {}
        if cache:
            for p in self.paths:
                self.cache[p] = (self.root / p).read_bytes()

    def __len__(self):
        return len(self.paths)

    def read(self, rel):
        data = self.cache.get(rel)
        if data is None:
            data = (self.root / rel).read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        img = self.read(self.paths[i])
        jit = JITTER if (self.train and self.jitter) else 0.0
        crop = crop_box(img, self.boxes[i], BASE_MARGIN, jit)
        if self.train:
            crop = augment(crop, glare_p=self.glare_p, yellow_p=self.yellow_p, occlude_p=self.occlude_p)
        x = to_tensor(prepare_input(crop, self.input_mode, self.height, self.width))
        raw = self.texts[i]
        text = "".join(c for c in raw if c in self.charset.index)
        return {
            "image": x,
            "attn_target": torch.tensor(self.charset.encode_attn(text, self.max_len), dtype=torch.long),
            "ctc_target": torch.tensor(self.charset.encode_ctc(text), dtype=torch.long),
            "ctc_len": len(text), "text": raw, "index": i,
        }


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "attn_target": torch.stack([b["attn_target"] for b in batch]),
        "ctc_target": torch.cat([b["ctc_target"] for b in batch]),
        "ctc_len": torch.tensor([b["ctc_len"] for b in batch], dtype=torch.long),
        "text": [b["text"] for b in batch],
        "index": [b["index"] for b in batch],
    }
