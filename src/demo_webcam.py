"""Demo nhận dạng biển số trực tiếp: webcam -> YOLO -> theo dõi -> OCR (A6) -> bỏ phiếu theo thời gian.

  python src/demo_webcam.py --yolo models/yolo/<bản tốt>/best.pt
  python src/demo_webcam.py --yolo ... --camera 1 --backend msmf
  python src/demo_webcam.py --yolo ... --video clip.mp4 --save results/demo/out.mp4 --no-show   (chạy trên video có sẵn)

Kho biển số: mỗi biển đọc ổn định được lưu vào SQLite (results/demo/plates.db) và có ID cố định theo nội dung biển,
nên xe quay lại vẫn hiện cùng ID (kèm lần đầu/lần cuối/số lần thấy). Tắt bằng --no-db; xem lại bằng --list-db.

Phím: q hoặc Esc để thoát, s để chụp ảnh khung hình hiện tại vào results/demo/.

Cách hoạt động:
- YOLO tìm biển; bộ theo dõi IoU gán mã số cho từng biển qua các khung hình.
- Mỗi vài khung hình, OCR đọc lại các biển đang theo dõi (gộp một lô để nhanh).
- Kết quả cuối của mỗi biển là chuỗi thắng phiếu có trọng số (độ tin cậy, biển đúng định dạng VN được cộng điểm,
  khung hình mới hơn nặng hơn), nên chữ trên màn hình ổn định thay vì nhấp nháy.
"""

import argparse
import queue
import sqlite3
import threading
from collections import defaultdict, deque
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from eval_ocr import load_run
from ocr_common import PROJECT_ROOT, plate_format_ok, vn_plate_ok
from ocr_dataset import BASE_MARGIN, crop_box, normalize, prepare_input, to_tensor
from train_ocr import predict_batch

OUT_DIR = PROJECT_ROOT / "results" / "demo"


# ----------------------------------------------------------------- phát hiện
LITEALPR_WEIGHTS = PROJECT_ROOT / "models" / "external" / "anhone3_LiteALPR" / "yolov8n_efficient_best.pt"
LITEALPR_ENGINE = LITEALPR_WEIGHTS.with_suffix(".engine")   # TensorRT FP32, vào 1088x1920; chỉ chạy trên máy đã xuất


def trt_usable(engine=LITEALPR_ENGINE):
    """Engine TensorRT chỉ dùng được khi có file, có GPU CUDA và import được tensorrt (chỉ có trong .venv của dự án)."""
    if not Path(engine).exists() or not torch.cuda.is_available():
        return False
    try:
        import tensorrt  # noqa: F401
    except Exception:
        return False
    return True


def relaunch_in_venv(script):
    """Nếu đang chạy bằng Python không có CUDA (vd. Python cài sẵn trên máy, torch bản CPU) mà dự án có .venv
    thì chạy lại chính script này bằng .venv\\Scripts\\python.exe rồi thoát. Tắt bằng biến môi trường NO_VENV_RELAUNCH=1."""
    import os
    import subprocess
    import sys
    venv_py = PROJECT_ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if torch.cuda.is_available() or os.environ.get("NO_VENV_RELAUNCH") or not venv_py.exists():
        return
    try:
        if Path(sys.executable).resolve() == venv_py.resolve():
            return
    except OSError:
        return
    print(f"[python] {sys.executable} không có PyTorch CUDA (sẽ rất chậm) -> chạy lại bằng {venv_py}", flush=True)
    env = dict(os.environ, NO_VENV_RELAUNCH="1")
    raise SystemExit(subprocess.call([str(venv_py), str(Path(script).resolve()), *sys.argv[1:]], env=env))


CPU_WARNING = ("Đang chạy CPU (Python này không có PyTorch CUDA) — rất chậm. "
               "Hãy mở bằng chay_gui.bat hoặc .venv\\Scripts\\python.exe")


def default_yolo(det_imgsz=1920, det_on_small=False, device="cuda"):
    """YOLO mặc định: engine TensorRT nếu có file và dùng được (GPU, det-imgsz 1920 khớp đầu vào 1088x1920 của engine),
    không thì LiteALPR .pt như cũ. Với khung 16:9 (video 1080p/4K, webcam 1280x720) engine co giãn y hệt .pt."""
    if det_on_small or det_imgsz != 1920 or not str(device).startswith("cuda") or not trt_usable():
        return LITEALPR_WEIGHTS
    return LITEALPR_ENGINE


Y26_WEIGHTS = PROJECT_ROOT / "models" / "external" / "Cuonglam_vn-lp-y26" / "best.pt"
OWN_WEIGHTS = PROJECT_ROOT / "results" / "yolo" / "full_20261126_152824" / "train" / "weights" / "best.pt"


class YoloDetector:
    def __init__(self, weights, imgsz=640, conf=0.15, device=None, det_imgsz=1920, on_small=False,
                 min_box_h=20, max_box_frac=0.2, half=True, gpu_pre=True):
        from ultralytics import YOLO
        self.note = ""   # thông báo cho người dùng (vd. engine hỏng nên đã quay về .pt)
        self.is_engine = str(weights).lower().endswith(".engine")
        if self.is_engine:
            # nạp thử engine ngay (ultralytics chỉ nạp ở lần predict đầu); không được thì quay về .pt cùng tên
            err = None
            if not trt_usable(weights):
                err = "không có tensorrt/CUDA trong Python này"
            else:
                try:
                    self.model = YOLO(str(weights), task="detect")
                    self.model.predict(np.zeros((1080, 1920, 3), np.uint8), conf=conf, verbose=False, device=0)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
            if err:
                pt = Path(weights).with_suffix(".pt")
                if not pt.exists():
                    raise RuntimeError(f"Không nạp được engine TensorRT ({err}) và không có {pt.name} để thay")
                self.note = f"Không dùng được TensorRT ({err}), đã chuyển sang {pt.name}"
                print("[yolo] CẢNH BÁO:", self.note)
                weights, self.is_engine = pt, False
        self.weights = Path(weights)
        if not self.is_engine:
            self.model = YOLO(str(weights))
        self.imgsz, self.conf = imgsz, conf
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        # FP16 chi co tac dung tren GPU; tren CPU luon dung FP32
        # engine đã cố định độ chính xác lúc xuất nên không truyền FP16 cho nó
        self.half = bool(half) and str(self.device) != "cpu" and torch.cuda.is_available() and not self.is_engine
        # ultralytics mới đổi 'half' thành 'quantize=16' (dùng 'half' sẽ in cảnh báo mỗi khung); tắt FP16 thì không truyền gì
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
            new_api = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            new_api = False
        self.prec = ({"quantize": 16} if new_api else {"half": True}) if self.half else {}
        self.gpu_pre = bool(gpu_pre) and str(self.device) != "cpu" and torch.cuda.is_available()
        self._be = None
        self.det_imgsz, self.on_small = det_imgsz, on_small
        self.min_box_h, self.max_box_frac = min_box_h, max_box_frac
        self.n_aspect_rej = 0   # số hộp bị bỏ vì tỉ lệ rộng/cao không giống biển

    def detect_scaled(self, frame, small, scale):
        """Phát hiện trên khung GỐC (imgsz = det_imgsz) rồi đổi hộp sang toạ độ khung nhỏ; lọc hộp quá thấp
        (< min_box_h px khung gốc) hoặc quá cao (> max_box_frac chiều cao khung). on_small=True: kiểu cũ."""
        if self.on_small:
            dets = self.detect(small)
        else:
            try:
                dets = self.detect(frame, self.det_imgsz)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.det_imgsz <= 1600:
                    raise
                print(f"[yolo] CẢNH BÁO: imgsz {self.det_imgsz} hết VRAM, hạ xuống 1600")
                self.det_imgsz = 1600
                dets = self.detect(frame, self.det_imgsz)
            dets = [(tuple(v * scale for v in b), c) for b, c in dets]
        out = []
        H = small.shape[0]
        flt = PLATE_FILTER["enabled"]
        lo, hi = PLATE_FILTER["min_aspect"], PLATE_FILTER["max_aspect"]
        for b, c in dets:
            h = b[3] - b[1]
            if h / scale < self.min_box_h or h > self.max_box_frac * H:
                continue
            if flt and not (lo <= (b[2] - b[0]) / max(h, 1e-6) <= hi):
                self.n_aspect_rej += 1
                continue
            out.append((b, c))
        return out

    def detect(self, frame, imgsz=None):
        if self.gpu_pre:
            try:
                return self._detect_gpu(frame, imgsz or self.imgsz)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:   # lỗi bất ngờ: quay về đường chuẩn của ultralytics
                print("[yolo] tiền xử lý GPU lỗi, dùng đường chuẩn:", type(e).__name__, e)
                self.gpu_pre = False
        return self._detect_std(frame, imgsz)

    def _detect_std(self, frame, imgsz=None):
        # engine TensorRT có kích thước vào cố định: để ultralytics tự lấy imgsz từ metadata của engine
        kw = {} if self.is_engine else {"imgsz": imgsz or self.imgsz}
        res = self.model.predict(frame, conf=self.conf, verbose=False, device=self.device, **kw, **self.prec)[0]
        if len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        return [(tuple(b), float(c)) for b, c in zip(xyxy, conf)]

    @torch.inference_mode()
    def _detect_gpu(self, frame, imgsz):
        """Như predict() của ultralytics nhưng letterbox/chuẩn hoá làm trên GPU: chỉ chép khung uint8 lên GPU,
        đổi BGR->RGB, co giãn (nếu cần), đệm 114, chia 255, rồi gọi thẳng backend (PyTorch hoặc TensorRT) + NMS."""
        import torch.nn.functional as F
        from ultralytics.utils import nms
        if self._be is None:
            ref = self._detect_std(frame, imgsz)            # dựng predictor/AutoBackend của ultralytics
            p = self.model.predictor
            self._be, self._dev, self._args = p.model, p.device, p.args
            st = p.model.stride
            self._stride = int(st.max()) if hasattr(st, "max") else int(st)
            dyn = p.model.format == "pt" or getattr(p.model, "dynamic", False)
            self._fixed = None if dyn else tuple(int(v) for v in p.imgsz)   # engine: khung vào cố định (h, w)
            got = self._detect_gpu(frame, imgsz)
            diff = max((max(abs(a - b) for a, b in zip(x[0], y[0])) for x, y in zip(sorted(ref), sorted(got))), default=0.0)
            print(f"[yolo] tiền xử lý GPU ({p.model.format}, {'FP16' if p.model.fp16 else 'FP32'}"
                  f"{', vào ' + str(self._fixed) if self._fixed else ''}): khung đầu {len(got)} hộp "
                  f"(chuẩn {len(ref)}), lệch tối đa {diff:.2f} px")
            return got
        h, w = frame.shape[:2]
        H, W = self._fixed if self._fixed else (imgsz, imgsz)
        r = min(H / h, W / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = W - nw, H - nh
        if not self._fixed:
            dw, dh = dw % self._stride, dh % self._stride
        dw, dh = dw / 2, dh / 2
        top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
        t = torch.from_numpy(np.ascontiguousarray(frame)).to(self._dev, non_blocking=True)
        t = t.permute(2, 0, 1).flip(0).unsqueeze(0).to(torch.float16 if self._be.fp16 else torch.float32)
        if (nw, nh) != (w, h):
            t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        if top or bottom or left or right:
            t = F.pad(t, (left, right, top, bottom), value=114.0)
        t = t / 255
        preds = self._be(t)
        out = nms.non_max_suppression(preds, self.conf, self._args.iou, None, False, max_det=self._args.max_det,
                                      nc=0, end2end=getattr(self._be, "end2end", False))[0]
        if len(out) == 0:
            return []
        b = out[:, :4].float()
        b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clamp(0, w)
        b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clamp(0, h)
        b, c = b.cpu().numpy(), out[:, 4].float().cpu().numpy()
        return [(tuple(x), float(s)) for x, s in zip(b, c)]


# ------------------------------------------------------------------ theo dõi
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


CONTEXT_MAX_W = 1920


def frame_context(frame, box):
    """Bản sao khung gốc (thu về rộng tối đa CONTEXT_MAX_W) + hộp biển theo toạ độ bản sao, để làm ảnh bằng chứng."""
    h, w = frame.shape[:2]
    s = min(1.0, CONTEXT_MAX_W / w)
    img = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame.copy()
    return img, tuple(float(v) * s for v in box)


PLATE_FILTER = {   # lọc nhận nhầm (biển báo, chữ trên thân xe, chữ sơn trên đường, cửa sổ...) sau YOLO
    "enabled": True,
    # tỉ lệ rộng/cao của hộp YOLO (khung gốc). Biển 1 dòng ~4,5:1, 2 dòng ~1,4:1 (xe máy) đến 2:1 (ô tô);
    # chỉnh trên video1080p, xem src/eval_plate_filter.py
    # Đo trên video1080p (137 biển chốt): biển thật 0,95-2,2 (biển 2 dòng bị nghiêng xuống tới 0,95), song cửa sổ 0,88.
    "min_aspect": 0.8,    # từng hộp: thấp hơn thì bỏ ngay, không tạo track
    "max_aspect": 6.5,
    "lock_aspect": 0.93,  # muốn CHỐT: trung vị tỉ lệ các hộp của track phải từ mức này (biển thật thấp nhất 0,95)
    # track chỉ hiện (và được cấp ID hiển thị) khi một chuỗi đúng định dạng biển VN được đọc ra GIỐNG NHAU ít nhất
    # `show_reads` lần trong `show_window` lần đọc gần nhất. Đo trên video1080p: OCR đọc gần như mọi vật (biển quảng
    # cáo, chữ trên thân xe, song cửa) ra chuỗi đúng định dạng, nhưng mỗi lần một khác; biển thật đọc ra lặp lại.
    # 4 trong 8: trên mẫu có gán nhãn, ẩn 5/7 track rác, giữ 23/25 track biển thật, mọi biển đã chốt vẫn hiện.
    "show_reads": 4,
    "show_window": 8,
    # track đã đọc `reject_after` lần mà không lần nào đúng định dạng: coi là vật khác, ẩn hẳn và thôi đọc OCR
    "reject_after": 6,
}


def plate_ok(text):
    """Định dạng dùng để chốt / hiện biển: luật chặt (mã tỉnh, chữ seri) khi bật bộ lọc, luật cũ khi tắt."""
    return vn_plate_ok(text) if PLATE_FILTER["enabled"] else plate_format_ok(text)


LOCK = {   # luật chốt biển (đặt lại từ tham số dòng lệnh / GUI)
    "min_reads": 5,      # chuỗi thắng phải có ít nhất N lần đọc
    "share": 0.8,        # và chiếm ít nhất tỉ lệ phiếu (có trọng số) này
    # độ tin cậy TB (= xác suất mô hình × độ nét 0,25..1) của các lần đọc đó. Đo trên video1080p: 0,5 chỉ chốt 6 biển
    # vì nhiều biển thật đọc giống nhau 12/12 lần nhưng ảnh hơi mờ (TB 0,26-0,4); 0,3 chốt 13, không biển rác nào.
    "conf": 0.3,
    "unlock_reads": 2,   # N lần đọc rõ liên tiếp ra chuỗi khác thì mở khoá
    "clear": 0.35,       # lần đọc có độ tin cậy dưới mức này coi là mờ, không tính khi kiểm tra lại
    # Lịch sử dài của track (KHÔNG bị xoá khi bỏ phiếu đặt lại): chuỗi muốn chốt phải chiếm ít nhất `hist_share` trong
    # `window` lần đọc gần nhất. Lý do: biển 29E07465 (vàng, dòng 2 bị loá/che nửa dưới) đọc lung tung 29S00405,
    # 29E00405, 29E01405, 29C07465... ; luật cũ xoá phiếu cũ khi 3 lần liền ra cùng chuỗi rồi chốt nhầm 29E00405 chỉ
    # sau 5 lần đọc. Track đọc không ổn định thì để chưa chốt (an toàn cho phạt nguội) thay vì chốt sai.
    "window": 20,
    "hist_share": 0.6,
}


class Track:
    def __init__(self, tid, box, frame_idx, history):
        self.id, self.box = tid, np.array(box, float)
        self.first_frame = self.last_ocr = frame_idx
        self.missed = 0
        self.hits = 1
        self.readings = deque(maxlen=history)    # (text, conf)
        self.plate_id = None                     # ID cố định trong kho biển số
        self.vel = np.zeros(2)                   # vận tốc tâm (điểm ảnh/khung)
        self.last_seen = frame_idx
        self.last_db = -10**9
        self.locked = None        # bien da chot ro, giu nguyen cho toi khi co bang chung ro rang khac
        self.locked_share = 0.0
        self.locked_conf = 0.0
        self.challenge = []       # cac lan doc ro ra chuoi khac voi bien da chot
        self.crops = {}           # chuoi -> (do net, anh cat BGR, khung, gio may, do tin cay): anh ro nhat cua moi chuoi
        self.just_locked = False  # co de vong lap chinh xu ly (kho bien so, anh bang chung, ghi su kien)
        self.unlocked_from = None
        self.ev_quality = -1.0    # do net cua anh bang chung da luu
        self.history = deque(maxlen=max(1, int(LOCK["window"])))   # moi chuoi doc duoc, khong bi xoa khi dat lai phieu
        self.n_ocr = 0            # tong so lan doc OCR
        self.n_valid = 0          # so lan doc dung dinh dang bien VN (plate_ok)
        self.rejected = False     # doc du lau ma khong lan nao ra bien VN: vat khac, an va thoi doc
        self.vid = None           # ID hien thi, chi cap khi track da co lan doc dung dinh dang
        self.aspects = deque([self._aspect(box)], maxlen=2000)   # ti le rong/cao cac hop gan day

    @staticmethod
    def _aspect(box):
        return float(box[2] - box[0]) / max(float(box[3] - box[1]), 1e-6)

    def aspect_ok(self):
        return not PLATE_FILTER["enabled"] or float(np.median(self.aspects)) >= PLATE_FILTER["lock_aspect"]

    def predict(self):
        """Hộp dự đoán ở khung hiện tại: dịch tâm theo vận tốc, nhân với số khung đã mất dấu + 1."""
        k = self.missed + 1
        b = self.box.copy()
        b[[0, 2]] += self.vel[0] * k
        b[[1, 3]] += self.vel[1] * k
        return b

    def update(self, box, frame_idx, alpha=0.7):
        box = np.array(box, float)
        self.aspects.append(self._aspect(box))
        dt = max(frame_idx - self.last_seen, 1)
        c_old = (self.box[:2] + self.box[2:]) / 2
        c_new = (box[:2] + box[2:]) / 2
        v = (c_new - c_old) / dt
        self.vel = 0.6 * v + 0.4 * self.vel
        self.box = alpha * box + (1 - alpha) * self.box if self.missed == 0 else box
        self.last_seen = frame_idx
        self.missed = 0
        self.hits += 1

    def _best_of(self, readings):
        score = defaultdict(float)
        n = len(readings)
        for i, (t, c) in enumerate(readings):
            if t:
                score[t] += c * (1.5 if plate_ok(t) else 1.0) * (0.9 ** (n - 1 - i))
        return max(score, key=score.get) if score else ""

    def _keep_crop(self, text, conf, evidence):
        """Giữ ảnh cắt rõ nhất cho mỗi chuỗi đang có trong phiếu (để lưu bằng chứng khi chốt). Cả khung hình chỉ được
        sao (thu về rộng tối đa 1920) khi có ảnh rõ nhất MỚI, nên mỗi chuỗi giữ đúng một khung trong bộ nhớ."""
        if evidence is None or not text:
            return
        q, crop, frame_idx, wall = evidence[:4]
        old = self.crops.get(text)
        if old is None or q > old[0]:
            ctx = frame_context(evidence[4], evidence[5]) if len(evidence) >= 6 and evidence[4] is not None else None
            self.crops[text] = (q, crop, frame_idx, wall, conf, ctx)

    def _prune_crops(self):
        keep = {t for t, _ in self.readings} | {t for t, _ in self.challenge} | {self.locked}
        for t in [t for t in self.crops if t not in keep]:
            del self.crops[t]

    def add(self, text, conf, clear=None, evidence=None):
        """Them mot lan doc. evidence = (do net, anh cat BGR, khung, gio may) hoac None.
        - Bien chua chot: bo phieu. Neu 3 lan doc moi nhat cung ra mot chuoi khac han cac lan truoc do (bien moi vao
          dung cho bien cu) thi bo cac lan doc cu. CHOT khi chuoi thang phieu co it nhat LOCK['min_reads'] phieu, chiem
          it nhat LOCK['share'] so phieu (co trong so), dung dinh dang bien VN va do tin cay trung binh it nhat LOCK['conf'].
        - Bien da chot: chi doc lai de kiem tra. Lan doc mo/khong chac (do tin cay duoi `clear`) khong lam gi; lan doc ra
          dung chuoi da chot xoa cac lan nghi ngo. Khi LOCK['unlock_reads'] lan doc RO lien tiep ra chuoi khac (vd. hai xe
          sat nhau bi gan nham cung mot track) thi MO KHOA: bo het phieu cu, bo ID kho, bo phieu lai tu cac lan doc moi.
          Khong bao gio doan bien tu kho du lieu.
        """
        clear = LOCK["clear"] if clear is None else clear
        self.n_ocr += 1
        if text and plate_ok(text):
            self.n_valid += 1
        elif (PLATE_FILTER["enabled"] and not self.locked and self.n_valid == 0
              and self.n_ocr >= PLATE_FILTER["reject_after"]):
            self.rejected = True
        if text:
            self.history.append(text)
        if self.locked:
            if text == self.locked:
                self.readings.append((text, conf))
                self.challenge.clear()
                self._keep_crop(text, conf, evidence)
                return
            if text and conf >= clear:
                self.challenge.append((text, conf))
                self._keep_crop(text, conf, evidence)
                if len(self.challenge) >= LOCK["unlock_reads"]:
                    self.unlocked_from = self.locked
                    self.readings.clear()
                    self.readings.extend(self.challenge)
                    self.locked, self.plate_id = None, None
                    self.locked_share = self.locked_conf = 0.0
                    self.challenge = []
                    self.ev_quality = -1.0
                    self._prune_crops()
            return
        self.readings.append((text, conf))
        self._keep_crop(text, conf, evidence)
        rd = list(self.readings)
        if len(rd) >= 4:
            last = [t for t, _ in rd[-3:]]
            prior_best = self._best_of(rd[:-3])
            if last[0] and last.count(last[0]) == 3 and prior_best and last[0] != prior_best:
                self.readings.clear()
                self.readings.extend(rd[-3:])
                self.plate_id = None
        self._prune_crops()
        best, share, support = self.vote()
        if best and support >= LOCK["min_reads"] and share >= LOCK["share"] and plate_ok(best):
            cs = [c for t, c in self.readings if t == best]
            hist_ok = self.history.count(best) >= LOCK["hist_share"] * len(self.history)
            if sum(cs) / len(cs) >= LOCK["conf"] and hist_ok and self.aspect_ok():
                self.locked, self.locked_share, self.locked_conf = best, share, sum(cs) / len(cs)
                self.just_locked = True
                self._prune_crops()

    def vote(self):
        """Chuỗi thắng phiếu và phần trăm phiếu của nó. Khung hình mới hơn có trọng số lớn hơn."""
        if self.locked:
            n_locked = sum(1 for t, _ in self.readings if t == self.locked)
            return self.locked, max(self.locked_share, 0.75), max(n_locked, 6)
        if not self.readings:
            return "", 0.0, 0
        score, total = defaultdict(float), 0.0
        n = len(self.readings)
        for i, (text, conf) in enumerate(self.readings):
            if not text:
                continue
            w = conf * (1.5 if plate_ok(text) else 1.0) * (0.9 ** (n - 1 - i))
            score[text] += w
            total += w
        if not score:
            return "", 0.0, 0
        best = max(score, key=score.get)
        support = sum(1 for t, _ in self.readings if t == best)
        return best, score[best] / total, support


class Tracker:
    """Theo dõi kiểu ByteTrack đơn giản cho biển chuyển động nhanh:
    - dự đoán vị trí theo vận tốc rồi mới ghép (biển nhảy xa giữa 2 khung vẫn ghép được);
    - ghép bằng IoU cộng điểm gần tâm (tính theo bề rộng biển), nên IoU = 0 vẫn ghép được nếu đủ gần;
    - hai vòng: phát hiện tin cậy cao ghép trước, phát hiện tin cậy thấp (mờ do chuyển động) nhặt lại các track còn lại,
      nhưng chỉ phát hiện tin cậy cao mới được tạo track mới;
    - giữ track bị mất tới max_missed khung (ra khỏi khung/bị che rồi quay lại).
    """

    def __init__(self, iou_thr=0.15, max_missed=30, history=12, conf_high=0.35, dist_gate=1.2):
        self.iou_thr, self.max_missed, self.history = iou_thr, max_missed, history
        self.conf_high, self.dist_gate = conf_high, dist_gate
        self.tracks, self.next_id = [], 1

    def _score(self, track, box):
        p = track.predict()
        v = iou(p, box)
        cp, cb = (p[:2] + p[2:]) / 2, (np.array(box[:2]) + np.array(box[2:])) / 2
        w = max(p[2] - p[0], 1.0)
        d = float(np.hypot(*(cp - cb))) / w
        if v < self.iou_thr and d > self.dist_gate:
            return 0.0
        return v + 0.5 * max(0.0, 1.0 - d / self.dist_gate) + 1e-3

    def _match(self, track_idx, dets, det_idx, frame_idx):
        pairs = []
        for ti in track_idx:
            for di in det_idx:
                sc = self._score(self.tracks[ti], dets[di][0])
                if sc > 0:
                    pairs.append((sc, ti, di))
        pairs.sort(reverse=True)
        ut, ud = set(), set()
        for _, ti, di in pairs:
            if ti in ut or di in ud:
                continue
            self.tracks[ti].update(dets[di][0], frame_idx)
            ut.add(ti); ud.add(di)
        return ut, ud

    def update(self, dets, frame_idx):
        high = [i for i, (_, c) in enumerate(dets) if c >= self.conf_high]
        low = [i for i, (_, c) in enumerate(dets) if c < self.conf_high]
        all_t = list(range(len(self.tracks)))
        ut1, ud1 = self._match(all_t, dets, high, frame_idx)
        rest = [i for i in all_t if i not in ut1]
        ut2, _ = self._match(rest, dets, low, frame_idx)
        matched = ut1 | ut2
        for ti, t in enumerate(self.tracks):
            if ti not in matched:
                t.missed += 1
        for di in high:
            if di not in ud1:
                self.tracks.append(Track(self.next_id, dets[di][0], frame_idx, self.history))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed == 0]


# ------------------------------------------------------------ kho biển số
def edit_distance(a, b, cap=2):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class PlateRegistry:
    """Kho biển số đã từng xuất hiện. ID gắn theo nội dung biển, không theo track.

    Khớp chính xác trước; nếu không có thì khớp gần đúng (cùng độ dài, lệch tối đa `fuzzy` ký tự và chỉ có đúng một ứng viên)
    để một lần đọc nhầm 1 ký tự không tạo ID mới. Các cách đọc khác nhau được lưu ở bảng alias.
    """

    def __init__(self, path, fuzzy=0, revisit_gap=30.0):
        self.revisit_gap = revisit_gap
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.fuzzy = fuzzy
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS plates(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT UNIQUE, "
            "first_seen REAL, last_seen REAL, sightings INTEGER);"
            "CREATE TABLE IF NOT EXISTS alias(text TEXT PRIMARY KEY, plate_id INTEGER);")
        self.db.commit()
        self.cache = {}    # id -> (text, first, last, sightings)
        for r in self.db.execute("SELECT id,text,first_seen,last_seen,sightings FROM plates"):
            self.cache[r[0]] = r[1:]
        self.alias = dict(self.db.execute("SELECT text,plate_id FROM alias").fetchall())

    def _find(self, text):
        if text in self.alias:
            return self.alias[text]
        if self.fuzzy > 0:
            cands = [i for i, (t, *_) in self.cache.items()
                     if len(t) == len(text) and edit_distance(t, text, self.fuzzy) <= self.fuzzy]
            if len(cands) == 1:
                return cands[0]
        return None

    def assign(self, text, now=None):
        """Trả về (id, số lần thấy, mới?). Gọi một lần khi một track chốt được biển."""
        now = now or time.time()
        pid = self._find(text)
        new = pid is None
        if new:
            cur = self.db.execute("INSERT INTO plates(text,first_seen,last_seen,sightings) VALUES(?,?,?,1)", (text, now, now))
            pid = cur.lastrowid
            self.cache[pid] = (text, now, now, 1)
        else:
            t, first, last, n = self.cache[pid]
            add = 1 if now - last > self.revisit_gap else 0   # chi tinh la lan thay moi khi vang mat lau
            self.cache[pid] = (t, first, now, n + add)
            self.db.execute("UPDATE plates SET last_seen=?, sightings=sightings+? WHERE id=?", (now, add, pid))
        if text not in self.alias:
            self.alias[text] = pid
            self.db.execute("INSERT OR IGNORE INTO alias(text,plate_id) VALUES(?,?)", (text, pid))
        self.db.commit()
        return pid, self.cache[pid][3], new

    def touch(self, pid, now=None):
        now = now or time.time()
        t, first, _, n = self.cache[pid]
        self.cache[pid] = (t, first, now, n)
        self.db.execute("UPDATE plates SET last_seen=? WHERE id=?", (now, pid))
        self.db.commit()

    def info(self, pid):
        return self.cache[pid]

    def backup(self, dest):
        """Sao lưu toàn bộ kho sang file `dest` (API backup của SQLite, an toàn khi kho đang mở)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.db.commit()
        out = sqlite3.connect(str(dest))
        with out:
            self.db.backup(out)
        out.close()
        return dest

    def clear(self):
        """Xoá hết biển số và bí danh; ID đếm lại từ 1. Trả về số biển đã xoá."""
        n = len(self.cache)
        self.db.execute("DELETE FROM plates")
        self.db.execute("DELETE FROM alias")
        try:
            self.db.execute("DELETE FROM sqlite_sequence WHERE name='plates'")
        except sqlite3.Error:
            pass
        self.db.commit()
        self.cache.clear()
        self.alias.clear()
        return n

    def close(self):
        self.db.commit()
        self.db.close()


EVIDENCE_DIR = OUT_DIR / "evidence"


class EvidenceWriter:
    """Bằng chứng cho người duyệt: mỗi lần chốt biển lưu ảnh cắt RÕ NHẤT trong các lần đọc ra đúng chuỗi đã chốt
    (JPG, cắt từ khung gốc) kèm thời điểm trong video, giờ máy, độ tin cậy; mỗi lần mở khoá ghi một dòng sự kiện.
    Tất cả nằm trong results/demo/evidence/<lượt chạy>/ với bảng bang_chung.csv (mở được bằng Excel)."""

    FIELDS = ["su_kien", "bien", "plate_id", "track_id", "thoi_gian_video", "giay_video", "khung_nguon", "gio_may",
              "do_tin_cay", "do_net", "anh", "anh_khung", "ghi_chu"]

    def __init__(self, root=EVIDENCE_DIR, name=None, src_fps=0.0, skip=1, source=""):
        self.dir = Path(root) / (name or time.strftime("%Y%m%d_%H%M%S"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.src_fps, self.skip, self.source = src_fps or 0.0, max(1, int(skip or 1)), str(source)
        self.rows, self.index = [], {}
        self.csv = self.dir / "bang_chung.csv"

    def _when(self, frame_idx, wall):
        src = frame_idx * self.skip
        if self.src_fps > 1:
            s = src / self.src_fps
            hms = f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}"
            sec = f"{s:.3f}"
        else:            # webcam: chỉ có giờ máy
            hms = sec = ""
        return src, hms, sec, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall))

    def locked(self, t, pid):
        ev = t.crops.get(t.locked)
        if ev is None:
            return
        q, crop, frame_idx, wall, _, ctx = ev
        name = f"t{t.id}_{t.locked}.jpg"
        cv2.imwrite(str(self.dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        src, hms, sec, clock = self._when(frame_idx, wall)
        full = ""
        if ctx is not None:   # cả khung hình (cùng khung với ảnh biển rõ nhất), khoanh biển + ghi biển/ID/thời điểm
            img, (x1, y1, x2, y2) = ctx[0].copy(), (int(v) for v in ctx[1])
            cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
            label = f"{t.locked}" + (f"  ID {pid}" if pid is not None else "") + f"  track {t.id}  " + \
                    (f"video {hms}  " if hms else "") + clock
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            ty = y1 - 12 if y1 - 12 - th > 0 else y2 + th + 12
            tx = max(0, min(x1, img.shape[1] - tw - 8))
            cv2.rectangle(img, (tx, ty - th - 8), (tx + tw + 8, ty + 6), (0, 0, 0), -1)
            cv2.putText(img, label, (tx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
            full = f"t{t.id}_{t.locked}_khung.jpg"
            cv2.imwrite(str(self.dir / full), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        row = dict(su_kien="chot", bien=t.locked, plate_id="" if pid is None else pid, track_id=t.id,
                   thoi_gian_video=hms, giay_video=sec, khung_nguon=src, gio_may=clock,
                   do_tin_cay=f"{t.locked_conf:.3f}", do_net=f"{q:.3f}", anh=name, anh_khung=full,
                   ghi_chu=self.source)
        key = (t.id, t.locked)
        if key in self.index:
            self.rows[self.index[key]] = row     # có ảnh rõ hơn: thay ảnh và dòng cũ
        else:
            self.index[key] = len(self.rows)
            self.rows.append(row)
        t.ev_quality = q
        self._flush()

    def unlocked(self, t, frame_idx, old_text):
        src, hms, sec, clock = self._when(frame_idx, time.time())
        reads = ", ".join(f"{x} ({c:.2f})" for x, c in t.readings)
        self.rows.append(dict(su_kien="mo_khoa", bien=old_text, plate_id="", track_id=t.id, thoi_gian_video=hms,
                              giay_video=sec, khung_nguon=src, gio_may=clock, do_tin_cay="", do_net="", anh="",
                              anh_khung="", ghi_chu=f"doc lai ra: {reads}"))
        self._flush()

    def _flush(self):
        import csv
        with open(self.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


class PlateBook:
    """Xử lý sau mỗi lần đọc OCR, dùng chung cho dòng lệnh và GUI: track vừa CHỐT -> kho biển số + ảnh bằng chứng;
    track vừa MỞ KHOÁ -> ghi sự kiện. Chỉ biển đã chốt mới vào kho / danh sách biển đã chốt."""

    def __init__(self, registry=None, evidence=None):
        self.registry, self.evidence = registry, evidence
        self.confirmed = {}   # plate_id (hoặc "t<track>") -> chuỗi
        self.unlocks = 0
        self.next_vid = 1     # ID hiển thị: chỉ cấp cho track đã đọc ổn định ra biển đúng định dạng VN
        self.rejected = 0     # số track bị loại vì đọc mãi không ra biển VN

    @staticmethod
    def visible(t):
        """Đã có ID hiển thị thì giữ (không nhấp nháy); chưa có thì cần chuỗi biển VN lặp lại đủ số lần."""
        if not PLATE_FILTER["enabled"] or t.locked or t.vid is not None:
            return True
        if t.rejected:
            return False
        recent = [x for x in list(t.history)[-PLATE_FILTER["show_window"]:] if plate_ok(x)]
        return bool(recent) and max(recent.count(x) for x in set(recent)) >= PLATE_FILTER["show_reads"]

    def after_read(self, t, frame_idx):
        if t.rejected and not getattr(t, "_counted_rej", False):
            t._counted_rej = True
            self.rejected += 1
        if t.vid is None and self.visible(t):
            t.vid = self.next_vid if PLATE_FILTER["enabled"] else t.id
            self.next_vid += 1
        if t.unlocked_from is not None:
            self.unlocks += 1
            print(f"[mở khoá] track {t.id}: bỏ {t.unlocked_from}, đọc lại ra {[x for x, _ in t.readings]}")
            if self.evidence is not None:
                self.evidence.unlocked(t, frame_idx, t.unlocked_from)
            t.unlocked_from = None
        if t.just_locked:
            t.just_locked = False
            if self.registry is not None:
                t.plate_id, _, new = self.registry.assign(t.locked)
                t.last_db = time.time()
                if new:
                    print(f"[kho] biển mới ID {t.plate_id}: {t.locked}")
            self.confirmed[t.plate_id if t.plate_id is not None else f"t{t.id}"] = t.locked
            if self.evidence is not None:
                self.evidence.locked(t, t.plate_id)
        elif (t.locked and self.evidence is not None and t.locked in t.crops
              and t.crops[t.locked][0] > t.ev_quality + 0.02):
            self.evidence.locked(t, t.plate_id)     # kiểm tra lại ra ảnh rõ hơn: thay ảnh bằng chứng

    def info(self, t):
        """Dữ liệu vẽ cho một track; biển đã chốt thì cập nhật 'lần cuối thấy' trong kho mỗi 2 giây.
        Track chưa đọc ra biển VN (hoặc đã bị loại) trả về None: không vẽ, không có ID."""
        if not self.visible(t):
            return None
        text, share, support = t.vote()
        pid, seen = None, 0
        if t.locked and self.registry is not None and t.plate_id is not None:
            if time.time() - t.last_db > 2:
                self.registry.touch(t.plate_id)
                t.last_db = time.time()
            pid, seen = t.plate_id, self.registry.info(t.plate_id)[3]
        return (t.box, t.vid if t.vid is not None else t.id, text, share, support, len(t.readings), pid, seen,
                bool(t.locked))


def ocr_due(active, frame_idx, scale, ocr_every, verify_every, min_height):
    """Track cần đọc ở khung này: chưa chốt -> mỗi `ocr_every` khung; đã chốt -> chỉ đọc lại kiểm tra mỗi
    `verify_every` khung (đang nghi ngờ thì đọc lại ở tốc độ thường để xác nhận/mở khoá nhanh)."""
    due = []
    for t in active:
        if t.rejected:
            continue
        every = verify_every if (t.locked and not t.challenge) else ocr_every
        h = (t.box[3] - t.box[1]) / scale   # chiều cao theo khung gốc
        if h >= min_height and (frame_idx - t.last_ocr >= every or not t.readings):
            due.append(t)
    return due


def apply_lock_args(args):
    if hasattr(args, "no_plate_filter"):
        PLATE_FILTER.update(enabled=not args.no_plate_filter, min_aspect=args.min_aspect, max_aspect=args.max_aspect,
                            lock_aspect=args.lock_aspect, reject_after=args.reject_after)
    LOCK.update(min_reads=args.lock_reads, share=args.lock_share, conf=args.lock_conf,
                unlock_reads=args.unlock_reads, window=args.lock_window, hist_share=args.lock_hist_share)


def add_lock_args(ap):
    ap.add_argument("--lock-reads", type=int, default=LOCK["min_reads"], help="chốt khi chuỗi thắng có ít nhất N lần đọc")
    ap.add_argument("--lock-share", type=float, default=LOCK["share"], help="và chiếm ít nhất tỉ lệ phiếu này")
    ap.add_argument("--lock-conf", type=float, default=LOCK["conf"], help="và độ tin cậy TB ít nhất mức này")
    ap.add_argument("--unlock-reads", type=int, default=LOCK["unlock_reads"],
                    help="mở khoá khi N lần đọc rõ liên tiếp ra chuỗi khác biển đã chốt")
    ap.add_argument("--lock-window", type=int, default=LOCK["window"],
                    help="xét thêm N lần đọc gần nhất của track (không bị xoá khi đặt lại phiếu)")
    ap.add_argument("--lock-hist-share", type=float, default=LOCK["hist_share"],
                    help="chuỗi chốt phải chiếm ít nhất tỉ lệ này trong N lần đọc đó (0 = tắt luật này, như cũ)")
    ap.add_argument("--verify-every", type=int, default=10, help="biển đã chốt: đọc lại kiểm tra mỗi N khung")
    ap.add_argument("--evidence", action="store_true",
                    help="BẬT lưu ảnh bằng chứng (ảnh biển + cả khung + bang_chung.csv); bản test mặc định không lưu")
    ap.add_argument("--no-evidence", action="store_true", help=argparse.SUPPRESS)   # giữ cho lệnh cũ, nay là mặc định
    ap.add_argument("--evidence-dir", type=Path, default=EVIDENCE_DIR, help="thư mục gốc lưu ảnh bằng chứng")
    ap.add_argument("--no-ocr-graph", action="store_true", help="tắt CUDA Graph cho OCR (chậm hơn)")
    ap.add_argument("--no-plate-filter", action="store_true",
                    help="tắt bộ lọc nhận nhầm (tỉ lệ hộp + định dạng biển VN), như bản trước")
    ap.add_argument("--min-aspect", type=float, default=PLATE_FILTER["min_aspect"], help="bỏ hộp có rộng/cao nhỏ hơn")
    ap.add_argument("--max-aspect", type=float, default=PLATE_FILTER["max_aspect"], help="bỏ hộp có rộng/cao lớn hơn")
    ap.add_argument("--lock-aspect", type=float, default=PLATE_FILTER["lock_aspect"],
                    help="chỉ chốt khi trung vị rộng/cao các hộp của track từ mức này")
    ap.add_argument("--reject-after", type=int, default=PLATE_FILTER["reject_after"],
                    help="track đọc N lần không ra biển VN thì ẩn và thôi đọc")


def list_db(path):
    db = sqlite3.connect(str(path))
    fmt = lambda t: time.strftime("%d/%m %H:%M:%S", time.localtime(t))
    print(f"{'ID':>3}  {'Biển':<12} {'Lần đầu':<15} {'Lần cuối':<15} Số lần")
    for i, t, f, l, n in db.execute("SELECT id,text,first_seen,last_seen,sightings FROM plates ORDER BY id"):
        print(f"{i:>3}  {t:<12} {fmt(f):<15} {fmt(l):<15} {n}")


# ----------------------------------------------------------------------- OCR
def sharpness(crop_rgb):
    """Hệ số chất lượng 0.25..1 theo độ nét (phương sai Laplacian trên ảnh xám đã đưa về cao 64 px).
    Khung bị nhòe do chuyển động có hệ số thấp nên phiếu bầu nhẹ hơn."""
    g = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
    h, w = g.shape[:2]
    if h < 4 or w < 4:
        return 0.25
    g = cv2.resize(g, (max(8, int(w * 64 / h)), 64))
    v = cv2.Laplacian(g, cv2.CV_64F).var()
    return float(np.clip(v / 150.0, 0.25, 1.0))


class AsyncOCR:
    """Chay OCR o luong rieng. Vong lap chinh (YOLO + theo doi) khong bi chan; moi lan chi xu ly mot lo,
    khi OCR dang ban thi bo qua lo moi (lan sau se doc lai)."""

    def __init__(self, reader):
        self.reader = reader
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue()
        self.busy = False
        self.ms = 0.0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            job = self.jobs.get()
            if job is None:
                break
            frame, ids, boxes = job
            t0 = time.perf_counter()
            try:
                res = self.reader.read(frame, boxes)
            except Exception as e:
                print("[ocr] loi:", e)
                res = []
            self.ms = 0.7 * self.ms + 0.3 * (time.perf_counter() - t0) * 1000
            self.results.put((ids, res))
            self.busy = False

    def submit(self, frame, tracks):
        if self.busy:
            return False
        self.busy = True
        self.jobs.put((frame.copy(), [t.id for t in tracks], [t.box.copy() for t in tracks]))
        return True

    def poll(self):
        out = []
        while True:
            try:
                out.append(self.results.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self.jobs.put(None)


class PlateReader:
    GRAPH_MAX_BATCH = 8   # lô lớn hơn được chia nhỏ

    def __init__(self, run, device, graph=True):
        self.model, self.cfg, self.charset = load_run(run, device)
        self.device = device
        self.amp = device.type == "cuda"
        self.scale = 1.0     # ti le khung nho / khung goc, dat boi vong lap chinh
        # CUDA Graph: giải mã PlateFormer gồm ~10 bước nhỏ, mỗi bước hàng chục kernel -> thời gian nằm ở chi phí
        # gọi kernel từ Python (~35 ms/lô), không phải ở tính toán. Ghi cả lượt đọc thành 1 graph cho mỗi cỡ lô rồi
        # phát lại (~5 ms/lô); đã kiểm tra cho ra đúng các token như đường thường.
        self.graph = (bool(graph) and device.type == "cuda" and self.cfg["model"] != "crnn"
                      and hasattr(self.model, "layers") and hasattr(self.model.layers[0], "step"))
        self._graphs = {}
        self.last_crops = []   # [(độ nét, ảnh cắt BGR)] của lần đọc gần nhất, để lưu ảnh bằng chứng

    @torch.no_grad()
    def _greedy_nosync(self, x):
        """Như PlateFormer.greedy_cached nhưng luôn chạy đủ max_len+1 bước (không hỏi GPU 'xong chưa' ở mỗi bước),
        để ghi được thành CUDA Graph. Token sau EOS bị bỏ khi giải mã nên kết quả không đổi."""
        import math
        from ocr_models import sine_pos_1d
        m = self.model
        memory = m.encode(x)
        B = x.size(0)
        ckv = [layer.cross_kv(memory) for layer in m.layers]
        caches = [None] * len(m.layers)
        pe = sine_pos_1d(m.d, m.max_len + 1, x.device)
        tok = torch.full((B,), 1, dtype=torch.long, device=x.device)
        toks, probs = [], []
        for t in range(m.max_len + 1):
            h = (m.embed(tok) * math.sqrt(m.d) + pe[t]).unsqueeze(1)
            for i, layer in enumerate(m.layers):
                h, caches[i] = layer.step(h, caches[i], ckv[i])
            p = m.head(m.norm(h[:, 0])).float().softmax(-1)
            conf, tok = p.max(-1)
            toks.append(tok)
            probs.append(conf)
        return torch.stack(toks, 1), torch.stack(probs, 1)

    def _graph_run(self, x):
        B = x.size(0)
        if B not in self._graphs:
            sx = x.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):   # khởi động trước khi ghi
                    with torch.autocast("cuda", enabled=self.amp, cache_enabled=False):
                        self._greedy_nosync(sx)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                with torch.autocast("cuda", enabled=self.amp, cache_enabled=False):
                    out = self._greedy_nosync(sx)
            self._graphs[B] = (g, sx, out)
        g, sx, out = self._graphs[B]
        sx.copy_(x)
        g.replay()
        return out[0].clone(), out[1].clone()

    def _predict(self, x):
        if self.graph:
            try:
                toks, probs = [], []
                for chunk in x.split(self.GRAPH_MAX_BATCH):
                    a, b = self._graph_run(chunk)
                    toks.append(a)
                    probs.append(b)
                texts, confs = [], []
                for t, p in zip(torch.cat(toks).cpu().tolist(), torch.cat(probs).cpu().tolist()):
                    texts.append(self.charset.decode_attn(t))
                    n = t.index(2) + 1 if 2 in t else len(t)        # giống predict_batch: tính cả xác suất EOS
                    confs.append(min(p[:n]))
                return texts, confs
            except Exception as e:
                print("[ocr] CUDA Graph lỗi, dùng đường thường:", type(e).__name__, e)
                self.graph = False
                self._graphs.clear()
        with torch.autocast(self.device.type, enabled=self.amp):
            texts, confs, _ = predict_batch(self.model, self.cfg["model"], self.charset, x)
        return texts, confs

    @torch.no_grad()
    def read(self, frame_bgr, boxes, scale=None):
        """Đọc một lô biển; trả về list (chuỗi, độ tin cậy). `boxes` ở toạ độ khung nhỏ, `scale` = nhỏ / gốc;
        biển được cắt từ khung GỐC nên OCR giữ nguyên độ nét kể cả với video 4K."""
        if not boxes:
            self.last_crops = []
            return []
        sc = self.scale if scale is None else scale
        xs, quality, crops = [], [], []
        for b in boxes:
            bo = tuple(float(v) / sc for v in b)   # hộp theo khung gốc
            # .copy(): ảnh cắt có thể được giữ làm bằng chứng, không giữ cả khung gốc trong bộ nhớ
            crop_bgr = np.array(crop_box(frame_bgr, bo, BASE_MARGIN), copy=True)
            crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            quality.append(sharpness(crop))
            crops.append((crop_bgr, bo))
            xs.append(to_tensor(prepare_input(crop, self.cfg["input_mode"], self.cfg["height"], self.cfg["width"])))
        x = normalize(torch.stack(xs).to(self.device))
        texts, confs = self._predict(x)
        self.last_crops = [(q, c, bo) for q, (c, bo) in zip(quality, crops)]   # (độ nét, ảnh cắt, hộp khung gốc)
        return [(t, float(c) * q) for t, c, q in zip(texts, confs, quality)]


# ------------------------------------------------------------------- hiển thị
def draw(frame, tracks_info, fps, timings, device_name):
    for item in tracks_info:
        if item is None:      # track bị bộ lọc ẩn
            continue
        box, tid, text, share, support, n, pid, seen = item[:8]
        locked = item[8] if len(item) > 8 else (support >= 3 and share >= 0.6)
        x1, y1, x2, y2 = (int(v) for v in box)
        color = (0, 200, 0) if locked else (0, 200, 255)   # xanh: đã chốt; cam: đang đọc (chưa chắc)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{text}" if text else "..."
        if pid is not None:
            tag = f"ID {pid} {label} x{seen}"
        elif locked:
            tag = f"t{tid} {label}"
        else:
            tag = f"t{tid} {label}?  {share * 100:.0f}% ({support}/{n})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(th + 6, y1 - 6)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), (0, 0, 0), -1)
        cv2.putText(frame, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    info = f"FPS {fps:4.1f} | YOLO {timings['det']:.0f} ms | OCR {timings['ocr']:.0f} ms | {device_name}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(frame, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


class LatestFrame:
    """Đọc webcam ở luồng riêng và chỉ giữ khung hình mới nhất, để độ trễ không dồn lại."""

    def __init__(self, cap):
        import threading
        self.cap, self.frame, self.ok, self.stop = cap, None, True, False
        self.lock = threading.Lock()
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def loop(self):
        while not self.stop:
            ok, f = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, f
            if not ok:
                break

    def read(self):
        while True:
            with self.lock:
                f, ok = self.frame, self.ok
            if not ok:
                return False, None
            if f is not None:
                with self.lock:
                    self.frame = None
                return True, f
            time.sleep(0.001)


def fit_width(frame, width):
    """Thu nhỏ khung về bề rộng `width` (giữ tỉ lệ) để chạy YOLO, vẽ và lưu nhanh. Trả về (khung_nhỏ, tỉ_lệ)."""
    h, w = frame.shape[:2]
    if width <= 0 or w <= width:
        return frame, 1.0
    s = width / w
    return cv2.resize(frame, (width, max(2, int(round(h * s)))), interpolation=cv2.INTER_LINEAR), s


class PrefetchReader:
    """Giải mã video ở luồng riêng, đọc trước vài khung để giải mã chồng lên phần xử lý.
    skip=N: chỉ trả về 1 trên N khung; các khung bị bỏ dùng cap.grab() (không chuyển màu/sao chép) nên rẻ hơn."""

    def __init__(self, cap, size=6, skip=1):
        import queue
        import threading
        self._queue = queue
        self.skip = max(1, int(skip))
        self.cap, self.q, self._stop = cap, queue.Queue(maxsize=size), False
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while not self._stop:
            ok, f = self.cap.read()
            while not self._stop:
                try:
                    self.q.put((ok, f), timeout=0.1)
                    break
                except self._queue.Full:
                    pass
            if not ok:
                break
            for _ in range(self.skip - 1):
                if self._stop or not self.cap.grab():
                    break

    @property
    def stop(self):
        return self._stop

    @stop.setter
    def stop(self, v):
        self._stop = v
        if v and self.t.is_alive():
            self.t.join(timeout=3)

    def read(self):
        while True:
            try:
                return self.q.get(timeout=0.5)
            except self._queue.Empty:
                if not self.t.is_alive():
                    return False, None


def open_video(path, hw=True):
    """Mở video; thử giải mã bằng GPU (D3D11/NVDEC qua FFmpeg của OpenCV), không được thì dùng CPU."""
    if hw:
        try:
            params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
            if cap.isOpened():
                ok, f = cap.read()
                cap.release()
                if ok and f is not None:
                    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
                    mode = cap.get(cv2.CAP_PROP_HW_ACCELERATION)
                    print("[video] giải mã GPU" if mode and mode != cv2.VIDEO_ACCELERATION_NONE else "[video] giải mã CPU (GPU không khả dụng)")
                    return cap
            cap.release()
        except Exception as e:
            print("[video] giải mã GPU lỗi, dùng CPU:", e)
    print("[video] giải mã CPU")
    return cv2.VideoCapture(str(path))


def open_source(args):
    if args.video:
        return open_video(args.video, not getattr(args, "no_hw", False)), False
    backends = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    cap = cv2.VideoCapture(args.camera, backends[args.backend])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, True


def run(args, detector=None, reader=None, registry=None):
    device = torch.device(args.device)
    detector = detector or YoloDetector(args.yolo, args.imgsz, min(args.conf_low, args.conf),
                                        det_imgsz=args.det_imgsz, on_small=args.det_on_small,
                                        min_box_h=args.min_box_h, max_box_frac=args.max_box_frac,
                                        half=not getattr(args, "no_half", False),
                                        gpu_pre=not getattr(args, "no_gpu_pre", False))
    if device.type != "cuda":
        print("[CẢNH BÁO]", CPU_WARNING)
    print(f"[yolo] {getattr(detector, 'weights', args.yolo)} | {'khung nhỏ imgsz ' + str(args.imgsz) if args.det_on_small else 'khung gốc imgsz ' + str(args.det_imgsz)}"
          f" | {'FP16' if getattr(detector, 'half', False) else 'FP32'}")
    reader = reader or PlateReader(args.ocr_run, device, graph=not getattr(args, "no_ocr_graph", False))
    if hasattr(args, "lock_reads"):
        apply_lock_args(args)
    print(f"[chốt] ≥{LOCK['min_reads']} lần đọc, ≥{LOCK['share'] * 100:.0f}% phiếu, tin cậy TB ≥{LOCK['conf']}, "
          f"đúng định dạng VN | kiểm tra lại mỗi {getattr(args, 'verify_every', 10)} khung | "
          f"mở khoá sau {LOCK['unlock_reads']} lần đọc rõ khác | OCR {'CUDA Graph' if reader.graph else 'thường'}")
    tracker = Tracker(history=args.history, conf_high=args.conf, max_missed=args.max_missed)
    if registry is None and not args.no_db:
        registry = PlateRegistry(args.db, args.fuzzy, args.revisit_gap)
    # mặc định đọc OCR đồng bộ: đo trên RTX 4050 cho thấy luồng riêng làm cả YOLO lẫn OCR chậm hơn (tranh GIL/GPU)
    aio = AsyncOCR(reader) if (args.async_ocr and not args.sync_ocr) else None
    cap, live = open_source(args)
    if not cap.isOpened():
        raise SystemExit("Không mở được nguồn video. Thử --camera 1, --backend msmf, hoặc kiểm tra quyền camera của Windows.")
    # webcam đã chỉ giữ khung mới nhất nên không bỏ khung; video file: xét 1 trên `skip` khung
    skip = 1 if live else max(1, getattr(args, "skip", 1) or 1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) if not live else 0.0
    src = LatestFrame(cap) if live else PrefetchReader(cap, skip=skip)
    if skip > 1:
        print(f"[video] xét 1 trên {skip} khung (nguồn {src_fps:.0f} FPS -> {src_fps / skip:.0f} khung/giây video)")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    writer = None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fps, last, frame_idx = 0.0, time.perf_counter(), 0   # frame_idx đếm khung ĐÃ XỬ LÝ
    timings = {"det": 0.0, "ocr": 0.0}
    tot_det = tot_ocr = 0.0
    t_start = None
    evidence = None
    if getattr(args, "evidence", False) and not getattr(args, "no_evidence", False):   # mặc định tắt (bản test)
        stem = Path(args.video).stem if args.video else "webcam"
        evidence = EvidenceWriter(getattr(args, "evidence_dir", EVIDENCE_DIR),
                                  f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}", src_fps, skip,
                                  source=args.video or f"camera {args.camera}")
        print("[bằng chứng] ảnh + bang_chung.csv lưu ở", evidence.dir)
    book = PlateBook(registry, evidence)
    n_reads, many = 0, [0, 0.0, 0.0]   # số lượt đọc; khung có ≥3 biển: (số khung, tổng giây, tổng OCR ms)
    while True:
        ok, frame = src.read()
        if not ok or frame is None:
            break
        t0 = time.perf_counter()
        small, scale = fit_width(frame, args.view_width)
        reader.scale = scale
        dets = detector.detect_scaled(frame, small, scale)
        t1 = time.perf_counter()
        active = tracker.update(dets, frame_idx)
        due = ocr_due(active, frame_idx, scale, args.ocr_every, getattr(args, "verify_every", 10), args.min_height)
        if aio is None:
            if due:
                outs = reader.read(frame, [t.box for t in due])
                wall = time.time()
                ctx_frame = frame if book.evidence is not None else None
                for t, (text, conf), (q, crop, bo) in zip(due, outs, reader.last_crops):
                    t.add(text, conf, evidence=(q, crop, frame_idx, wall, ctx_frame, bo))
                    t.last_ocr = frame_idx
                    book.after_read(t, frame_idx)
        else:
            by_id = {t.id: t for t in tracker.tracks}
            for ids, res in aio.poll():
                for tid, (text, conf) in zip(ids, res):
                    if tid in by_id:
                        by_id[tid].add(text, conf)
                        book.after_read(by_id[tid], frame_idx)
            if due and aio.submit(frame, due):
                for t in due:
                    t.last_ocr = frame_idx
        n_reads += len(due)
        if len(active) >= 3:
            many[0] += 1
            many[1] += time.perf_counter() - t0
            many[2] += (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        if t_start is None:
            t_start = t0
        tot_det += (t1 - t0) * 1000
        tot_ocr += (t2 - t1) * 1000
        timings["det"] = 0.8 * timings["det"] + 0.2 * (t1 - t0) * 1000
        if aio is None:
            timings["ocr"] = 0.8 * timings["ocr"] + 0.2 * (t2 - t1) * 1000 if due else timings["ocr"] * 0.95
        else:
            timings["ocr"] = aio.ms
        info = [book.info(t) for t in active]
        now = time.perf_counter()
        inst = 1.0 / max(now - last, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        last = now
        draw(small, info, fps, timings, device_name)
        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                h_, w_ = small.shape[:2]
                out_fps = src_fps / skip if src_fps and src_fps > 1 else 20
                writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w_, h_))
            writer.write(small)
        if not args.no_show:
            cv2.imshow("Nhan dang bien so", small)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                p = OUT_DIR / f"frame_{int(time.time())}.jpg"
                cv2.imwrite(str(p), small)
                print("Đã lưu", p)
        frame_idx += 1
        if args.max_frames and frame_idx * skip >= args.max_frames:   # --max-frames tính theo khung NGUỒN
            break
    src.stop = True
    cap.release()
    if writer:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()
    seen = book.confirmed
    if aio is not None:
        aio.close()
    if registry is not None:
        registry.close()
    if frame_idx:
        wall = time.perf_counter() - (t_start or time.perf_counter())
        avg = frame_idx / wall if wall > 0 else 0.0
        print(f"[tổng kết] xử lý {frame_idx} khung (≈{frame_idx * skip} khung nguồn, skip {skip}) | "
              f"FPS xử lý TB {avg:.1f} (≈{avg * skip:.1f} khung nguồn/giây) | "
              f"YOLO TB {tot_det / frame_idx:.1f} ms | OCR TB {tot_ocr / frame_idx:.1f} ms/khung")
        if many[0]:
            print(f"[tổng kết] khung có ≥3 biển: {many[0]} khung | FPS {many[0] / many[1]:.1f} | "
                  f"OCR TB {many[2] / many[0]:.1f} ms/khung")
        print(f"[lọc] {'BẬT' if PLATE_FILTER['enabled'] else 'TẮT'} | track tạo {tracker.next_id - 1} | track hiện "
              f"(có ID) {book.next_vid - 1 if PLATE_FILTER['enabled'] else tracker.next_id - 1} | track bị loại vì không "
              f"ra biển VN {book.rejected} | hộp bị bỏ vì tỉ lệ {getattr(detector, 'n_aspect_rej', 0)}")
        print(f"[tổng kết] lượt đọc OCR {n_reads} | biển đã chốt {len(book.confirmed)} | mở khoá {book.unlocks} lần"
              + (f" | ảnh bằng chứng: {book.evidence.dir}" if book.evidence is not None else ""))
    print(f"Xong {frame_idx} khung hình, FPS cuối {fps:.1f}. Biển đã chốt: {seen}")
    return fps, seen


def main():
    relaunch_in_venv(__file__)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", type=Path, default=None,
                    help="trọng số YOLO phát hiện biển (mặc định LiteALPR, AGPL-3.0; xem src/README_DEMO.md): "
                         "dùng engine TensorRT .engine nếu có, không thì .pt")
    ap.add_argument("--db", type=Path, default=OUT_DIR / "plates.db", help="file SQLite lưu biển đã thấy")
    ap.add_argument("--no-db", action="store_true", help="không dùng kho biển số")
    ap.add_argument("--revisit-gap", type=float, default=30.0, help="số giây vắng mặt tối thiểu để tính là lần thấy mới")
    ap.add_argument("--sync-ocr", action="store_true", help="đọc OCR ngay trong vòng lặp chính (mặc định)")
    ap.add_argument("--async-ocr", action="store_true", help="thử nghiệm: OCR ở luồng riêng")
    ap.add_argument("--fuzzy", type=int, default=0,
                    help="cho phép lệch tối đa N ký tự khi khớp biển đã lưu (mặc định 0 = chỉ khớp chính xác, an toàn cho "
                         "phạt nguội: hai biển khác 1 ký tự là hai xe khác nhau; 1 = gộp như trước)")
    ap.add_argument("--list-db", action="store_true", help="in danh sách biển đã lưu rồi thoát")
    ap.add_argument("--ocr-run", type=Path, default=PROJECT_ROOT / "results" / "ocr" / "A7_glare_ft")   # truoc: A6_plateformer_60ep
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["dshow", "msmf", "any"], default="dshow")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--view-width", type=int, default=1280, help="thu nhỏ khung về bề rộng này để chạy YOLO, vẽ và lưu (0 = giữ nguyên); OCR vẫn cắt từ khung gốc")
    ap.add_argument("--det-imgsz", type=int, default=1920, help="imgsz khi YOLO chạy trên khung gốc")
    ap.add_argument("--det-on-small", action="store_true", help="kiểu cũ: YOLO chạy trên khung đã thu nhỏ với --imgsz")
    ap.add_argument("--min-box-h", type=float, default=20, help="bỏ hộp thấp hơn N px (theo khung gốc)")
    ap.add_argument("--max-box-frac", type=float, default=0.2, help="bỏ hộp cao hơn tỉ lệ này của chiều cao khung")
    ap.add_argument("--no-hw", action="store_true", help="không dùng giải mã GPU cho video")
    ap.add_argument("--no-half", action="store_true", help="tắt FP16 cho YOLO (mặc định bật FP16 khi chạy GPU)")
    ap.add_argument("--no-gpu-pre", action="store_true",
                    help="tắt tiền xử lý trên GPU, dùng letterbox CPU của ultralytics như cũ")
    ap.add_argument("--skip", type=int, default=1,
                    help="video file: chỉ xét 1 trên N khung (1 = mọi khung); không áp dụng cho webcam")
    ap.add_argument("--conf", type=float, default=0.35, help="ngưỡng tin cậy cao: được tạo track mới")
    ap.add_argument("--conf-low", type=float, default=0.15, help="ngưỡng thấp: chỉ dùng để nối lại track đang có")
    ap.add_argument("--max-missed", type=int, default=30, help="giữ track mất dấu tối đa N khung")
    ap.add_argument("--ocr-every", type=int, default=2, help="biển chưa chốt: đọc mỗi N khung hình")
    add_lock_args(ap)
    ap.add_argument("--min-height", type=int, default=20, help="bỏ qua OCR với biển cao dưới N điểm ảnh (theo khung gốc)")
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.list_db:
        return list_db(args.db)
    if args.yolo is None:
        args.yolo = default_yolo(args.det_imgsz, args.det_on_small, args.device)
    if not args.yolo:
        ap.error("cần --yolo")
    run(args)


if __name__ == "__main__":
    main()
