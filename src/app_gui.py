"""Giao diện demo nhận dạng biển số: tải video lên hoặc chuyển sang webcam.

  .venv\\Scripts\\python src\\app_gui.py

- Nút "Mở video..." chọn file video (mp4, avi, mov, mkv...) để nhận dạng; nút "Webcam" dùng camera laptop; nút "Dừng" kết thúc.
- Khung bên trái là video kết quả (khung biển, ID cố định, biển số, FPS); bảng bên phải là kho biển số đã gặp
  (ID, biển, lần đầu, lần cuối, số lần). Video và webcam dùng hai kho riêng (video_plates.db, plates.db trong results/demo).
- Dùng lại đúng pipeline của demo_webcam.py: YOLO -> theo dõi -> OCR A6 -> bỏ phiếu -> chốt biển -> kho biển số.
- Chỉ dùng thư viện có sẵn (tkinter, OpenCV, torch), không cần cài thêm.
"""

import argparse
import queue
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import demo_webcam as dw
from ocr_common import PROJECT_ROOT

OUT = PROJECT_ROOT / "results" / "demo"
DEFAULT_YOLO = dw.LITEALPR_WEIGHTS   # LiteALPR (AGPL-3.0), xem src/README_DEMO.md
YOLO_CHOICES = {"LiteALPR": dw.LITEALPR_WEIGHTS, "vn-lp-y26": dw.Y26_WEIGHTS, "YOLO của Liêm": dw.OWN_WEIGHTS}
if dw.trt_usable():   # engine TensorRT (nhanh hơn): chỉ hiện khi có file, có CUDA và import được tensorrt
    YOLO_CHOICES = {"LiteALPR TensorRT": dw.LITEALPR_ENGINE, **YOLO_CHOICES}
DEFAULT_OCR = PROJECT_ROOT / "results" / "ocr" / "A7_glare_ft"   # truoc: A6_plateformer_60ep (ban chua huan luyen chong loa)
DB_WEBCAM = OUT / "plates.db"
DB_VIDEO = OUT / "video_plates.db"


class Pipeline:
    """Xử lý từng khung hình: YOLO -> theo dõi -> OCR -> bỏ phiếu -> kho biển số. Không phụ thuộc giao diện."""

    def __init__(self, yolo=DEFAULT_YOLO, ocr_run=DEFAULT_OCR, device=None, conf=0.35, conf_low=0.15, imgsz=640,
                 ocr_every=2, min_height=20, history=12, max_missed=30, fuzzy=0, view_width=1280, det_imgsz=1920,
                 det_on_small=False, min_box_h=20, max_box_frac=0.2, detector=None, reader=None, half=True,
                 gpu_pre=True, verify_every=10, evidence=False, ocr_graph=True):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = detector or dw.YoloDetector(yolo, imgsz, min(conf_low, conf), det_imgsz=det_imgsz,
                                                    on_small=det_on_small, min_box_h=min_box_h, max_box_frac=max_box_frac,
                                                    half=half and device != "cpu", gpu_pre=gpu_pre)
        self.reader = reader or dw.PlateReader(ocr_run, torch.device(device), graph=ocr_graph)
        self.verify_every, self.use_evidence = verify_every, evidence
        self.book = None
        self.device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        notes = [getattr(self.detector, "note", "")] + ([dw.CPU_WARNING] if device != "cuda" else [])
        self.note = " | ".join(n for n in notes if n)   # hiện trên thanh trạng thái
        self.conf, self.ocr_every, self.min_height = conf, ocr_every, min_height
        self.history, self.max_missed, self.fuzzy = history, max_missed, fuzzy
        self.view_width = view_width   # YOLO, ve va luu o be rong nay; OCR cat bien tu khung goc
        self.tracker = self.registry = None

    def start(self, db_path, source="", src_fps=0.0, skip=1):
        self.tracker = dw.Tracker(history=self.history, conf_high=self.conf, max_missed=self.max_missed)
        self.registry = dw.PlateRegistry(db_path, self.fuzzy)
        self.frame_idx = 0
        self.fps, self.last = 0.0, time.perf_counter()
        self.timings = {"det": 0.0, "ocr": 0.0}
        evidence = None
        if self.use_evidence:
            stem = Path(source).stem if source and not str(source).startswith("camera") else "webcam"
            evidence = dw.EvidenceWriter(dw.EVIDENCE_DIR, f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}", src_fps, skip,
                                         source=source)
        self.book = dw.PlateBook(self.registry, evidence)
        self.confirmed = self.book.confirmed   # chỉ biển đã chốt

    def reset_tracks(self):
        """Sau khi tua hoặc xoá kho: bỏ mọi track/phiếu/khoá đang có để biển không bị mang sang đoạn khác."""
        self.tracker = dw.Tracker(history=self.history, conf_high=self.conf, max_missed=self.max_missed)

    def clear_plates(self, backup_dir):
        """Sao lưu rồi xoá kho biển số đang mở (gọi trong luồng xử lý, giữa hai khung). Trả về (file sao lưu, số biển)."""
        reg = self.registry
        bk = reg.backup(Path(backup_dir) / f"{Path(reg_path(reg)).stem}_{time.strftime('%Y%m%d_%H%M%S')}.db")
        n = reg.clear()
        self.reset_tracks()
        if self.book is not None:
            self.book.confirmed.clear()
        return bk, n

    @property
    def evidence_dir(self):
        ev = self.book.evidence if self.book is not None else None
        return ev.dir if ev is not None else None

    def stop(self):
        if self.registry is not None:
            self.registry.close()
            self.registry = None

    def process(self, frame):
        t0 = time.perf_counter()
        small, scale = dw.fit_width(frame, self.view_width)
        self.reader.scale = scale
        dets = self.detector.detect_scaled(frame, small, scale)
        t1 = time.perf_counter()
        active = self.tracker.update(dets, self.frame_idx)
        # chưa chốt: đọc mỗi ocr_every khung; đã chốt: chỉ đọc lại kiểm tra mỗi verify_every khung
        due = dw.ocr_due(active, self.frame_idx, scale, self.ocr_every, self.verify_every, self.min_height)
        if due:
            outs = self.reader.read(frame, [t.box for t in due])
            wall = time.time()
            ctx_frame = frame if self.book.evidence is not None else None   # cả khung cho ảnh bằng chứng
            for t, (text, conf), (q, crop, bo) in zip(due, outs, self.reader.last_crops):
                t.add(text, conf, evidence=(q, crop, self.frame_idx, wall, ctx_frame, bo))
                t.last_ocr = self.frame_idx
                self.book.after_read(t, self.frame_idx)
        t2 = time.perf_counter()
        self.timings["det"] = 0.8 * self.timings["det"] + 0.2 * (t1 - t0) * 1000
        self.timings["ocr"] = 0.8 * self.timings["ocr"] + 0.2 * (t2 - t1) * 1000 if due else self.timings["ocr"] * 0.95
        info = [self.book.info(t) for t in active]
        now = time.perf_counter()
        inst = 1.0 / max(now - self.last, 1e-6)
        self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self.last = now
        dw.draw(small, info, self.fps, self.timings, self.device_name)
        self.frame_idx += 1
        return small


class Session(threading.Thread):
    """Một lần chạy (video hoặc webcam) ở luồng riêng; giao diện chỉ lấy khung hình mới nhất."""

    def __init__(self, get_pipeline, kind, video=None, camera=0, backend="msmf", save=None, max_frames=0, skip=1):
        super().__init__(daemon=True)
        self.get_pipeline, self.kind, self.video = get_pipeline, kind, video
        self.skip = max(1, int(skip or 1)) if kind == "video" else 1   # webcam: không bỏ khung
        self.camera, self.backend, self.save, self.max_frames = camera, backend, save, max_frames
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.status, self.error = "Đang tải mô hình...", None
        self.done = False
        self.frames = 0
        self.confirmed = {}
        self.db_path = DB_VIDEO if kind == "video" else DB_WEBCAM
        self.fps = 0.0
        self.evidence_dir = None
        # điều khiển từ giao diện: yêu cầu được xếp hàng và luồng xử lý thực hiện giữa hai khung (không tranh chấp)
        self.paused = threading.Event()
        self.requests = queue.Queue()
        self.pos = 0            # khung nguồn vừa xử lý (video)
        self.total = 0          # tổng số khung của video
        self.src_fps = 0.0
        self.message = ""       # kết quả của yêu cầu gần nhất (vd. đã xoá kho)

    # ---- điều khiển (gọi từ luồng giao diện)
    def toggle_pause(self):
        if self.paused.is_set():
            self.paused.clear()
        else:
            self.paused.set()
        return self.paused.is_set()

    def seek_to(self, seconds):
        if self.kind == "video":
            self.requests.put(("seek", float(seconds)))

    def seek_by(self, delta):
        if self.kind == "video" and self.src_fps > 1:
            self.seek_to(max(0.0, self.pos / self.src_fps + delta))

    def request_clear(self):
        self.requests.put(("clear",))

    @property
    def position(self):
        """(giây hiện tại, tổng số giây) của video, hoặc None với webcam."""
        if self.kind != "video" or self.src_fps <= 1:
            return None
        return max(self.pos, 0) / self.src_fps, self.total / self.src_fps

    def run(self):
        pipe = writer = cap = src = None
        live = False
        try:
            pipe = self.get_pipeline()
            args = SimpleNamespace(video=self.video if self.kind == "video" else None, camera=self.camera,
                                   backend=self.backend, width=1280, height=720)
            cap, live = dw.open_source(args)
            if not cap.isOpened():
                raise RuntimeError("Không mở được " + ("file video" if self.kind == "video" else "webcam (thử đổi backend hoặc chỉ số camera)"))
            skip = 1 if live else self.skip
            src_fps = 0.0 if live else cap.get(cv2.CAP_PROP_FPS)
            src = dw.LatestFrame(cap) if live else dw.PrefetchReader(cap, skip=skip)
            pipe.start(self.db_path, source=str(self.video) if self.kind == "video" else f"camera {self.camera}",
                       src_fps=src_fps, skip=skip)
            self.evidence_dir = pipe.evidence_dir
            self.src_fps = src_fps
            self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not live else 0
            self.pos = -skip
            self.status = "Đang chạy"
            while not self.stop_flag.is_set():
                step = False   # vừa tua: xử lý 1 khung để hiện ảnh mới kể cả khi đang tạm dừng
                while True:
                    try:
                        req = self.requests.get_nowait()
                    except queue.Empty:
                        break
                    if req[0] == "seek" and not live and src_fps > 1:
                        target = int(round(req[1] * src_fps))
                        target = max(0, min(target, max(self.total - 1, 0)))
                        src.stop = True                    # dừng luồng đọc trước, rồi mới nhảy
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        src = dw.PrefetchReader(cap, skip=skip)
                        self.pos = target - skip
                        pipe.reset_tracks()                # không mang track/phiếu sang đoạn khác
                        step = True
                    elif req[0] == "clear":
                        bk, n = pipe.clear_plates(OUT / "backup")
                        self.message = f"Đã xoá {n} biển (bản sao lưu: {bk})"
                        print("[kho]", self.message)
                if self.paused.is_set() and not step:
                    pipe.last = time.perf_counter()        # không tính thời gian dừng vào FPS
                    time.sleep(0.03)
                    continue
                ok, frame = src.read()
                if not ok or frame is None:
                    break
                self.pos += skip
                out = pipe.process(frame)
                if self.save:
                    if writer is None:
                        Path(self.save).parent.mkdir(parents=True, exist_ok=True)
                        h, w = out.shape[:2]
                        out_fps = src_fps / skip if src_fps and src_fps > 1 else 20
                        writer = cv2.VideoWriter(str(self.save), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                    writer.write(out)
                self.frames += 1
                self.fps = pipe.fps
                with self.lock:
                    self.latest = out
                if self.max_frames and self.frames >= self.max_frames:
                    break
            self.status = "Đã dừng" if self.stop_flag.is_set() else "Đã xử lý xong"
        except Exception as e:  # hiển thị lỗi lên giao diện thay vì chết im lặng
            self.error = f"{type(e).__name__}: {e}"
            self.status = "Lỗi"
        finally:
            if src is not None:
                src.stop = True
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if pipe is not None:
                self.confirmed = dict(getattr(pipe, "confirmed", {}))
                pipe.stop()
            self.done = True

    def take_frame(self):
        with self.lock:
            f, self.latest = self.latest, None
        return f

    def stop(self):
        self.stop_flag.set()


def reg_path(reg):
    """Đường dẫn file của một PlateRegistry đang mở."""
    return reg.db.execute("PRAGMA database_list").fetchone()[2]


def clear_db_file(db_path, backup_dir):
    """Xoá kho khi không có lượt chạy nào đang mở nó: sao lưu file rồi xoá bảng plates/alias. Trả về (sao lưu, số biển)."""
    p = Path(db_path)
    if not p.exists():
        return None, 0
    reg = dw.PlateRegistry(p)
    try:
        bk = reg.backup(Path(backup_dir) / f"{p.stem}_{time.strftime('%Y%m%d_%H%M%S')}.db")
        n = reg.clear()
    finally:
        reg.close()
    return bk, n


def read_plates(db_path):
    p = Path(db_path)
    if not p.exists():
        return []
    try:
        con = sqlite3.connect(str(p), timeout=1)
        rows = con.execute("SELECT id,text,first_seen,last_seen,sightings FROM plates ORDER BY id").fetchall()
        con.close()
        return rows
    except sqlite3.Error:
        return []


def to_ppm(frame_bgr, max_w, max_h):
    h, w = frame_bgr.shape[:2]
    s = min(max_w / w, max_h / h, 1.0) if max_w > 10 and max_h > 10 else 1.0
    if s < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (max(2, int(w * s)), max(2, int(h * s))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    hh, ww = rgb.shape[:2]
    return b"P6 %d %d 255\n" % (ww, hh) + rgb.tobytes()


def main():
    dw.relaunch_in_venv(__file__)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", type=Path, default=None,
                    help="mặc định: engine TensorRT LiteALPR nếu có và dùng được, không thì LiteALPR .pt")
    ap.add_argument("--det-imgsz", type=int, default=1920, help="imgsz khi YOLO chạy trên khung gốc")
    ap.add_argument("--det-on-small", action="store_true", help="kiểu cũ: YOLO trên khung thu nhỏ, imgsz 640")
    ap.add_argument("--ocr-run", type=Path, default=DEFAULT_OCR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-half", action="store_true", help="tắt FP16 cho YOLO (mặc định bật FP16 khi chạy GPU)")
    ap.add_argument("--no-gpu-pre", action="store_true",
                    help="tắt tiền xử lý trên GPU, dùng letterbox CPU của ultralytics như cũ")
    ap.add_argument("--skip", type=int, default=1,
                    help="video file: chỉ xét 1 trên N khung (1 = mọi khung); không áp dụng cho webcam")
    ap.add_argument("--fuzzy", type=int, default=0,
                    help="lệch tối đa N ký tự vẫn coi là cùng biển trong kho (0 = chỉ khớp chính xác; 1 = gộp như trước)")
    dw.add_lock_args(ap)   # --lock-reads, --lock-share, --lock-conf, --unlock-reads, --verify-every, bằng chứng, OCR graph
    ap.add_argument("--selftest", type=Path, help="tự mở giao diện, chạy thử trên video này vài chục khung rồi thoát")
    ap.add_argument("--selftest-frames", type=int, default=40)
    ap.add_argument("--selftest-actions", action="store_true", help=argparse.SUPPRESS)   # thử tạm dừng/tua/xoá kho
    args = ap.parse_args()
    if args.yolo is None:
        args.yolo = dw.default_yolo(args.det_imgsz, args.det_on_small, args.device)
    dw.apply_lock_args(args)
    dw.EVIDENCE_DIR = Path(args.evidence_dir)
    lock_kw = dict(verify_every=args.verify_every, evidence=args.evidence and not args.no_evidence,
                   ocr_graph=not args.no_ocr_graph,
                   fuzzy=args.fuzzy)

    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("Nhận dạng biển số xe")
    root.geometry("1280x720")
    state = {"pipeline": None, "session": None, "db": DB_WEBCAM, "photo": None, "last_table": 0.0, "yolo": None}
    plock = threading.Lock()

    def get_pipeline():
        with plock:
            want = YOLO_CHOICES.get(yolo_box.get(), args.yolo)
            if state["pipeline"] is not None and state["yolo"] != want:
                old = state["pipeline"]   # đổi trọng số: giữ OCR đã nạp, chỉ nạp lại YOLO
                state["pipeline"] = Pipeline(want, args.ocr_run, args.device, det_imgsz=args.det_imgsz,
                                             det_on_small=args.det_on_small, reader=old.reader,
                                             half=not args.no_half, gpu_pre=not args.no_gpu_pre, **lock_kw)
                state["yolo"] = want
            if state["pipeline"] is None:
                state["pipeline"] = Pipeline(want, args.ocr_run, args.device, det_imgsz=args.det_imgsz,
                                             det_on_small=args.det_on_small, half=not args.no_half,
                                             gpu_pre=not args.no_gpu_pre, **lock_kw)
                state["yolo"] = want
            return state["pipeline"]

    top = ttk.Frame(root, padding=6)
    top.pack(side="top", fill="x")
    ttk.Button(top, text="Mở video...", command=lambda: choose_video()).pack(side="left", padx=3)
    ttk.Button(top, text="Webcam", command=lambda: start("webcam")).pack(side="left", padx=3)
    ttk.Button(top, text="Dừng", command=lambda: stop()).pack(side="left", padx=3)
    ttk.Label(top, text="Camera").pack(side="left", padx=(14, 2))
    cam = ttk.Combobox(top, values=["0", "1", "2"], width=3, state="readonly")
    cam.set("0")
    cam.pack(side="left")
    ttk.Label(top, text="Backend").pack(side="left", padx=(10, 2))
    be = ttk.Combobox(top, values=["msmf", "dshow", "any"], width=6, state="readonly")
    be.set("msmf")
    be.pack(side="left")
    ttk.Label(top, text="YOLO").pack(side="left", padx=(10, 2))
    names = list(YOLO_CHOICES) + ([] if any(Path(args.yolo) == v for v in YOLO_CHOICES.values()) else ["--yolo"])
    yolo_box = ttk.Combobox(top, values=names, width=14, state="readonly")
    yolo_box.set(next((k for k, v in YOLO_CHOICES.items() if Path(args.yolo) == v), "--yolo"))
    yolo_box.pack(side="left")
    save_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(top, text="Lưu video kết quả", variable=save_var).pack(side="left", padx=14)

    def open_evidence():
        import os
        from tkinter import messagebox
        if not lock_kw["evidence"]:
            messagebox.showinfo("Ảnh bằng chứng",
                                "Bản test đang TẮT lưu ảnh bằng chứng.\n"
                                "Muốn bật: mở bằng  chay_gui.bat --evidence")
            return
        s = state["session"]
        d = (s.evidence_dir if s is not None and s.evidence_dir else None) or dw.EVIDENCE_DIR
        if Path(d).exists():
            os.startfile(str(d))   # mở thư mục bằng Explorer
        else:
            messagebox.showinfo("Ảnh bằng chứng", "Chưa có ảnh bằng chứng nào (chưa chốt được biển).")

    ttk.Button(top, text="Ảnh bằng chứng", command=open_evidence).pack(side="left", padx=3)

    # ---- hàng điều khiển: tạm dừng, tua, thanh thời gian, xoá kho
    ctrl = ttk.Frame(root, padding=(6, 0, 6, 4))
    ctrl.pack(side="top", fill="x")
    pause_btn = ttk.Button(ctrl, text="⏸ Tạm dừng", width=12, command=lambda: toggle_pause())
    pause_btn.pack(side="left", padx=3)
    ttk.Button(ctrl, text="⏪ 5 giây", command=lambda: seek_by(-5)).pack(side="left", padx=3)
    ttk.Button(ctrl, text="5 giây ⏩", command=lambda: seek_by(5)).pack(side="left", padx=3)
    seek_var = tk.DoubleVar(value=0.0)
    seek_bar = ttk.Scale(ctrl, from_=0.0, to=1.0, orient="horizontal", variable=seek_var)
    seek_bar.pack(side="left", fill="x", expand=True, padx=8)
    time_lbl = ttk.Label(ctrl, text="--:-- / --:--", width=15, anchor="center")
    time_lbl.pack(side="left")
    ttk.Button(ctrl, text="Xoá dữ liệu biển số", command=lambda: clear_plates()).pack(side="left", padx=(12, 3))
    drag = {"on": False}

    def fmt_t(s):
        s = int(max(s, 0))
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"

    def toggle_pause(event=None):
        s = state["session"]
        if s is not None and not s.done:
            p = s.toggle_pause()
            pause_btn.configure(text="▶ Tiếp tục" if p else "⏸ Tạm dừng")
        return "break"

    def seek_by(delta, event=None):
        s = state["session"]
        if s is not None and not s.done:
            s.seek_by(delta)
        return "break"

    def on_drag_start(event):
        drag["on"] = True

    def on_drag_end(event):
        drag["on"] = False
        s = state["session"]
        if s is not None and not s.done and s.kind == "video":
            s.seek_to(seek_var.get())

    seek_bar.bind("<ButtonPress-1>", on_drag_start)
    seek_bar.bind("<ButtonRelease-1>", on_drag_end)
    root.bind("<space>", toggle_pause)
    root.bind("<Left>", lambda e: seek_by(-5))
    root.bind("<Right>", lambda e: seek_by(5))

    def clear_plates(confirm=True):
        from tkinter import messagebox
        db = Path(state["db"])
        n = len(read_plates(db))
        if confirm and not messagebox.askyesno(
                "Xoá dữ liệu biển số",
                f"Xoá TOÀN BỘ {n} biển số trong kho:\n{db}\n\n"
                f"File kho sẽ được sao lưu trước vào\n{OUT / 'backup'}\nTiếp tục?", icon="warning"):
            return
        s = state["session"]
        if s is not None and not s.done and Path(s.db_path) == db:
            s.request_clear()          # kho đang mở trong luồng xử lý: để luồng đó xoá giữa hai khung
        else:
            bk, k = clear_db_file(db, OUT / "backup")
            status.set(f"Đã xoá {k} biển (bản sao lưu: {bk})" if bk else "Kho chưa có dữ liệu")
            print("[kho]", f"Đã xoá {k} biển (bản sao lưu: {bk})")
        state["last_table"] = 0.0

    body = ttk.Frame(root)
    body.pack(side="top", fill="both", expand=True)
    video_label = tk.Label(body, bg="black", text="Chọn \"Mở video...\" hoặc \"Webcam\" để bắt đầu", fg="white")
    video_label.pack(side="left", fill="both", expand=True)
    right = ttk.Frame(body, padding=4)
    right.pack(side="right", fill="y")
    ttk.Label(right, text="Kho biển số đã gặp").pack(anchor="w")
    cols = ("id", "text", "first", "last", "n")
    tree = ttk.Treeview(right, columns=cols, show="headings", height=24)
    for c, t, w in (("id", "ID", 40), ("text", "Biển số", 100), ("first", "Lần đầu", 95), ("last", "Lần cuối", 95), ("n", "Số lần", 55)):
        tree.heading(c, text=t)
        tree.column(c, width=w, anchor="center")
    tree.pack(side="left", fill="y")
    sb = ttk.Scrollbar(right, orient="vertical", command=tree.yview)
    sb.pack(side="left", fill="y")
    tree.configure(yscrollcommand=sb.set)

    status = tk.StringVar(value="Sẵn sàng" if args.device == "cuda" else "⚠ " + dw.CPU_WARNING)
    ttk.Label(root, textvariable=status, relief="sunken", anchor="w", padding=4).pack(side="bottom", fill="x")

    def stop():
        s = state["session"]
        if s is not None and not s.done:
            s.stop()

    def start(kind, video=None):
        stop()
        old = state["session"]
        if old is not None:
            old.join(timeout=5)
        stem = Path(video).stem if video else "webcam"
        save = (OUT / f"{stem}_ket_qua.mp4") if save_var.get() else None
        s = Session(get_pipeline, kind, video=video, camera=int(cam.get()), backend=be.get(), save=save,
                    max_frames=args.selftest_frames if args.selftest else 0, skip=args.skip)
        state["session"], state["db"] = s, s.db_path
        pause_btn.configure(text="⏸ Tạm dừng")
        s.start()
        root.focus_set()   # để phím Space/←/→ điều khiển video

    def choose_video():
        p = filedialog.askopenfilename(title="Chọn video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"), ("Tất cả", "*.*")])
        if p:
            start("video", p)

    def refresh_table():
        rows = read_plates(state["db"])
        tree.delete(*tree.get_children())
        fmt = lambda t: time.strftime("%d/%m %H:%M:%S", time.localtime(t))
        for i, t, f, l, n in rows:
            tree.insert("", "end", values=(i, t, fmt(f), fmt(l), n))
        if rows:
            tree.yview_moveto(1.0)

    def tick():
        s = state["session"]
        if s is not None:
            f = s.take_frame()
            if f is not None:
                w, h = video_label.winfo_width(), video_label.winfo_height()
                ph = tk.PhotoImage(data=to_ppm(f, w, h), format="PPM")
                video_label.configure(image=ph, text="")
                state["photo"] = ph
            msg = s.status
            if s.error:
                msg += " - " + s.error
            elif s.frames:
                msg += f" | {s.frames} khung | {s.fps:.1f} FPS | nguồn: {'video' if s.kind == 'video' else 'webcam'}"
            if s.paused.is_set() and not s.done:
                msg = "TẠM DỪNG (Space để tiếp tục) | " + msg
            if s.message:
                msg += " | " + s.message
            note = getattr(state["pipeline"], "note", "") if state["pipeline"] is not None else ""
            if note:
                msg = "⚠ " + note + " || " + msg
            status.set(msg)
            pos = s.position
            if pos is not None:
                cur, total = pos
                if not drag["on"]:
                    if abs(float(seek_bar.cget("to")) - total) > 1e-3 and total > 0:
                        seek_bar.configure(to=total)
                    seek_var.set(cur)
                time_lbl.configure(text=f"{fmt_t(seek_var.get() if drag['on'] else cur)} / {fmt_t(total)}")
            else:
                time_lbl.configure(text="webcam")
            if s.done and pause_btn.cget("text") != "⏸ Tạm dừng":
                pause_btn.configure(text="⏸ Tạm dừng")
            if time.time() - state["last_table"] > 1.0 or s.done:
                refresh_table()
                state["last_table"] = time.time()
            if args.selftest and s.done:
                print("SELFTEST", s.status, "| loi:", s.error or "khong", "| khung:", s.frames, "| bien:", s.confirmed, f"| FPS {s.fps:.1f}")
                root.after(100, root.destroy)
                return
        root.after(30, tick)

    def on_close():
        stop()
        root.after(200, root.destroy)

    root.protocol("WM_DELETE_WINDOW", on_close)
    if args.selftest:
        root.after(300, lambda: start("video", str(args.selftest)))
    if args.selftest and args.selftest_actions:
        # kịch bản thử các nút/phím (chỉ dùng để kiểm tra): bấm phím thật qua Tk, kéo thanh thời gian, xoá kho
        def log_pos(tag):
            s = state["session"]
            p = s.position if s is not None else None
            print(f"[thu] {tag}: vi tri {p[0]:.2f}s / {p[1]:.1f}s | tam dung {s.paused.is_set()} | khung {s.frames} | "
                  f"track {len(state['pipeline'].tracker.tracks) if state['pipeline'] and state['pipeline'].tracker else '-'}"
                  if p else f"[thu] {tag}: chua co vi tri", flush=True)

        def key(k):
            root.event_generate(k, when="tail")

        def drag_to(sec):
            on_drag_start(None)
            seek_var.set(sec)
            on_drag_end(None)

        steps = [(4000, lambda: log_pos("dang chay")), (4100, lambda: key("<space>")),
                 (5000, lambda: log_pos("sau Space (tam dung)")), (5500, lambda: log_pos("van tam dung")),
                 (5600, lambda: key("<Right>")), (6600, lambda: log_pos("sau -> (+5s, dang dung)")),
                 (6700, lambda: key("<Left>")), (7700, lambda: log_pos("sau <- (-5s)")),
                 (7800, lambda: drag_to(30.0)), (8800, lambda: log_pos("sau keo toi 30s")),
                 (8900, lambda: key("<space>")), (10900, lambda: log_pos("sau Space (chay tiep)")),
                 (11000, lambda: clear_plates(confirm=False)), (12500, lambda: log_pos("sau xoa kho")),
                 (12600, lambda: print("[thu] bang kho sau xoa:", read_plates(state["db"]), flush=True)),
                 (12700, lambda: drag_to(20.0)), (16000, lambda: log_pos("sau keo toi 20s, chay 3s"))]
        def begin():   # chờ mô hình nạp xong và đã chạy vài chục khung rồi mới bấm
            s = state["session"]
            if s is None or s.frames < 30:
                root.after(200, begin)
                return
            for ms, fn in steps:
                root.after(ms - 3900, fn)

        root.after(500, begin)
    root.after(30, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
