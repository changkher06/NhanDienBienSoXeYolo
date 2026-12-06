r"""Huấn luyện YOLO11n trên dataset đã chuẩn bị, mặc định chỉ chạy thử ngắn.

Chạy bằng Python GPU của dự án:
    .venv\Scripts\python.exe src/train_yolo.py
    .venv\Scripts\python.exe src/train_yolo.py --mode full --epochs 100

Mỗi lượt có thư mục riêng trong results/yolo, cùng bản sao dữ liệu train/val.
Không dùng tập test, không ghi cache/repair vào data/raw hoặc data/processed.
"""
#.\.venv\Scripts\yolo.exe detect train resume=True model="results\yolo\full_20261126_152824\train\weights\last.pt" device=0 workers=0
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from importlib import metadata
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
import urllib.request
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
DEFAULT_WEIGHTS = ROOT / "models" / "yolo" / "pretrained" / "yolo11n.pt"


class Tee:
    """Ghi đồng thời console và log UTF-8, kể cả khi thư viện dùng tqdm."""
    def __init__(self, console, file):
        self.console, self.file = console, file
        self.encoding = "utf-8"

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.file.flush()

    def isatty(self):
        return False


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_sample(frame, count, seed):
    """Giữ gần phân bố ba thư mục, chỉ lấy trong split đang xét."""
    if count < 1 or not len(frame):
        raise ValueError("Số mẫu và tập nguồn phải lớn hơn 0.")
    if count >= len(frame):
        return frame.copy()
    sizes = frame.groupby("folder", sort=True).size()
    expected = sizes * count / len(frame)
    allocation = np.floor(expected).astype(int)
    remaining = count - int(allocation.sum())
    order = sorted(sizes.index, key=lambda folder: (-(expected[folder]-allocation[folder]), folder))
    for folder in order[:remaining]:
        allocation[folder] += 1
    chunks = [frame[frame.folder.eq(folder)].sample(int(allocation[folder]), random_state=seed)
              for folder in sizes.index if allocation[folder]]
    return pd.concat(chunks).sort_values("image_id").reset_index(drop=True)


def check_split_overlap(frame):
    """Chỉ kiểm tra metadata, không đọc ảnh hoặc đánh giá tập test."""
    checks = {}
    for key in ["image_id", "normalized_text", "group_id", "sha256", "pixel_sha256"]:
        overlap = int(frame.groupby(key).split.nunique().gt(1).sum())
        checks[key] = overlap
        if overlap:
            raise ValueError(f"Giao nhau split theo {key}: {overlap}")
    return checks


def safe_source(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Đường dẫn ảnh/nhãn nằm ngoài dữ liệu dẫn xuất.")
    return path


def check_yolo_label(text, row):
    parts = text.split()
    if len(parts) != 5 or parts[0] != "0":
        raise ValueError("Mỗi ảnh phải có một hộp và class 0.")
    xc, yc, bw, bh = map(float, parts[1:])
    values = np.array([xc, yc, bw, bh])
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all() or bw <= 0 or bh <= 0:
        raise ValueError("Tọa độ YOLO không hợp lệ.")
    edges = np.array([xc-bw/2, yc-bh/2, xc+bw/2, yc+bh/2])
    if (edges < -1e-9).any() or (edges > 1+1e-9).any():
        raise ValueError("Hộp YOLO vượt ảnh.")
    reconstructed = edges * np.array([row["width"], row["height"], row["width"], row["height"]])
    if not np.allclose(reconstructed, [row[key] for key in "abcd"], atol=1e-4, rtol=0):
        raise ValueError("Nhãn YOLO không khớp bbox trong manifest.")


def copy_example(row, prepared, destination):
    """Copy vật lý và xác minh, không tạo hardlink tới dataset đã chuẩn bị."""
    source_image = safe_source(prepared, row["yolo_image"])
    source_label = safe_source(prepared, row["yolo_label"])
    image_data = source_image.read_bytes()
    if hashlib.sha256(image_data).hexdigest() != row["sha256"]:
        raise ValueError(f"Ảnh khác manifest: {source_image}")
    label_data = source_label.read_bytes()
    check_yolo_label(label_data.decode("utf-8"), row)
    image_path = destination / "images" / row["split"] / source_image.name
    label_path = destination / "labels" / row["split"] / source_label.name
    image_path.write_bytes(image_data)
    label_path.write_bytes(label_data)
    return {**row, "local_image": image_path.as_posix(), "local_label": label_path.as_posix(),
            "source_image": source_image.as_posix(), "source_label": source_label.as_posix(),
            "label_sha256": hashlib.sha256(label_data).hexdigest()}


def create_private_dataset(prepared, run_dir, mode, train_samples, val_samples, seed):
    """Giữ nguyên train/val đã chia; dữ liệu cache của YOLO chỉ ở bản sao riêng."""
    ready = json.loads((prepared / "READY.json").read_text(encoding="utf-8"))
    if ready.get("status") != "complete" or not ready.get("validation", {}).get("valid"):
        raise ValueError("Dataset chưa có READY hợp lệ.")
    original_cfg = yaml.safe_load((prepared / "yolo" / "dataset.yaml").read_text(encoding="utf-8"))
    if original_cfg.get("names") != {0: "license_plate"} or original_cfg.get("nc") != 1:
        raise ValueError("Dataset phải có đúng class 0: license_plate.")
    manifest = pd.read_csv(prepared / "export_manifest.csv", keep_default_na=False,
                           dtype={"image_id": str, "sha256": str, "pixel_sha256": str, "normalized_text": str})
    if not manifest.decision.eq("keep").all() or manifest.group_review_reasons.ne("").any():
        raise ValueError("Manifest có ảnh/nhóm chưa được phép xuất huấn luyện.")
    overlap = check_split_overlap(manifest)
    train = manifest[manifest.split.eq("train")]
    val = manifest[manifest.split.eq("val")]
    if mode == "smoke":
        train = stratified_sample(train, train_samples, seed)
        val = stratified_sample(val, val_samples, seed+1)
    if train.empty or val.empty:
        raise ValueError("Train và validation phải có ảnh.")
    selected = pd.concat([train, val], ignore_index=True)
    if not selected.split.isin(["train", "val"]).all():
        raise ValueError("Không dùng tập test trong chương trình huấn luyện này.")
    destination = run_dir / "dataset"
    for kind in ["images", "labels"]:
        for split in ["train", "val"]:
            (destination / kind / split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda row: copy_example(row, prepared, destination), selected.to_dict("records")))
    selected = pd.DataFrame(records)
    selected.to_csv(run_dir / "sample_manifest.csv", index=False, encoding="utf-8-sig")
    local_cfg = {"path": destination.as_posix(), "train": "images/train", "val": "images/val",
                 "nc": 1, "names": {0: "license_plate"}}
    config_path = destination / "dataset.yaml"
    config_path.write_text(yaml.safe_dump(local_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return selected, config_path, overlap


def ensure_pretrained(path):
    """Trọng số chính thức được cố định hash theo GitHub Release v8.4.0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if sha256_file(path) != WEIGHTS_SHA256:
            raise ValueError("Checkpoint pretrained không khớp digest chính thức; không tự ghi đè.")
        return path
    incomplete = path.with_suffix(".pt.download")
    for attempt in range(3):
        try:
            request = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "VNLP-local-training"})
            with urllib.request.urlopen(request, timeout=60) as response, incomplete.open("wb") as out:
                while block := response.read(1024**2):
                    out.write(block)
            if sha256_file(incomplete) != WEIGHTS_SHA256:
                raise ValueError("SHA-256 pretrained khác digest GitHub.")
            incomplete.replace(path)
            path.with_suffix(".provenance.json").write_text(json.dumps({"url": WEIGHTS_URL, "sha256": WEIGHTS_SHA256,
                  "github_digest_verified": True}, indent=2), encoding="utf-8")
            return path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def training_options(args, data_yaml, run_dir):
    """Baseline FP32, không augmentation; chỉ letterbox/chuẩn hóa cần cho YOLO."""
    options = {"data": str(data_yaml), "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
               "device": args.device, "workers": args.workers, "project": str(run_dir), "name": "train",
               "exist_ok": False, "seed": args.seed, "deterministic": True, "amp": False,
               "cache": False, "save": True, "save_period": -1, "plots": True, "val": True,
               "split": "val", "patience": args.patience, "optimizer": "AdamW", "lr0": 0.001,
               "weight_decay": 0.0005, "warmup_epochs": 0.0 if args.mode == "smoke" else 3.0,
               "close_mosaic": 0, "verbose": True}
    for key in ["hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "erasing"]:
        options[key] = 0.0
    options["auto_augment"] = None
    return options


def verify_sources_unchanged(selected):
    for row in selected.to_dict("records"):
        if sha256_file(Path(row["source_image"])) != row["sha256"] or sha256_file(Path(row["source_label"])) != row["label_sha256"]:
            raise RuntimeError("Ảnh/nhãn trong data/processed đã thay đổi trong lúc chạy.")
    return True


def save_prediction_samples(model, selected, args, run_dir):
    val = selected[selected.split.eq("val")].sort_values("image_id").head(16)
    rows = val.to_dict("records")
    results = model.predict(source=[row["local_image"] for row in rows], imgsz=args.imgsz, batch=args.batch,
                            device=args.device, conf=0.25, save=False, verbose=False)
    fig, axes = plt.subplots(4, 4, figsize=(20, 17), constrained_layout=True)
    predictions = []
    for axis, row, result in zip(axes.flat, rows, results):
        with Image.open(row["local_image"]) as image:
            axis.imshow(image)
        axis.add_patch(Rectangle((row["a"], row["b"]), row["c"]-row["a"], row["d"]-row["b"],
                                 fill=False, edgecolor="lime", linewidth=1.5))
        for box in result.boxes:
            x1,y1,x2,y2 = [float(value) for value in box.xyxy[0].cpu().tolist()]
            confidence = float(box.conf[0].cpu())
            class_id = int(box.cls[0].cpu())
            if class_id != 0:
                raise ValueError("Checkpoint có class dự đoán ngoài license_plate.")
            axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="orange",linewidth=1.5))
            axis.text(x1,y1,f"{confidence:.2f}",color="orange",fontsize=7)
            predictions.append({"image_id": row["image_id"], "class_id": class_id, "confidence": confidence,
                                "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        axis.set_title(f"{row['folder']} | {len(result.boxes)} prediction(s)",fontsize=8)
        axis.axis("off")
    for axis in list(axes.flat)[len(rows):]:
        axis.axis("off")
    fig.suptitle("Smoke validation samples | green: ground truth | orange: prediction (conf >= 0.25)",fontsize=13)
    fig.savefig(run_dir / "prediction_samples.png",dpi=130)
    fig.savefig(run_dir / "prediction_samples_preview.jpg",dpi=80)
    plt.close(fig)
    pd.DataFrame(predictions,columns=["image_id","class_id","confidence","x1","y1","x2","y2"]).to_csv(
        run_dir / "prediction_samples.csv",index=False,encoding="utf-8-sig")
    val[["image_id","path","folder","split","local_image"]].to_csv(run_dir / "prediction_sample_manifest.csv",index=False,encoding="utf-8-sig")
    return len(rows),len(predictions)


def run_training(args, run_dir, summary):
    import os
    config_root = ROOT / "results" / "environment" / "ultralytics"
    (config_root / "Ultralytics").mkdir(parents=True,exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_root)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from ultralytics import YOLO, settings
    settings.update({key:False for key in ["sync","clearml","comet","dvc","mlflow","neptune","raytune","tensorboard","wandb"]})
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Hãy chạy bằng .venv\\Scripts\\python.exe của dự án.")
    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError("Không có GPU CUDA được yêu cầu; không tự chuyển sang CPU.")
    started = time.perf_counter()
    prepared = args.dataset_root.resolve()
    if run_dir.is_relative_to(prepared) or prepared.is_relative_to(run_dir):
        raise ValueError("Thư mục kết quả phải nằm ngoài data/processed.")
    selected,data_yaml,overlap = create_private_dataset(prepared,run_dir,args.mode,args.train_samples,args.val_samples,args.seed)
    options = training_options(args,data_yaml,run_dir)
    (run_dir / "train_config.json").write_text(json.dumps(options,indent=2),encoding="utf-8")
    summary.update(train_images=int(selected.split.eq("train").sum()),val_images=int(selected.split.eq("val").sum()),
                   test_images_used=0,split_overlap=overlap,pretrained_sha256=WEIGHTS_SHA256,
                   source_dataset=str(prepared),private_dataset=str(data_yaml),augmentation=False,amp=False,
                   torch_version=str(torch.__version__),ultralytics_version=metadata.version("ultralytics"),
                   cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(args.device))
    (run_dir / "run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Dữ liệu riêng: train={summary['train_images']}, val={summary['val_images']}; không dùng test.",flush=True)
    weights = ensure_pretrained(DEFAULT_WEIGHTS)
    torch.cuda.reset_peak_memory_stats(args.device)
    model = YOLO(str(weights))
    metrics = model.train(**options)
    save_dir = Path(model.trainer.save_dir)
    best,last = save_dir/"weights"/"best.pt",save_dir/"weights"/"last.pt"
    if not best.is_file() or not last.is_file():
        raise RuntimeError("Huấn luyện không tạo đủ best.pt và last.pt.")
    history = pd.read_csv(save_dir/"results.csv")
    history.columns = history.columns.str.strip()
    loss_columns = [column for column in history if column.endswith("_loss")]
    if len(history)!=args.epochs and args.mode=="smoke":
        raise RuntimeError("Lượt smoke chưa chạy đủ số epoch yêu cầu.")
    if not loss_columns or not np.isfinite(history[loss_columns].to_numpy()).all():
        raise RuntimeError("Loss thiếu, NaN hoặc vô hạn; xem log.")
    model_dir = ROOT/"models"/"yolo"/run_dir.name
    model_dir.mkdir(parents=True,exist_ok=False)
    for checkpoint in [best,last]:
        shutil.copyfile(checkpoint,model_dir/checkpoint.name)
    reloaded = YOLO(str(model_dir/"best.pt"))
    if reloaded.names != {0:"license_plate"}:
        raise RuntimeError("Checkpoint lưu lại không đúng class.")
    sample_count,prediction_count = save_prediction_samples(reloaded,selected,args,run_dir)
    summary.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),epochs_completed=len(history),
                   metrics={key:float(value) for key,value in metrics.results_dict.items()},
                   loss_final={key:float(history.iloc[-1][key]) for key in loss_columns},
                   best_checkpoint=str(model_dir/"best.pt"),last_checkpoint=str(model_dir/"last.pt"),
                   best_sha256=sha256_file(model_dir/"best.pt"),results_csv=str(save_dir/"results.csv"),
                   source_images_and_labels_unchanged=verify_sources_unchanged(selected),
                   peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated(args.device)/1024**2,1),
                   peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved(args.device)/1024**2,1),
                   elapsed_seconds=round(time.perf_counter()-started,2),prediction_sample_images=sample_count,
                   prediction_boxes_at_conf_025=prediction_count,
                   purpose="runtime_smoke_test_not_final_accuracy" if args.mode=="smoke" else "full_training_validation_only")
    (run_dir/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    note = ("Lượt chạy thử ngắn chỉ kiểm tra đường huấn luyện và checkpoint; chưa kết luận độ chính xác cuối cùng.\n"
            if args.mode=="smoke" else "Chọn checkpoint theo validation; tập test chưa được dùng.\n")
    (run_dir/"summary.txt").write_text(note+json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["smoke","full"],default="smoke")
    parser.add_argument("--dataset-root",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--imgsz",type=int,default=640)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--workers",type=int,default=0)
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--train-samples",type=int,default=128)
    parser.add_argument("--val-samples",type=int,default=64)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--patience",type=int,default=20)
    parser.add_argument("--name",help="Tên mới cho lượt chạy, không ghi đè lượt đã có.")
    args=parser.parse_args()
    args.epochs=args.epochs if args.epochs is not None else (1 if args.mode=="smoke" else 100)
    if min(args.epochs,args.batch,args.imgsz,args.train_samples,args.val_samples,args.patience)<1 or args.workers<0 or args.device<0:
        parser.error("Số epoch, batch, kích thước ảnh, số mẫu, patience phải dương; workers/device không âm.")
    if args.imgsz%32:
        parser.error("--imgsz phải là bội số 32.")
    args.name=args.name or f"{args.mode}_"+datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.name):
        parser.error("--name chỉ gồm chữ/số, dấu chấm, gạch dưới và gạch ngang, bắt đầu bằng chữ/số.")
    return args


def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args=parse_args()
    run_dir=ROOT/"results"/"yolo"/args.name
    if run_dir.exists() or (ROOT/"models"/"yolo"/args.name).exists():
        raise FileExistsError("Tên lượt chạy đã tồn tại. Chọn --name mới.")
    run_dir.mkdir(parents=True)
    summary={"status":"running","mode":args.mode,"name":args.name,"requested_epochs":args.epochs,
             "created_utc":datetime.now(timezone.utc).isoformat(),"python_executable":sys.executable,
             "batch":args.batch,"imgsz":args.imgsz,"workers":args.workers,"device":args.device,"seed":args.seed}
    with (run_dir/"training.log").open("w",encoding="utf-8") as logfile:
        with redirect_stdout(Tee(sys.stdout,logfile)),redirect_stderr(Tee(sys.stderr,logfile)):
            try:
                run_training(args,run_dir,summary)
            except BaseException as error:
                summary.update(status="failed",error=f"{type(error).__name__}: {error}")
                (run_dir/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
                traceback.print_exc()
                raise


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
