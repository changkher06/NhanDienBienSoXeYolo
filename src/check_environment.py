r"""Kiểm tra môi trường GPU bằng tensor giả lập; không huấn luyện mô hình.

Cài môi trường trên Windows, tại thư mục dự án:
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
    .venv\Scripts\python.exe -m pip install -r requirements-training.txt
    .venv\Scripts\python.exe src/check_environment.py

Kết quả có thể xem lại tại results/environment/environment_check.json.
"""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def installed_versions():
    versions = {}
    for name in ["torch", "torchvision", "ultralytics", "numpy", "pandas", "Pillow", "matplotlib", "opencv-python", "scipy"]:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_smoke_tests(torch, torchvision):
    """Thử phép toán thật trên GPU, gồm toán tử NMS cần cho nhận diện YOLO."""
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    first, second = torch.randn(64, 64), torch.randn(64, 64)
    reference = first @ second
    calculated = first.to(device) @ second.to(device)
    torch.testing.assert_close(calculated.cpu(), reference, rtol=1e-3, atol=1e-4)

    # Tensor 1 và kernel 1 cho kết quả tích chập bằng 3*3*3 = 27.
    with torch.inference_mode():
        image = torch.ones(1, 3, 32, 32, device=device)
        kernel = torch.ones(8, 3, 3, 3, device=device)
        convolved = torch.nn.functional.conv2d(image, kernel)
        torch.testing.assert_close(convolved, torch.full_like(convolved, 27))

    # Kiểm tra autograd bằng biểu thức nhỏ, không có optimizer hoặc dataset.
    sample = torch.ones(16, device=device, requires_grad=True)
    sample.square().sum().backward()
    torch.testing.assert_close(sample.grad, torch.full_like(sample, 2))

    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]], dtype=torch.float32, device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    selected = torchvision.ops.nms(boxes, scores, 0.5)
    if selected.device.type != "cuda" or selected.cpu().tolist() != [0, 2]:
        raise RuntimeError("NMS không chạy đúng trên CUDA.")
    torch.cuda.synchronize()
    return {
        "cuda_matrix_multiplication": "passed",
        "cuda_convolution": "passed",
        "cuda_autograd": "passed",
        "torchvision_cuda_nms": "passed",
    }


def check_environment(output_dir):
    report = {
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "virtual_environment": sys.prefix != sys.base_prefix,
        "environment_prefix": sys.prefix,
        "packages": installed_versions(),
        "passed": False,
        "dataset_used": False,
        "model_training_started": False,
        "checks": {},
    }
    try:
        expected = (PROJECT_ROOT / ".venv").resolve()
        if Path(sys.prefix).resolve() != expected or not report["virtual_environment"]:
            raise RuntimeError("Hãy chạy bằng .venv\\Scripts\\python.exe của dự án.")

        import torch
        report["torch_module_path"] = torch.__file__
        report["cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if not report["cuda_available"]:
            raise RuntimeError("PyTorch chưa sử dụng được CUDA. Kiểm tra interpreter và requirements-cuda.txt.")

        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": properties.name,
            "total_memory_mib": round(properties.total_memory / 1024**2),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "compiled_architectures": torch.cuda.get_arch_list(),
        }
        report["cudnn_available"] = torch.backends.cudnn.is_available()
        report["cudnn_version"] = torch.backends.cudnn.version()
        if not report["cudnn_available"]:
            raise RuntimeError("Không tìm thấy cuDNN trong bản PyTorch đã cài.")

        import torchvision
        report["checks"].update(gpu_smoke_tests(torch, torchvision))

        # Kiểm tra các thư viện thực sự import được trong cùng interpreter.
        import cv2
        import numpy
        import pandas
        import PIL
        import matplotlib
        matplotlib.use("Agg")
        # Kiểm tra cầu nối NumPy/OpenCV/PyTorch dùng khi đọc ảnh huấn luyện.
        array = numpy.arange(12, dtype=numpy.float32).reshape(3, 4)
        roundtrip = torch.from_numpy(array).to("cuda:0").cpu().numpy()
        numpy.testing.assert_array_equal(roundtrip, array)
        report["checks"]["numpy_torch_cuda_bridge"] = "passed"
        color = numpy.array([[[1, 2, 3]]], dtype=numpy.uint8)
        if cv2.cvtColor(color, cv2.COLOR_BGR2RGB).tolist() != [[[3, 2, 1]]]:
            raise RuntimeError("Cầu nối OpenCV/NumPy không hoạt động đúng.")
        report["checks"]["opencv_numpy_bridge"] = "passed"
        output_dir.mkdir(parents=True, exist_ok=True)
        config_root = output_dir / "ultralytics"
        # Ultralytics kiểm tra quyền ghi ở thư mục cha trước khi tự tạo cấu hình.
        config_root.mkdir(parents=True, exist_ok=True)
        (config_root / "Ultralytics").mkdir(exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_root))
        import ultralytics
        from ultralytics import YOLO
        report["checks"]["training_and_eda_imports"] = "passed"
        report["checks"]["ultralytics_import"] = "passed"
        report["checks"]["ultralytics_yolo_import"] = "passed"
        report["ultralytics_version"] = ultralytics.__version__
        from ultralytics.utils import SETTINGS_FILE
        report["ultralytics_settings_file"] = str(SETTINGS_FILE)
        # Chỉ forward mạng khởi tạo ngẫu nhiên trên ảnh tensor 0.
        # Dùng YAML có sẵn, không tải .pt, không optimizer, không dữ liệu thật.
        probe_model = YOLO("yolo11n.yaml").model.to("cuda:0").eval()
        with torch.inference_mode():
            probe_model(torch.zeros((1, 3, 64, 64), device="cuda:0"))
        torch.cuda.synchronize()
        report["checks"]["ultralytics_yolo_dummy_forward"] = "passed"
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()

    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        )
        report["nvidia_driver"] = driver.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        report["nvidia_smi_note"] = str(error)

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "environment_check.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Kết quả: {target}")
    return report["passed"]


def main():
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "environment")
    args = parser.parse_args()
    sys.exit(0 if check_environment(args.output_dir.resolve()) else 1)


if __name__ == "__main__":
    main()
