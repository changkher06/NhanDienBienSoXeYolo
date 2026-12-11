# Nhận diện biển số xe Việt Nam theo thời gian thực

Hệ thống phát hiện và đọc biển số xe Việt Nam (1 dòng và 2 dòng) trên ảnh, video và webcam. OCR tốt nhất đạt **98,1% đúng toàn biển** trên 4.864 ảnh test. Pipeline chạy khoảng **40 FPS trên video 1080p** (GPU RTX 4050 Laptop, TensorRT).

## Pipeline

```
Khung hình → YOLO phát hiện biển → lọc tỉ lệ hộp → theo dõi (tracking) → cắt biển từ khung gốc
          → OCR (CRNN / PlateFormer) → bỏ phiếu nhiều khung + kiểm tra định dạng biển VN → chốt biển → SQLite + ảnh bằng chứng
```

## Kết quả

| Hạng mục | Kết quả |
| --- | --- |
| Dữ liệu | 37.297 ảnh gốc → 32.421 ảnh sạch (khử trùng lặp bằng hash, 0 ảnh trùng giữa train/val/test) |
| Phát hiện biển (YOLO11n tự train) | mAP50 = 0,995 · mAP50-95 ≈ 0,76 (tập val) |
| OCR: tách biển 2 dòng trước khi đọc | Biển 2 dòng: 88,9% → 96,3% |
| OCR tốt nhất (PlateFormer, 60 epoch) | 98,1% đúng toàn biển, CER 0,30% |
| Fine-tune trên ảnh lóa và che khuất | Ảnh lóa nặng: 80,7% → 97,3% |
| Cơ chế chốt biển trên video (ablation, ~32.000 khung 1080p) | Độ chính xác biển chốt: 60,3% → 91,5% (tỉ lệ bỏ sót tăng 28,0% → 36,6%) |
| Tốc độ video 1080p | ~15 → ~40 FPS |

### So sánh các mô hình OCR (4.864 ảnh test)

| Mô hình | Tham số | 1 dòng | 2 dòng | Tất cả | ms/biển |
| --- | --- | --- | --- | --- | --- |
| CRNN, không tách dòng | 7,8M | 98,7% | 88,9% | 93,9% | 25 |
| Attention 1D | 10,0M | 98,5% | 87,0% | 92,9% | 100 |
| CRNN, tách 2 dòng | 7,8M | 98,8% | 96,3% | 97,6% | 12 |
| PlateFormer (2D attention), 60 epoch | 10,0M | 99,0% | 97,1% | **98,1%** | 69 |

## Cấu trúc

| File | Việc |
| --- | --- |
| `src/inspect_dataset.py`, `src/prepare_dataset.py`, `src/validate_prepared_dataset.py` | EDA, làm sạch, chia tập, kiểm tra rò rỉ dữ liệu |
| `src/train_yolo.py` | Huấn luyện YOLO phát hiện biển |
| `src/build_ocr_crops.py`, `src/ocr_dataset.py`, `src/ocr_models.py`, `src/train_ocr.py` | Dữ liệu và huấn luyện OCR (CRNN-CTC, PlateFormer) |
| `src/eval_ocr.py`, `src/eval_glare.py`, `src/eval_lock_ablation.py`, `src/eval_plate_filter.py` | Đánh giá và ablation |
| `src/demo_webcam.py`, `src/app_gui.py` | Demo dòng lệnh và ứng dụng giao diện (video, webcam) |
| `tests/` | Kiểm thử cho phần chuẩn bị dữ liệu và huấn luyện |

## Cài đặt và chạy

Python ≥ 3.12, GPU NVIDIA (CUDA).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-cuda.txt
.venv\Scripts\pip install -r requirements-training.txt

# Ứng dụng giao diện: mở video hoặc webcam
.venv\Scripts\python src\app_gui.py

# Chạy trên một video, lưu kết quả vào SQLite
.venv\Scripts\python src\demo_webcam.py --video duong_dan\video.mp4 --db results\demo\plates.db
```

Dữ liệu, trọng số mô hình và kết quả không có trong repo (xem `.gitignore`).

## Mô hình bên ngoài

Demo mặc định dùng detector **LiteALPR** (YOLOv8n-Efficient) để so sánh với YOLO tự train: [huggingface.co/anhone3/LiteALPR](https://huggingface.co/anhone3/LiteALPR), giấy phép **AGPL-3.0**. Có thể đổi sang YOLO tự train bằng tham số `--yolo`.

## Tác giả

Nguyễn Thanh Liêm, sinh viên Khoa học Máy tính, Đại học Công nghiệp Hà Nội.
