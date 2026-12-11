# Demo nhận dạng biển số (dòng lệnh và giao diện)

## Chạy

```powershell
# giao diện: nút Mở video / Webcam / Dừng, ô chọn YOLO (LiteALPR, vn-lp-y26, YOLO của Liêm)
.venv\Scripts\python src\app_gui.py

# dòng lệnh trên một video
.venv\Scripts\python src\demo_webcam.py --video D:\Test\Deeplearning\DataTest\video1080p.mp4 --db results\demo\video_plates.db --save results\demo\ket_qua.mp4

# kiểu cũ (YOLO của Liêm trên khung thu nhỏ, imgsz 640)
.venv\Scripts\python src\demo_webcam.py --yolo results\yolo\full_20261126_152824\train\weights\best.pt --det-on-small --video ...
```

Tham số phát hiện (demo_webcam.py; app_gui.py có `--yolo`, `--det-imgsz`, `--det-on-small`):

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--yolo` | LiteALPR (`models/external/anhone3_LiteALPR/yolov8n_efficient_best.pt`) | trọng số phát hiện biển |
| `--det-imgsz` | 1920 | YOLO chạy trên khung GỐC với imgsz này (hết VRAM thì tự hạ 1600) |
| `--det-on-small` | tắt | chạy YOLO trên khung đã thu nhỏ (`--view-width`, `--imgsz`) như bản cũ |
| `--min-box-h` | 20 | bỏ hộp thấp hơn N px (khung gốc) |
| `--max-box-frac` | 0.2 | bỏ hộp cao hơn 20% chiều cao khung (nhà cửa, chữ trên thân xe) |
| `--conf` / `--conf-low` | 0.35 / 0.15 | ngưỡng tạo track mới / nối track |
| `--min-height` | 20 | chỉ OCR biển cao từ N px (khung gốc) |

Hộp phát hiện được đổi sang toạ độ khung nhỏ (`--view-width`, mặc định 1280) để theo dõi, vẽ và lưu; OCR luôn cắt biển từ khung gốc.

Bản sao lưu trước khi đổi sang LiteALPR: `src/demo_webcam_truocLite.bak.py`, `src/app_gui_truocLite.bak.py`.

## Mô hình phát hiện bên ngoài: nguồn và giấy phép

Chỉ tải file trọng số (không dùng code của các repo), đã quét bằng picklescan trước khi nạp.

- **LiteALPR** — detector YOLOv8n-Efficient (`yolov8n_efficient/best.pt`), v0.1.10.
  Nguồn: https://huggingface.co/anhone3/LiteALPR ; mã nguồn https://github.com/vn-anhnth/LiteALPR (tag v0.1.10);
  Zenodo DOI 10.5281/zenodo.24502913. **Giấy phép AGPL-3.0**: dùng nghiên cứu/luận văn được; nếu phát hành phần mềm
  hoặc cho người khác dùng qua mạng thì phải công khai mã nguồn theo AGPL-3.0.
  Dữ liệu train (theo thẻ mô hình): RodoSol-ALPR (Brazil), CCPD (Trung Quốc), Public Vietnamese License Plates (Kaggle),
  biển VN tổng hợp và tự thu thập.
- **vn-lp-y26** — YOLO26n (`best.pt`). Nguồn: https://huggingface.co/Cuonglam/vn-lp-y26 (dự án Camera-AI,
  https://github.com/cuonglamphu/Camera-AI). **Giấy phép MIT.** Dữ liệu: Roboflow
  `tonganhhuy/vietnamese-car-license-plate-vrlwm` (~8,5k ảnh) và winter2897 (~6k ảnh).

So sánh chi tiết trên video thật: `results/diag/` (`diag*.json`, `so_sanh_c_*.jpg`), script `src/diag_video.py`.

## Lọc nhận nhầm (biển báo, chữ trên thân xe, chữ sơn trên đường, cửa sổ)

Bật mặc định trong demo và giao diện (`PLATE_FILTER` trong `demo_webcam.py`); tắt bằng `--no-plate-filter`.

1. **Tỉ lệ hộp YOLO:** bỏ hộp có rộng/cao ngoài [0,8; 6,5] trước khi tạo track (`--min-aspect`, `--max-aspect`).
   Muốn CHỐT thì trung vị tỉ lệ các hộp của track phải ≥ 0,93 (`--lock-aspect`); biển thật thấp nhất đo được 0,95
   (biển 2 dòng nghiêng), song cửa sổ 0,88.
2. **Định dạng biển VN chặt** (`vn_plate_ok` trong `ocr_common.py`): mã tỉnh 11-99 đang cấp, chữ seri không có I/J/O/Q/W,
   seri 1 chữ, 2 chữ hoặc chữ + số (xe máy 29Y7), 4 hoặc 5 số cuối. Biển cũ 4 số vẫn giữ vì video có biển thật như
   29X-5647, 31F-2945, 31H-0355.
3. **Chỉ hiện track khi đọc ổn định:** track không được vẽ và không có ID cho tới khi một chuỗi đúng định dạng được đọc
   giống nhau ít nhất 4 trong 8 lần đọc gần nhất. OCR đọc gần như vật nào cũng ra chuỗi giống biển, nhưng mỗi lần
   một khác, còn biển thật đọc ra lặp lại.

Đo trên cả `video1080p.mp4` (16.500 khung): `src/eval_plate_filter.py`, kết quả ở `results/plate_filter/`
(`truoc` = tắt lọc, `sau4` = bản cuối). Bản sao lưu trước khi lọc: `*_truocLoc.bak.py`.
