# OCR biển số: CRNN baseline và PlateFormer-2D

Các file mới trong `src/` (không sửa file cũ hay dữ liệu gốc):

| File | Việc |
| --- | --- |
| `ocr_common.py` | bộ ký tự, luật định dạng biển VN, letterbox, CER, ECE, risk-coverage |
| `build_ocr_crops.py` | tạo `data/processed/ocr_unified/` (crop chung 1 và 2 dòng, giữ split cũ) |
| `ocr_dataset.py` | jitter bbox, augmentation, đầu vào `unified` hoặc `split32` |
| `ocr_models.py` | `CRNN` (CTC) và `PlateFormer` (2D attention) |
| `train_ocr.py` | huấn luyện, lưu `results/ocr/<tên>/best.pt`, `log.csv` |
| `eval_ocr.py` | đánh giá test, bảng ablation, ảnh các ca sai |
| `visualize_attention.py` | bản đồ attention từng ký tự và tự tách dòng |

## Thứ tự chạy (trong `.venv`, từ thư mục gốc dự án)

```
python src/build_ocr_crops.py
python src/train_ocr.py --name A0_crnn_split   --model crnn --input-mode split32 --cache
python src/train_ocr.py --name A1_crnn_nosplit --model crnn --input-mode unified --cache
python src/train_ocr.py --name A6_plateformer  --model plateformer --cache
python src/train_ocr.py --name A2_attn1d       --model plateformer --collapse-height --cache
python src/eval_ocr.py --run results/ocr/A0_crnn_split
python src/eval_ocr.py --run results/ocr/A1_crnn_nosplit
python src/eval_ocr.py --run results/ocr/A6_plateformer
python src/eval_ocr.py --run results/ocr/A2_attn1d
python src/eval_ocr.py --summary
python src/visualize_attention.py --run results/ocr/A6_plateformer --n 8
```

Nếu còn thời gian: A3 (`--no-pos2d`), A4 (`--height 64 --width 192`), A5 (`--no-jitter`).

## Gợi ý

- Chạy thử 1 epoch trước: thêm `--epochs 1 --limit 512`.
- Hết bộ nhớ GPU (6 GB): giảm `--batch 64`.
- Windows báo lỗi với DataLoader: thử `--workers 0` (chậm hơn) hoặc `--workers 2`.
- Gửi lại cho Claude: `results/ocr/*/log.csv`, `test_metrics.json`, `test_disagreements_2dong.jpg`. Claude xem ảnh các ca sai và tạo `data/processed/ocr_unified/label_corrections.csv` (cột `image_id,text`; `text=DROP` để bỏ ảnh), `eval_ocr.py` tự áp dụng.
- Có YOLO tốt: thêm `--yolo <đường dẫn best.pt>` vào `eval_ocr.py` để đo end-to-end.
