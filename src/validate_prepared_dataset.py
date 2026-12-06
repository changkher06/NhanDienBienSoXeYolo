"""Đọc lại toàn bộ đầu ra và kiểm tra hình học, pixel crop, hash, chia tập."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT=Path(__file__).resolve().parents[1]


def read_csv(path):
    return pd.read_csv(path,keep_default_na=False,dtype={"sha256":str,"source_sha256":str,"dhash":str,
                       "dhash_a":str,"dhash_b":str,"pixel_sha256":str,"normalized_text":str,"plate_text":str,
                       "yolo_image_sha256":str,"crop_sha256":str})


def checked_path(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Đường dẫn manifest nằm ngoài thư mục dẫn xuất.")
    return path


def validate_one(row,root):
    """Tái dựng crop mong đợi từ bản sao YOLO, so chính xác cả pixel và padding."""
    try:
        data=checked_path(root,row["yolo_image"]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError("SHA ảnh YOLO khác ảnh nguồn trong EDA.")
        parts=checked_path(root,row["yolo_label"]).read_text(encoding="utf-8").split()
        if len(parts)!=5 or parts[0]!="0":
            raise ValueError("Nhãn YOLO phải có đúng một hàng, class 0 và bốn tọa độ.")
        xc,yc,bw,bh=map(float,parts[1:])
        values=np.array([xc,yc,bw,bh])
        if not np.isfinite(values).all() or not ((0<=values)&(values<=1)).all() or bw<=0 or bh<=0:
            raise ValueError("Tọa độ normalized không hợp lệ.")
        edges=np.array([xc-bw/2,yc-bh/2,xc+bw/2,yc+bh/2])
        if (edges < -1e-9).any() or (edges > 1+1e-9).any():
            raise ValueError("Mép hộp vượt ảnh sau chuyển đổi.")
        with Image.open(io.BytesIO(data)) as original:
            original.load()
            width,height=original.size
            if (width,height)!=(int(row["width"]),int(row["height"])):
                raise ValueError("Kích thước ảnh YOLO sai.")
            restored=edges*np.array([width,height,width,height])
            expected=np.array([int(row[key]) for key in "abcd"])
            max_error=float(np.abs(restored-expected).max())
            if max_error>1e-4:
                raise ValueError("BBox chuyển ngược không khớp xyxy nguồn.")
            crop_data=checked_path(root,row["crop_path"]).read_bytes()
            if hashlib.sha256(crop_data).hexdigest()!=row["crop_sha256"]:
                raise ValueError("SHA crop không khớp biên nhận xuất.")
            with Image.open(io.BytesIO(crop_data)) as crop:
                crop.load()
                canvas_width,canvas_height=(320,32) if row["layout"]=="one_line" else (320,64)
                if crop.size!=(canvas_width,canvas_height) or crop.mode!="RGB":
                    raise ValueError("Canvas crop sai kích thước/chế độ màu.")
                roi=original.crop(tuple(expected)).convert("RGB")
                scale=min(canvas_width/roi.width,canvas_height/roi.height)
                new_width=max(1,min(canvas_width,round(roi.width*scale)))
                new_height=max(1,min(canvas_height,round(roi.height*scale)))
                left,top=0,(canvas_height-new_height)//2
                metadata={"crop_width":roi.width,"crop_height":roi.height,"canvas_width":canvas_width,"canvas_height":canvas_height,
                          "resized_width":new_width,"resized_height":new_height,"pad_left":left,"pad_top":top}
                if any(int(row[key])!=value for key,value in metadata.items()):
                    raise ValueError("Metadata resize/padding không khớp hình học thực tế.")
                if not np.isclose(float(row["resize_scale"]),scale,rtol=1e-12):
                    raise ValueError("Scale resize sai.")
                resized=roi.resize((new_width,new_height),Image.Resampling.LANCZOS)
                expected_pixels=np.zeros((canvas_height,canvas_width,3),dtype=np.uint8)
                expected_pixels[top:top+new_height,left:left+new_width]=np.asarray(resized)
                if not np.array_equal(expected_pixels,np.asarray(crop)):
                    raise ValueError("Pixel crop/padding không khớp ROI và resize giữ tỉ lệ.")
        return {"path":row["path"],"valid":True,"roundtrip_max_pixel_error":max_error,"error":""}
    except Exception as error:
        return {"path":row["path"],"valid":False,"roundtrip_max_pixel_error":0,"error":f"{type(error).__name__}: {error}"}


def validate_all(root,results,eda_dir,workers=8):
    root,results,eda_dir=root.resolve(),results.resolve(),eda_dir.resolve()
    manifest=read_csv(root/"export_manifest.csv")
    labels=read_csv(results/"derived_labels.csv")
    selected=labels[labels.decision.eq("keep")]
    if set(manifest.path)!=set(selected.path) or not manifest.path.is_unique or not manifest.image_id.is_unique:
        raise ValueError("Đầu ra thiếu/thừa hoặc lặp ảnh so với quyết định giữ.")
    if not manifest.normalized_text.eq(manifest.plate_text.str.upper()).all():
        raise ValueError("Chuẩn hóa đã thay đổi thứ khác ngoài chữ hoa.")
    if not manifest.split.isin(["train","val","test"]).all():
        raise ValueError("Tập ảnh xuất không hợp lệ.")
    if manifest.group_review_reasons.ne("").any():
        raise ValueError("Xuất nhầm nhóm đang cần kiểm tra.")
    expected=selected.set_index("path")
    actual=manifest.set_index("path")
    for key in ["normalized_text","plate_text","split","group_id","sha256","pixel_sha256","dhash","a","b","c","d"]:
        if not actual[key].eq(expected.loc[actual.index,key]).all():
            raise ValueError(f"Manifest thay đổi trường đã duyệt: {key}")
    for field in ["path","normalized_text","group_id","sha256","pixel_sha256"]:
        if manifest.groupby(field).split.nunique().gt(1).any():
            raise ValueError(f"Giao nhau giữa các tập theo {field}.")
    pairs=read_csv(eda_dir/"suspected_duplicate_hash_pairs.csv")
    hash_splits=manifest.groupby("dhash").split.agg(set).to_dict()
    for row in pairs.to_dict("records"):
        if len(hash_splits.get(row["dhash_a"],set())|hash_splits.get(row["dhash_b"],set()))>1:
            raise ValueError("Cạnh dHash bị chia khác tập.")
    # Không chỉ đếm file: so tập đường dẫn đầy đủ, phát hiện cả file thừa cũ.
    expected_files=set(manifest.yolo_image)|set(manifest.yolo_label)|set(manifest.crop_path)
    actual_files={path.relative_to(root).as_posix() for directory in [root/"yolo"/"images",root/"yolo"/"labels",root/"crnn"/"one_line",root/"crnn"/"two_lines"]
                  for path in directory.rglob("*") if path.is_file() and path.suffix.lower() not in {".csv",".json"}}
    if actual_files!=expected_files:
        raise ValueError("Có ảnh/nhãn/crop thiếu hoặc thừa trong thư mục đầu ra.")
    yaml=(root/"yolo"/"dataset.yaml").read_text(encoding="utf-8")
    required=[f'path: "{(root/"yolo").as_posix()}"',"train: images/train","val: images/val","test: images/test","nc: 1","  0: license_plate"]
    if any(line not in yaml.splitlines() for line in required):
        raise ValueError("dataset.yaml sai đường dẫn hoặc class.")
    if len(read_csv(root/"crnn"/"manifest.csv"))!=len(manifest):
        raise ValueError("Manifest CRNN thiếu ảnh.")
    for split in ["train","val","test"]:
        subset=manifest[manifest.split.eq(split)]
        for relative,expected_subset in [(f"crnn/{split}.csv",subset),
            (f"crnn/one_line/{split}.csv",subset[subset.layout.eq("one_line")]),
            (f"crnn/two_lines/{split}.csv",subset[subset.layout.eq("two_lines")])]:
            mapping=read_csv(root/relative)
            if set(mapping.path)!=set(expected_subset.path):
                raise ValueError("Ánh xạ crop theo split/layout sai.")
    ready=manifest.sequence_training_ready
    if not ready.eq(manifest.layout.eq("one_line")).all():
        raise ValueError("Crop hai dòng bị đánh dấu sẵn huấn luyện khi chưa xác minh thứ tự.")
    train_one=manifest[manifest.split.eq("train")&manifest.layout.eq("one_line")]
    charset=set(json.loads((root/"crnn"/"one_line"/"charset_train.json").read_text(encoding="utf-8"))["characters"])
    if charset!=set("".join(train_one.normalized_text)):
        raise ValueError("Charset không được lấy đúng từ train một dòng.")
    unseen={split:sorted(set("".join(manifest[manifest.split.eq(split)&ready].normalized_text))-charset) for split in ["val","test"]}
    print(f"Kiểm tra lại {len(manifest):,} ảnh YOLO và crop CRNN từ file thật...",flush=True)
    checks=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number,check in enumerate(pool.map(lambda row:validate_one(row,root),manifest.to_dict("records")),start=1):
            checks.append(check)
            if number%2000==0 or number==len(manifest):
                print(f"Đã kiểm tra đầu ra {number:,}/{len(manifest):,}",flush=True)
    checked=pd.DataFrame(checks)
    checked.to_csv(results/"validation_checks.csv",index=False,encoding="utf-8-sig")
    errors=checked[~checked.valid]
    report={"valid":len(errors)==0,"checked_yolo_images":len(manifest),"checked_crnn_crops":len(manifest),"errors":len(errors),
            "max_bbox_roundtrip_pixel_error":float(checked.roundtrip_max_pixel_error.max()),"split_overlap":0,
            "dhash_cross_split_edges":0,"unseen_one_line_eval_characters":unseen,
            "one_line_sequence_ready":int(ready.sum()),"two_line_crops_pending_reading_order":int((~ready).sum())}
    (results/"validation_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    if len(errors):
        errors.to_csv(results/"validation_errors.csv",index=False,encoding="utf-8-sig")
        raise ValueError(f"{len(errors)} lỗi validation; xem validation_errors.csv.")
    return report


def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=PROJECT_ROOT/"data"/"processed")
    parser.add_argument("--results-dir",type=Path,default=PROJECT_ROOT/"results"/"preprocessing")
    parser.add_argument("--eda-dir",type=Path,default=PROJECT_ROOT/"results"/"eda")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    print(json.dumps(validate_all(args.output_dir,args.results_dir,args.eda_dir,args.workers),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
