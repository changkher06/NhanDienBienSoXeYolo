"""Làm sạch có truy vết, chia nhóm và xuất YOLO/CRNN; không sửa nguồn.

Chạy thử quyết định: python src/prepare_dataset.py --plan-only
Xuất đầy đủ:       python src/prepare_dataset.py
Kiểm tra riêng:    python src/validate_prepared_dataset.py
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from inspect_dataset import file_signature, markdown_table, parse_label
from review_bounding_boxes import source_from_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
RATIOS = np.array([0.70, 0.15, 0.15])
LAYOUTS = {"one_row": "one_line", "two_rows": "two_lines", "two_rows_label_xe_may": "two_lines"}
CANVASES = {"one_line": (320, 32), "two_lines": (320, 64)}
POLICY_VERSION = "1.0"


def csv_read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={
        "path": str, "plate_text": str, "sha256": str, "pixel_sha256": str,
        "dhash": str, "dhash_a": str, "dhash_b": str,
    })


def csv_write(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


class UnionFind:
    """Bao đóng bắc cầu: cùng biển số hoặc liên hệ trùng luôn ở cùng tập."""

    def __init__(self, count):
        self.parent = list(range(count))
        self.size = [1] * count

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first, second):
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def yolo_box(a, b, c, d, width, height):
    if not (width > 0 and height > 0 and 0 <= a < c <= width and 0 <= b < d <= height):
        raise ValueError("BBox xyxy không hợp lệ; không tự clip tọa độ.")
    result = ((a+c)/(2*width), (b+d)/(2*height), (c-a)/width, (d-b)/height)
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in result):
        raise ValueError("Tọa độ YOLO ngoài [0,1].")
    return result


def padded_crop(image, box, canvas):
    """Crop nguyên biển, resize giữ tỉ lệ; không xoay, ghép hay tách dòng."""
    crop = image.crop(box).convert("RGB")
    width, height = canvas
    scale = min(width/crop.width, height/crop.height)
    resized_width = max(1, min(width, round(crop.width*scale)))
    resized_height = max(1, min(height, round(crop.height*scale)))
    resized = crop.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    left, top = 0, (height-resized_height)//2
    padded = Image.new("RGB", canvas, (0,0,0))
    padded.paste(resized, (left,top))
    return padded, {"crop_width": crop.width, "crop_height": crop.height,
                    "canvas_width": width, "canvas_height": height,
                    "resized_width": resized_width, "resized_height": resized_height,
                    "pad_left": left, "pad_top": top, "resize_scale": scale}


def add_initial_flags(frame, eda_dir, notes_path):
    """Ngưỡng sàng lọc bảo thủ; cờ nghi ngờ không đồng nghĩa nhãn chắc chắn sai."""
    flags = [set() for _ in range(len(frame))]
    frame["normalized_text"] = frame.plate_text.str.upper()
    frame["layout"] = frame.folder.map(LAYOUTS).fillna("unknown")
    frame["bbox_visual_status"] = "not_individually_reviewed"
    frame["manual_observed_text"] = ""
    ratio = (frame.c-frame.a)/(frame.d-frame.b)
    masks = {
        "unreadable_or_unparsed": ~frame.readable | ~frame.filename_label_ok,
        "text_not_ascii_alphanumeric": ~frame.normalized_text.str.fullmatch(r"[A-Z0-9]+"),
        "rare_text_length_eda": ~frame.normalized_text.str.len().between(7,9),
        "invalid_xyxy": ~((frame.a >= 0) & (frame.b >= 0) & (frame.a < frame.c) & (frame.b < frame.d) & (frame.c <= frame.width) & (frame.d <= frame.height)),
        "one_line_aspect_needs_review": frame.layout.eq("one_line") & ((ratio < 2) | (ratio > 10)),
        "two_line_aspect_needs_review": frame.layout.eq("two_lines") & ((ratio < .5) | (ratio > 2.5)),
        "bbox_within_5px_of_source_border": (frame.a <= 5) | (frame.b <= 5) | (frame.c >= frame.width-5) | (frame.d >= frame.height-5),
        "portrait_orientation_unverified": frame.height > frame.width,
        "nonidentity_exif_orientation": ~frame.exif_orientation.eq(1),
        "unknown_layout": frame.layout.eq("unknown"),
    }
    for name, mask in masks.items():
        for index in frame.index[mask]:
            flags[index].add(name)
    by_path = dict(zip(frame.path, frame.index))
    manual = eda_dir / "manual_label_review.csv"
    if manual.is_file():
        for row in csv_read(manual).to_dict("records"):
            if row["path"] not in by_path:
                raise ValueError("Ghi chú EDA tham chiếu ảnh ngoài thống kê.")
            index = by_path[row["path"]]
            if frame.at[index,"sha256"] != row["sha256"] or frame.at[index,"plate_text"] != row["filename_text"]:
                raise ValueError("Ghi chú kiểm tra EDA không còn khớp nguồn.")
            frame.at[index,"manual_observed_text"] = row["observed_text"]
            flags[index].add("eda_manual_label_mismatch")
    if notes_path.is_file():
        for row in csv_read(notes_path).to_dict("records"):
            if row["path"] not in by_path:
                raise ValueError("Ghi chú bbox không thuộc dataset đang chuẩn bị.")
            index = by_path[row["path"]]
            current = frame.loc[index]
            if current.sha256 != row["sha256"] or any(int(current[k]) != int(row[k]) for k in "abcd"):
                raise ValueError("Ghi chú bbox đã cũ hoặc tọa độ đã thay đổi.")
            frame.at[index,"bbox_visual_status"] = row["bbox_visual_status"]
            if row["bbox_visual_status"] != "bbox_visible_in_xyxy" or row["issue"]:
                flags[index].add("additional_visual_review:" + (row["issue"] or row["bbox_visual_status"]))
    return flags


def build_groups_and_decisions(frame, flags, pairs):
    """dHash chỉ nối nhóm chia tập; không dùng nó để loại hoặc đổi nhãn."""
    graph = UnionFind(len(frame))
    decisions, redundant = [], set()
    for key in ["normalized_text", "sha256", "pixel_sha256"]:
        for digest, positions in frame.groupby(key, sort=True).indices.items():
            if digest == "":
                continue
            members = list(positions)
            for other in members[1:]:
                graph.union(members[0],other)
            if key == "normalized_text" or len(members) < 2:
                continue
            group = frame.loc[members]
            conflict = group.normalized_text.nunique() > 1 or len(group[["a","b","c","d"]].drop_duplicates()) > 1
            ordered = group.sort_values("path")
            for order, (index,row) in enumerate(ordered.iterrows()):
                decision = "needs_review" if conflict else ("keep" if order==0 else "drop_redundant_derived_copy")
                if conflict:
                    flags[index].add("exact_content_has_conflicting_text_or_bbox")
                elif order:
                    redundant.add(index)
                decisions.append({"relation":key,"relation_id":digest,"path":row.path,"other_path":"",
                                  "decision":decision,"normalized_text":row.normalized_text,
                                  "bbox":f"{row.a},{row.b},{row.c},{row.d}","hamming_distance":"",
                                  "reason":"same_content_different_annotation" if conflict else "same_content_same_annotation"})
    hash_members = frame.groupby("dhash").indices
    near_indices = set()
    for row in pairs.to_dict("records"):
        left,right = list(hash_members[row["dhash_a"]]),list(hash_members[row["dhash_b"]])
        if (int(row["dhash_a"],16)^int(row["dhash_b"],16)).bit_count() != int(row["hamming_distance"]):
            raise ValueError("Khoảng cách dHash trong EDA không khớp.")
        members=left+right
        for other in members[1:]:
            graph.union(members[0],other)
        near_indices.update(members)
        decisions.append({"relation":"dhash_candidate","relation_id":row["dhash_a"]+":"+row["dhash_b"],
                          "path":row["example_a"],"other_path":row["example_b"],
                          "decision":"keep_both_grouped_for_split","normalized_text":"","bbox":"",
                          "hamming_distance":row["hamming_distance"],"reason":"candidate_only_not_duplicate_proof"})
    components = defaultdict(list)
    for index in frame.index:
        components[graph.find(index)].append(index)
    group_ids = [""] * len(frame)
    group_reasons = [""] * len(frame)
    final_decisions = ["keep"] * len(frame)
    review_statuses = ["automated_checks_passed_not_all_manually_verified"] * len(frame)
    paths = frame.path.tolist()
    frame["direct_review_reasons"] = [";".join(sorted(value)) for value in flags]
    frame["dhash_candidate"] = frame.index.isin(near_indices)
    for members in components.values():
        identity = "\n".join(sorted(paths[index] for index in members))
        group_id = "g_"+hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        reasons = sorted(set().union(*(flags[index] for index in members)))
        for index in members:
            group_ids[index] = group_id
            if reasons:
                final_decisions[index] = "needs_review"
                review_statuses[index] = "quarantined_group_contains_unresolved_review"
                group_reasons[index] = ";".join(reasons)
    for index in redundant:
        if final_decisions[index] == "keep":
            final_decisions[index] = "drop_redundant_derived_copy"
    frame["group_id"] = group_ids
    frame["group_review_reasons"] = group_reasons
    frame["decision"] = final_decisions
    frame["review_status"] = review_statuses
    decision_frame = pd.DataFrame(decisions, columns=["relation","relation_id","path","other_path","decision","normalized_text","bbox","hamming_distance","reason"])
    # Quyết định cuối sau bao đóng có thể chặt hơn quyết định tại từng quan hệ.
    final_by_path=frame.set_index("path").decision.to_dict()
    decision_frame["final_path_decision"] = decision_frame.path.map(final_by_path)
    return decision_frame


def assign_group_splits(frame, seed):
    """Chia nhóm nguyên vẹn, cân bằng đồng thời ba thư mục theo 70/15/15."""
    frame["split"] = "review"
    frame.loc[frame.decision.eq("drop_redundant_derived_copy"),"split"] = "excluded_redundant"
    keep = frame[frame.decision.eq("keep")]
    folders = sorted(keep.folder.unique())
    grouped = pd.crosstab(keep.group_id,keep.folder).reindex(columns=folders,fill_value=0)
    target=RATIOS[:,None]*grouped.sum().to_numpy()[None,:]
    current=np.zeros_like(target,dtype=float)
    rng=random.Random(seed)
    items=list(grouped.iterrows())
    rng.shuffle(items)
    items.sort(key=lambda item:-int(item[1].sum()))
    assignment={}
    for group_id,counts in items:
        vector=counts.to_numpy(dtype=float)
        costs=[]
        for split in range(3):
            candidate=current.copy()
            candidate[split]+=vector
            costs.append(float(np.sum((candidate-target)**2/np.maximum(target,1))))
        destination=min(range(3),key=lambda split:(costs[split],current[split].sum(),split))
        current[destination]+=vector
        assignment[group_id]=SPLITS[destination]
    frame.loc[keep.index,"split"]=keep.group_id.map(assignment)
    return assignment


def overlap_checks(frame, pairs):
    keep=frame[frame.decision.eq("keep")]
    rows=[]
    for first,second in [("train","val"),("train","test"),("val","test")]:
        left,right=keep[keep.split.eq(first)],keep[keep.split.eq(second)]
        for field in ["path","normalized_text","group_id","sha256","pixel_sha256"]:
            overlap=set(left[field])&set(right[field])
            rows.append({"split_a":first,"split_b":second,"key":field,"overlap_count":len(overlap)})
            if overlap:
                raise ValueError(f"Giao nhau giữa {first}/{second}: {field}")
    hash_splits=keep.groupby("dhash").split.agg(set).to_dict()
    cross=0
    for row in pairs.to_dict("records"):
        cross += int(len(hash_splits.get(row["dhash_a"],set())|hash_splits.get(row["dhash_b"],set())) > 1)
    if cross:
        raise ValueError("Cặp dHash nghi ngờ nằm khác tập.")
    rows.append({"split_a":"all","split_b":"all","key":"dhash_candidate_edges","overlap_count":cross})
    return pd.DataFrame(rows)


def split_statistics(frame):
    keep=frame[frame.decision.eq("keep")]
    rows=[]
    for split in SPLITS:
        subset=keep[keep.split.eq(split)]
        rows.append({"split":split,"data_group":"ALL","layout":"ALL","images":len(subset),"groups":subset.group_id.nunique(),
                     "one_line":int(subset.layout.eq("one_line").sum()),"two_lines":int(subset.layout.eq("two_lines").sum()),
                     "fraction_of_kept":len(subset)/max(len(keep),1),"target_fraction":float(RATIOS[SPLITS.index(split)])})
        for folder,group in subset.groupby("folder",sort=True):
            rows.append({"split":split,"data_group":folder,"layout":group.layout.iloc[0],"images":len(group),"groups":group.group_id.nunique(),
                         "one_line":int(group.layout.eq("one_line").sum()),"two_lines":int(group.layout.eq("two_lines").sum()),
                         "fraction_of_kept":len(group)/max(int(keep.folder.eq(folder).sum()),1),"target_fraction":float(RATIOS[SPLITS.index(split)])})
    return pd.DataFrame(rows)


def create_review_queue(frame):
    queue=frame[~frame.decision.eq("keep")|frame.dhash_candidate].copy()
    queue["blocks_training"]=~queue.decision.eq("keep")
    queue["review_priority"]=4
    queue.loc[queue.direct_review_reasons.str.contains("rare_text_length"),"review_priority"]=2
    queue.loc[queue.direct_review_reasons.str.contains("exact_content_has_conflicting"),"review_priority"]=1
    queue.loc[queue.direct_review_reasons.str.contains("eda_manual|additional_visual",regex=True),"review_priority"]=0
    queue["review_note"]=""
    queue.loc[queue.dhash_candidate&~queue.blocks_training,"review_note"]="dHash candidate only; kept, same split, no automatic deduplication"
    return queue.sort_values(["review_priority","blocks_training","group_id","path"],ascending=[True,False,True,True])


def select_yolo_samples(frame):
    keep=frame[frame.decision.eq("keep")].copy()
    keep["bbox_area"]=(keep.c-keep.a)*(keep.d-keep.b)
    selected=[]
    for _,group in keep.groupby("folder",sort=True):
        candidates=[group.bbox_area.idxmin(),group.bbox_area.idxmax()]
        candidates+=list(group.sample(min(8,len(group)),random_state=72).index)
        selected+=list(dict.fromkeys(candidates))[:8]
    return frame.loc[selected]


def draw_yolo_samples(frame, source, prepared, results, from_export=False):
    selected=select_yolo_samples(frame)
    figure,axes=plt.subplots(6,4,figsize=(20,24),constrained_layout=True)
    manifest=[]
    for axis,row in zip(axes.flat,selected.to_dict("records")):
        if from_export:
            image_path=prepared/row["yolo_image"]
            line=(prepared/row["yolo_label"]).read_text(encoding="utf-8").split()
            xc,yc,bw,bh=map(float,line[1:])
        else:
            image_path=source/row["path"]
            xc,yc,bw,bh=yolo_box(*(row[key] for key in "abcd"),row["width"],row["height"])
        with Image.open(image_path) as image:
            axis.imshow(image)
            x1,y1=(xc-bw/2)*image.width,(yc-bh/2)*image.height
            width,height=bw*image.width,bh*image.height
            axis.add_patch(Rectangle((x1,y1),width,height,fill=False,edgecolor="lime",linewidth=2))
            inset=axis.inset_axes([.53,.01,.46,.26])
            inset.imshow(image.crop((round(x1),round(y1),round(x1+width),round(y1+height))))
            inset.axis("off")
        axis.set_title(f"{row['folder']} | {row['split']} | {row['normalized_text']}",fontsize=8)
        axis.axis("off")
        manifest.append({"path":row["path"],"split":row["split"],"normalized_text":row["normalized_text"],"xc":xc,"yc":yc,"width":bw,"height":bh})
    for axis in list(axes.flat)[len(selected):]:
        axis.axis("off")
    figure.suptitle("YOLO: boxes reconstructed from exported labels" if from_export else "YOLO conversion preview before export",fontsize=14)
    figure.savefig(results/"yolo_samples.png",dpi=130)
    figure.savefig(results/"yolo_samples_preview.jpg",dpi=80)
    plt.close(figure)
    csv_write(pd.DataFrame(manifest),results/"yolo_sample_manifest.csv")


def export_one(row, source, output):
    """Một lần đọc nguồn: xác minh SHA rồi copy byte và tạo crop dẫn xuất."""
    receipt={"path":row["path"],"source_sha256":row["sha256"],"status":"verified_held_for_review","error":"",
             "yolo_image_sha256":"","crop_sha256":""}
    try:
        path=(source/row["path"]).resolve()
        if not path.is_relative_to(source):
            raise ValueError("Đường dẫn nguồn nằm ngoài dataset.")
        data=path.read_bytes()
        if len(data)!=int(row["file_bytes"]) or hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError("Nội dung nguồn khác EDA; dừng dùng thống kê cũ.")
        if row["decision"]!="keep":
            return receipt
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.size!=(int(row["width"]),int(row["height"])) or image.getexif().get(274,1)!=1:
                raise ValueError("Kích thước/orientation nguồn không khớp thống kê.")
            coords=yolo_box(*(int(row[key]) for key in "abcd"),image.width,image.height)
            label="0 "+" ".join(f"{value:.10f}" for value in coords)+"\n"
            crop,resize_info=padded_crop(image,tuple(int(row[key]) for key in "abcd"),CANVASES[row["layout"]])
            buffer=io.BytesIO()
            crop.save(buffer,format="PNG",compress_level=3)
            crop_data=buffer.getvalue()
        (output/row["yolo_image"]).write_bytes(data)
        (output/row["yolo_label"]).write_text(label,encoding="utf-8")
        (output/row["crop_path"]).write_bytes(crop_data)
        receipt.update(status="exported",yolo_image_sha256=hashlib.sha256(data).hexdigest(),crop_sha256=hashlib.sha256(crop_data).hexdigest(),**resize_info)
    except Exception as error:
        receipt.update(status="error",error=f"{type(error).__name__}: {error}")
    return receipt


def build_plan(eda_dir, notes, results, seed):
    # Đọc cả inventory trùng của EDA và kiểm tra lại từ các cột hash từng ảnh.
    frame=csv_read(eda_dir/"dataset_statistics.csv")
    inventory=csv_read(eda_dir/"duplicate_groups.csv")
    pairs=csv_read(eda_dir/"suspected_duplicate_hash_pairs.csv")
    if not frame.path.is_unique:
        raise ValueError("Thống kê có đường dẫn ảnh lặp.")
    for row in frame[["path","plate_text","a","b","c","d"]].to_dict("records"):
        original=parse_label(Path(row["path"]),documented=True)
        if not original["filename_label_ok"] or original["plate_text"]!=row["plate_text"] or any(original[k]!=int(row[k]) for k in "abcd"):
            raise ValueError("Nhãn EDA không còn khớp tên file gốc; cần bảng hiệu chỉnh được xác nhận riêng.")
    for row in inventory.to_dict("records"):
        key="sha256" if row["kind"]=="file_sha256" else "pixel_sha256"
        match=frame[frame.path.eq(row["path"])]
        if len(match)!=1 or match.iloc[0][key]!=row["hash"]:
            raise ValueError("Inventory trùng của EDA không khớp CSV thống kê.")
    flags=add_initial_flags(frame,eda_dir,notes)
    decisions=build_groups_and_decisions(frame,flags,pairs)
    assign_group_splits(frame,seed)
    frame["image_id"]=frame.path.map(lambda path:hashlib.sha256(path.encode("utf-8")).hexdigest()[:20])
    if not frame.image_id.is_unique:
        raise ValueError("ID ảnh dẫn xuất bị trùng.")
    frame["yolo_image"]=""
    frame["yolo_label"]=""
    frame["crop_path"]=""
    for index,row in frame[frame.decision.eq("keep")].iterrows():
        frame.at[index,"yolo_image"]=f"yolo/images/{row.split}/{row.image_id}{row.extension}"
        frame.at[index,"yolo_label"]=f"yolo/labels/{row.split}/{row.image_id}.txt"
        frame.at[index,"crop_path"]=f"crnn/{row.layout}/{row.split}/{row.image_id}.png"
    frame["sequence_training_ready"]=frame.decision.eq("keep")&frame.layout.eq("one_line")
    frame["reading_order_status"]=np.where(frame.layout.eq("one_line"),"single_line_original_sequence","two_line_order_not_individually_verified")
    csv_write(frame,results/"derived_labels.csv")
    csv_write(create_review_queue(frame),results/"label_review.csv")
    csv_write(decisions,results/"duplicate_decisions.csv")
    statistics=split_statistics(frame)
    csv_write(statistics,results/"split_statistics.csv")
    csv_write(overlap_checks(frame,pairs),results/"split_overlap.csv")
    return frame,pairs,statistics


def write_report(frame,statistics,results,output,summary):
    keep=frame[frame.decision.eq("keep")]
    direct=Counter(reason for text in frame.direct_review_reasons if text for reason in text.split(";"))
    counts=pd.DataFrame(sorted(direct.items()),columns=["reason","direct_images"])
    relations=csv_read(results/"duplicate_decisions.csv")
    duplicate_rows=[]
    for relation,group in relations.groupby("relation",sort=True):
        duplicate_rows.append({"relation":relation,"groups_or_candidate_pairs":group.relation_id.nunique(),
                               "decision":",".join(sorted(group.decision.unique())),"decision_records":len(group)})
    validation=summary.get("validation",{})
    checked_yolo=f"{validation['checked_yolo_images']:,}" if "checked_yolo_images" in validation else "chưa chạy"
    checked_crops=f"{validation['checked_crnn_crops']:,}" if "checked_crnn_crops" in validation else "chưa chạy"
    text=f"""# Làm sạch và chuẩn bị dataset YOLO + CRNN

## Kết quả

- Ảnh đầu vào: **{len(frame):,}**. Qua bộ lọc để xuất: **{len(keep):,}**.
- Tạm giữ để duyệt toàn nhóm: **{int(frame.decision.eq('needs_review').sum()):,}** ảnh; loại bản sao dẫn xuất có nhãn/hộp giống hệt: **{int(frame.decision.eq('drop_redundant_derived_copy').sum()):,}** ảnh. Tất cả ảnh nguồn được giữ nguyên.
- Có cờ cần duyệt trực tiếp: **{int(frame.direct_review_reasons.ne('').sum()):,}** ảnh; tạm giữ thêm do cùng thành phần liên thông: **{int((frame.decision.eq('needs_review') & frame.direct_review_reasons.eq('')).sum()):,}** ảnh.
- Trạng thái: `{summary['status']}`. Đầu ra: `{output.as_posix()}`.
- Chỉ viết hoa chuỗi filename; không tự sửa ký tự, không dùng chuỗi đọc trực quan của EDA để thay nhãn.
- "Hợp lệ" là đạt các kiểm tra tự động và không thuộc nhóm đang có nghi vấn đã biết; **không khẳng định đã duyệt thủ công mọi nhãn/bbox**.

{markdown_table(statistics[statistics.data_group.eq('ALL')])}

Phân bố chi tiết:

{markdown_table(statistics[~statistics.data_group.eq('ALL')])}

Số nhóm theo từng thư mục có thể chồng lấp vì một thành phần chứa ảnh từ nhiều thư mục; không cộng cột `groups` giữa các thư mục để suy ra tổng nhóm.

## Kiểm tra nhãn và bbox

- Dùng `xyxy` theo yêu cầu; đã xem thêm {int(frame.bbox_visual_status.ne('not_individually_reviewed').sum())} ảnh nguồn đa dạng vị trí/diện tích/tỉ lệ/nhóm, gồm ảnh lớn nhất và ảnh xoay dọc. Xem `bbox_review_*.jpg`, `bbox_review_candidates.csv` và `src/preprocessing_visual_review.csv`.
- Phát hiện hộp chỉ chứa một phần ký tự, tọa độ không khớp ảnh dọc và biển một dòng trong thư mục hai dòng. Giữ nguyên nhóm/box gốc, đưa vào danh sách duyệt; không tự xoay ảnh hay đổi loại biển.
- Bộ lọc bảo thủ: chuỗi chỉ gồm A–Z/0–9; độ dài 7–9 theo phân bố phổ biến EDA; hộp có diện tích dương/nằm trong ảnh; EXIF orientation=1; không phải ảnh dọc chưa xác minh; cách biên nguồn trên 5 px.
- Sàng lọc thêm tỉ lệ hộp: nhóm một dòng ngoài [2,10], hai dòng ngoài [0.5,2.5] cần duyệt. Đây là heuristic chất lượng dựa vào các mẫu đã xem, **không phải quy định pháp lý hoặc kết luận mọi ngoại lệ đều sai**. Có thể tạm giữ ảnh đúng ở góc nhìn khó; ngưỡng nằm trong mã và cần người dùng quyết định khi mở rộng tập.
- 7 nhãn EDA đã ghi nhận không khớp ảnh luôn được giữ để duyệt. Nhãn ngắn/dài và tất cả nhóm trùng có khác chuỗi hoặc khác box cũng được giữ.
- `derived_labels.csv` chứa mọi ảnh: path nguồn, chuỗi gốc/viết hoa, a/b/c/d, folder/layout, trạng thái duyệt, lý do trực tiếp/lý do nhóm, group_id và split. `label_review.csv` là hàng đợi ưu tiên; cột `blocks_training` phân biệt vấn đề chặn xuất và gợi ý dHash không chặn.

Các cờ trực tiếp (có thể chồng lấp, không cộng để suy ra tổng ảnh):

{markdown_table(counts)}

## Trùng lặp và chia tập

{markdown_table(pd.DataFrame(duplicate_rows))}

- Hai hàng SHA/pixel có thể là cùng ảnh, không cộng số nhóm/ảnh giữa chúng. `dhash_candidate` đếm cặp hash EDA, có bao gồm trùng chính xác.
- Kiểm tra SHA-256 thực tế của **tất cả ảnh nguồn** so với EDA trước khi dùng/ghi bản sao. Trạng thái kiểm tra từng file trong `source_verification.csv`.
- Với cùng SHA/pixel hash nhưng khác chuỗi hoặc box, giữ toàn bộ thông tin và chặn nhóm để duyệt. Chỉ bản sao có cùng nội dung, cùng chuỗi viết hoa và tọa độ giống hệt mới đủ điều kiện bỏ khỏi đầu ra; không xóa nguồn.
- dHash không được dùng để kết luận trùng, sửa nhãn hay tự động xóa ảnh. Chỉ nối các ứng viên cùng tập để hạn chế rò rỉ; `duplicate_decisions.csv` lưu quyết định từng quan hệ.
- Ảnh mang cờ ứng viên dHash vẫn được giữ sau bộ lọc: **{int((frame.dhash_candidate & frame.decision.eq('keep')).sum()):,}**. Việc tạm giữ các ứng viên khác dựa trên vấn đề của thành phần liên thông, không chỉ dựa vào dHash.
- Chia theo thành phần liên thông của chuỗi viết hoa + SHA + pixel hash + các cạnh dHash EDA. Nếu một thành phần có bất kỳ vấn đề chặn nào thì **tạm giữ toàn thành phần**, kể cả các ảnh khác chưa có lỗi trực tiếp. Cách làm này bảo thủ và có thể giữ thêm ảnh đúng do dHash dương tính giả.
- Mục tiêu **70/15/15**, seed **{summary['seed']}**; chia nguyên nhóm, tối ưu phân bố ba thư mục. Tỷ lệ có thể lệch nhẹ vì không bẻ nhóm.
- Đã kiểm tra giao nhau path, chuỗi viết hoa, group_id, SHA, pixel hash và mọi cạnh dHash giữa ba tập: xem `split_overlap.csv`. Mọi số giao nhau phải bằng **0**.
- Không có metadata xe/camera/phiên chụp; nhãn sai chưa biết hoặc các alias chưa xác minh vẫn có thể làm bỏ sót quan hệ. Không khẳng định độc lập tuyệt đối theo xe/phiên chụp ngoài các tiêu chí đã kiểm tra.

## YOLO

- `yolo/images/train|val|test`, `yolo/labels/train|val|test`, `yolo/dataset.yaml`.
- Một class: `0: license_plate`. Mỗi ảnh một hộp nguồn; không tạo nhãn cho biển khác trong nền khi dataset chưa cung cấp.
- Công thức: `xc=(a+c)/(2W)`, `yc=(b+d)/(2H)`, `bw=(c-a)/W`, `bh=(d-b)/H`. Kiểm tra 0–1, diện tích dương, mép hộp hợp lệ và chuyển ngược về đúng xyxy.
- Ghi 10 chữ số thập phân. Ảnh YOLO là bản sao byte độc lập, **không hardlink/symlink** với nguồn.
- `yolo_samples.png` hiển thị {len(select_yolo_samples(frame))} ảnh, dựng hộp từ các file nhãn YOLO đã ghi; đường dẫn/chỉ số trong `yolo_sample_manifest.csv`.
- Định dạng đối chiếu tài liệu chính thức: [Ultralytics detection datasets](https://docs.ultralytics.com/datasets/detect/).

![Kiểm tra YOLO](yolo_samples.png)

## CRNN

- Crop từ hộp đã kiểm tra hình học của những ảnh qua bộ lọc; mức duyệt trực quan từng ảnh nằm trong `bbox_visual_status`, không tự gán trạng thái đã duyệt tay cho cả tập.
- Một dòng: RGB **320×32**. Hai dòng: RGB **320×64**. Resize đồng nhất theo tỉ lệ, pad đen bên phải/giữa chiều dọc, không kéo giãn về hình dạng cố định. Kích thước/scale/padding thực tế ghi trong manifest.
- `crnn/manifest.csv` và CSV từng split/layout ánh xạ crop, chuỗi nguồn/viết hoa, bbox, nhóm và split. Crop giữ nguyên bố cục vật lý; không ghép hai dòng, không tách chuỗi theo vị trí ký tự.
- Các cột `yolo_image`, `yolo_label`, `crop_path` tính tương đối từ **gốc thư mục dẫn xuất** `{output.as_posix()}`, không tính từ thư mục chứa CSV; cột `path` là đường dẫn tương đối từ dataset nguồn ghi trong `run_summary.json`.
- Crop một dòng qua bộ lọc: **{int(keep.layout.eq('one_line').sum()):,}**, `sequence_training_ready=True` ở mức dữ liệu đầu vào; còn cần chọn kiến trúc/độ dài đầu ra CTC trước huấn luyện.
- Crop hai dòng lưu riêng: **{int(keep.layout.eq('two_lines').sum()):,}**, `sequence_training_ready=False`. Chuỗi filename được giữ để truy vết nhưng **chưa xuất chúng như dữ liệu sẵn huấn luyện CRNN một dòng** vì thứ tự đọc hai dòng chưa được xác minh đầy đủ.
- `crnn/one_line/charset_train.json` lấy từ train một dòng; kiểm tra ký tự mới ở val/test nằm trong báo cáo validation. Không tự thêm/chỉnh ký tự ở tập đánh giá.

## Kiểm tra tự động và tính toàn vẹn

- Lượt kiểm tra cuối: **{checked_yolo} ảnh YOLO** và **{checked_crops} crop**; lỗi: **{validation.get('errors','chưa chạy')}**.
- Seed/policy/config, hash đầu vào EDA và kết quả nguồn: `run_summary.json`.
- `python src/validate_prepared_dataset.py`: kiểm tra mọi ảnh YOLO/crop, SHA bản sao, label normalized, round-trip bbox, crop không méo ngoài sai số làm tròn pixel, padding, ánh xạ và giao nhau tập; kết quả tại `validation_report.json`.
- So danh sách file/size/mtime của nguồn trước và sau, đồng thời đã đối chiếu SHA từng ảnh với EDA. Không ghi vào dataset gốc.
- Chưa augmentation, chưa huấn luyện YOLO hoặc CRNN.

## Phần còn cần quyết định

Duyệt `label_review.csv` theo ưu tiên 0/1 trước: các lỗi trực quan và nhóm trùng có khác nhãn/box. Tạo bảng hiệu chỉnh được xác nhận riêng nếu muốn đưa ảnh trở lại; không sửa nguồn. Tiếp đến duyệt ngoại lệ độ dài/tỉ lệ/biên/ảnh dọc và xác minh bố cục/thứ tự biển hai dòng. Không coi các heuristic này là bằng chứng đầy đủ rằng mọi nhãn còn lại đều đúng.
"""
    (results/"preprocessing_report.md").write_text(text,encoding="utf-8")


def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir",type=Path,default=PROJECT_ROOT/"results"/"eda")
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--output-dir",type=Path,default=PROJECT_ROOT/"data"/"processed")
    parser.add_argument("--results-dir",type=Path,default=PROJECT_ROOT/"results"/"preprocessing")
    parser.add_argument("--visual-notes",type=Path,default=PROJECT_ROOT/"src"/"preprocessing_visual_review.csv")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    if not 1<=args.workers<=32:
        parser.error("--workers phải từ 1 đến 32.")
    started=time.perf_counter()
    eda_dir=args.eda_dir.resolve()
    source=args.data_dir.resolve() if args.data_dir else source_from_report(eda_dir)
    output,results=args.output_dir.resolve(),args.results_dir.resolve()
    for destination in [output,results]:
        if destination==source or destination.is_relative_to(source) or source.is_relative_to(destination):
            parser.error("Đầu ra phải nằm ngoài dataset gốc và không chứa dataset gốc.")
    results.mkdir(parents=True,exist_ok=True)
    frame,pairs,statistics=build_plan(eda_dir,args.visual_notes,results,args.seed)
    summary={"status":"plan_only","source":source.as_posix(),"output":output.as_posix(),"seed":args.seed,"policy_version":POLICY_VERSION,
             "input_images":len(frame),"accepted_images":int(frame.decision.eq('keep').sum()),"review_images":int(frame.decision.eq('needs_review').sum()),
             "excluded_redundant":int(frame.decision.eq('drop_redundant_derived_copy').sum()),"created_utc":datetime.now(timezone.utc).isoformat()}
    print(statistics[statistics.data_group.eq("ALL")].to_string(index=False),flush=True)
    if args.plan_only:
        draw_yolo_samples(frame,source,output,results)
        write_report(frame,statistics,results,output,summary)
        (results/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        return
    inputs={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [eda_dir/"dataset_statistics.csv",eda_dir/"duplicate_groups.csv",eda_dir/"suspected_duplicate_hash_pairs.csv",args.visual_notes] if path.is_file()}
    config={"policy":POLICY_VERSION,"seed":args.seed,"source":str(source),"inputs":inputs}
    config_digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode("utf-8")).hexdigest()
    marker=output/".preprocessing_run.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")).get("config_sha256")!=config_digest:
            parser.error("Đầu ra đã có dữ liệu khác cấu hình. Chọn --output-dir mới; không tự xóa/ghi đè dữ liệu khác.")
    output.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps({"config_sha256":config_digest,**config},indent=2),encoding="utf-8")
    for split in SPLITS:
        for directory in [f"yolo/images/{split}",f"yolo/labels/{split}",f"crnn/one_line/{split}",f"crnn/two_lines/{split}"]:
            (output/directory).mkdir(parents=True,exist_ok=True)
    source_files=sorted(path for path in source.rglob("*") if path.is_file())
    before=file_signature(source_files,source)
    receipts=[]
    print(f"Xác minh SHA toàn bộ {len(frame):,} ảnh, xuất bản sao/crop với {args.workers} luồng đọc.",flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        iterator=pool.map(lambda row:export_one(row,source,output),frame.to_dict("records"))
        for number,receipt in enumerate(iterator,start=1):
            receipts.append(receipt)
            if number%1000==0 or number==len(frame):
                print(f"Đã xác minh/xử lý {number:,}/{len(frame):,} ({time.perf_counter()-started:.1f}s)",flush=True)
    receipt_frame=pd.DataFrame(receipts)
    csv_write(receipt_frame,results/"source_verification.csv")
    if receipt_frame.status.eq("error").any():
        errors=receipt_frame[receipt_frame.status.eq("error")]
        csv_write(errors,results/"export_errors.csv")
        raise RuntimeError(f"{len(errors)} lỗi xuất. Xem export_errors.csv; chưa đánh dấu dữ liệu hoàn tất.")
    keep=frame[frame.decision.eq("keep")].merge(receipt_frame,on="path",validate="one_to_one")
    csv_write(keep,output/"export_manifest.csv")
    csv_write(keep,output/"crnn"/"manifest.csv")
    for split in SPLITS:
        subset=keep[keep.split.eq(split)]
        csv_write(subset,output/"crnn"/f"{split}.csv")
        for layout in CANVASES:
            csv_write(subset[subset.layout.eq(layout)],output/"crnn"/layout/f"{split}.csv")
    train_one=keep[keep.split.eq("train")&keep.layout.eq("one_line")]
    charset=sorted(set("".join(train_one.normalized_text)))
    (output/"crnn"/"one_line"/"charset_train.json").write_text(json.dumps({"characters":charset,"ctc_blank_not_in_characters":True},indent=2),encoding="utf-8")
    yaml=f'path: "{(output/"yolo").as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: license_plate\n'
    (output/"yolo"/"dataset.yaml").write_text(yaml,encoding="utf-8")
    draw_yolo_samples(keep,source,output,results,from_export=True)
    after=file_signature(sorted(path for path in source.rglob("*") if path.is_file()),source)
    summary.update(status="exported_pending_validation",source_metadata_unchanged=before==after,source_signature_before=before,source_signature_after=after,
                   source_images_sha256_verified=len(receipts),eda_input_hashes=inputs,config_sha256=config_digest,elapsed_seconds=time.perf_counter()-started)
    if before!=after:
        raise RuntimeError("Dữ liệu nguồn thay đổi trong lúc chạy.")
    (results/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    write_report(frame,statistics,results,output,summary)
    # Validator độc lập đọc lại các file thật, không chỉ kiểm tra dataframe trong bộ nhớ.
    from validate_prepared_dataset import validate_all
    validation=validate_all(output,results,eda_dir,args.workers)
    summary.update(status="complete",validation=validation,elapsed_seconds=time.perf_counter()-started)
    (results/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (output/"READY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    write_report(frame,statistics,results,output,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
