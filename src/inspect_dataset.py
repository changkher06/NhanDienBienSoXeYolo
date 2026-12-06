"""Khảo sát VNLP, chỉ đọc dữ liệu gốc; xem cách chạy bằng --help."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import time

import matplotlib

# Lưu ảnh trên Windows mà không cần mở cửa sổ đồ họa.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import PIL


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
SKIP_DIRECTORIES = {"results", "models", "venv", ".venv", "node_modules", "__pycache__"}
NAME_PATTERN = re.compile(
    r"^(?P<id1>[^_]+)_(?P<id2>[^_]+)_(?P<id3>[^_]+)_"
    r"(?P<plate>[^_]+)_(?P<a>-?\d+)_(?P<b>-?\d+)_"
    r"(?P<c>-?\d+)_(?P<d>-?\d+)$"
)


def discover_dataset(project):
    """Tìm từ ảnh đang tồn tại, không mặc định đường dẫn data/raw."""
    parents = set()
    for directory, subdirs, filenames in project.walk():
        # Bỏ qua đầu ra preprocessing có marker, tránh đếm lặp ảnh khi chạy EDA lại.
        subdirs[:] = [name for name in subdirs if not name.startswith(".") and name not in SKIP_DIRECTORIES
                      and not (directory/name/".preprocessing_run.json").is_file()]
        if any(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in filenames):
            parents.add(directory)
    if not parents:
        raise ValueError("Không tìm thấy ảnh. Cần chỉ rõ --data-dir.")
    common = Path(os.path.commonpath(sorted(map(str, parents))))
    if common == project:
        raise ValueError("Nhiều nguồn ảnh ở gốc dự án; cần chỉ rõ --data-dir.")
    for candidate in [common, *common.parents]:
        if candidate == project:
            break
        if any("readme" in p.name.lower() for p in candidate.iterdir() if p.is_file()):
            return candidate
    return common


def file_signature(files, root):
    """So đường dẫn, byte-size và mtime trước/sau để phát hiện thay đổi."""
    digest = hashlib.sha256()
    for path in files:
        info = path.stat()
        item = [path.relative_to(root).as_posix(), info.st_size, info.st_mtime_ns]
        digest.update(json.dumps(item, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def read_metadata(files, root):
    rows, contents, documented = [], {}, False
    for path in files:
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        role, content = "unrecognized", ""
        if path.suffix.lower() in {".txt", ".xml", ".json", ".csv", ".yaml", ".yml"} or "readme" in path.name.lower():
            content = path.read_text(encoding="utf-8-sig", errors="replace")
            contents[relative] = content
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            if "readme" in path.name.lower():
                role = "dataset_documentation"
                documented |= all(token in content.lower() for token in ["each image's filename", "first three", "lp"])
            elif lines and all(PurePosixPath(line.replace("\\", "/")).suffix.lower() in IMAGE_EXTENSIONS for line in lines):
                role = "image_path_list"
        rows.append({
            "path": relative, "extension": path.suffix.lower() or "[no extension]",
            "bytes": path.stat().st_size, "role": role,
            "nonempty_lines": sum(bool(line.strip()) for line in content.splitlines()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return pd.DataFrame(rows, columns=["path", "extension", "bytes", "role", "nonempty_lines", "sha256"]), contents, documented


def parse_label(path, documented):
    # Chỉ phân tích theo quy tắc filename sau khi xác nhận mô tả trong README.
    row = {"filename_label_ok": False, "plate_text": "", "a": None, "b": None, "c": None, "d": None}
    match = NAME_PATTERN.fullmatch(path.stem) if documented else None
    if match:
        row.update(filename_label_ok=True, plate_text=match["plate"])
        row.update({key: int(match[key]) for key in "abcd"})
    return row


def inspect_image(path, root, documented):
    """Đọc toàn bộ ảnh; không bỏ qua lỗi JPEG bị cắt cụt."""
    row = {
        "path": path.relative_to(root).as_posix(), "folder": path.parent.relative_to(root).as_posix(),
        "extension": path.suffix.lower(), "file_bytes": path.stat().st_size,
        **parse_label(path, documented), "readable": False, "error": "",
        "format": "", "mode": "", "width": None, "height": None, "exif_orientation": None,
        "sha256": "", "pixel_sha256": "", "dhash": "",
        "xyxy_in_bounds": None, "xywh_in_bounds": None,
    }
    try:
        data = path.read_bytes()
        row["sha256"] = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as image:
            row.update(width=image.width, height=image.height, format=image.format, mode=image.mode)
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            row["exif_orientation"] = image.getexif().get(274, 1)
            rgb = image.convert("RGB")
            pixels = np.asarray(rgb)
            digest = hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode("ascii"))
            digest.update(pixels.tobytes())
            row["pixel_sha256"] = digest.hexdigest()
            tiny = np.asarray(ImageOps.grayscale(rgb).resize((9, 8), Image.Resampling.LANCZOS))
            row["dhash"] = np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes().hex()
            row["readable"] = True
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    if row["filename_label_ok"] and row["width"] is not None:
        a, b, c, d = (row[key] for key in "abcd")
        w, h = row["width"], row["height"]
        row["xyxy_in_bounds"] = 0 <= a < c <= w and 0 <= b < d <= h
        row["xywh_in_bounds"] = 0 <= a and 0 <= b and c > 0 and d > 0 and a + c <= w and b + d <= h
    return row


def audit_lists(metadata, contents, frame):
    """Đối chiếu hậu tố đường dẫn đóng gói /detection/... với file thực tế."""
    known = set(frame["path"])
    by_name = defaultdict(list)
    for path in known:
        by_name[PurePosixPath(path).name].append(path)
    matched, details, summary = Counter(), [], []
    for item in metadata.to_dict("records"):
        if item["role"] != "image_path_list":
            continue
        lines = [line.strip() for line in contents[item["path"]].splitlines() if line.strip()]
        statuses = Counter()
        for number, line in enumerate(lines, start=1):
            parts = list(PurePosixPath(line.replace("\\", "/")).parts)
            candidates = {"/".join(parts[index:]) for index in range(len(parts))}
            matches = sorted(candidates & known)
            if len(matches) == 1:
                status, target = "matched_relative_suffix", matches[0]
                matched[target] += 1
            elif len(matches) > 1:
                status, target = "ambiguous", ""
            else:
                same_name = by_name.get(PurePosixPath(line).name, [])
                status = "basename_only_requires_review" if same_name else "missing_image"
                target = "|".join(same_name)
            statuses[status] += 1
            details.append({"list_file": item["path"], "line": number, "original_path": line, "status": status, "resolved_path": target})
        summary.append({
            "list_file": item["path"], "entries": len(lines), "duplicate_lines": len(lines) - len(set(lines)),
            **{name: statuses[name] for name in ["matched_relative_suffix", "missing_image", "basename_only_requires_review", "ambiguous"]},
        })
    frame["list_reference_count"] = frame["path"].map(matched).fillna(0).astype(int)
    return pd.DataFrame(details, columns=["list_file", "line", "original_path", "status", "resolved_path"]), summary


def exact_duplicates(frame):
    rows, summaries = [], []
    for key, kind in [("sha256", "file_sha256"), ("pixel_sha256", "rgb_pixel_sha256")]:
        group_id, extras, pairs, conflicts = 0, 0, 0, 0
        for digest, group in frame[frame[key].ne("")].groupby(key, sort=True):
            if len(group) < 2:
                continue
            group_id += 1
            extras += len(group) - 1
            pairs += math.comb(len(group), 2)
            conflict = group["plate_text"].nunique() > 1
            conflicts += int(conflict)
            different_bbox = len(group[["a", "b", "c", "d"]].drop_duplicates()) > 1
            cross_folder = group["folder"].nunique() > 1
            for record in group.to_dict("records"):
                rows.append({
                    "kind": kind, "group_id": group_id, "hash": digest, "group_size": len(group),
                    "path": record["path"], "plate_text": record["plate_text"],
                    "raw_bbox": ",".join(str(record[k]) for k in "abcd"),
                    "conflicting_text": conflict, "different_bbox": different_bbox, "cross_folder": cross_folder,
                })
        summaries.append({"kind": kind, "groups": group_id, "extra_images": extras, "pairs": pairs, "conflicting_text_groups": conflicts})
    columns = ["kind", "group_id", "hash", "group_size", "path", "plate_text", "raw_bbox", "conflicting_text", "different_bbox", "cross_folder"]
    return pd.DataFrame(rows, columns=columns), summaries


class BKTree:
    """Tìm hash gần nhau theo Hamming, tránh so mọi cặp ảnh O(N²)."""

    def __init__(self):
        self.root = None

    def find(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                yield node[0], distance
            stack.extend(child for edge, child in node[1].items() if distance - radius <= edge <= distance + radius)

    def add(self, value):
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                return
            if distance not in node[1]:
                node[1][distance] = (value, {})
                return
            node = node[1][distance]


def near_duplicates(frame, radius, output):
    """Lưu cặp nhóm dHash và số cặp ảnh đầy đủ mà mỗi nhóm đại diện."""
    groups = {int(digest, 16): list(group.index) for digest, group in frame[frame["dhash"].ne("")].groupby("dhash")}
    records = frame.to_dict("index")
    tree, rows = BKTree(), []
    for number, (value, members) in enumerate(groups.items(), start=1):
        matches = list(tree.find(value, radius))
        if len(members) > 1:
            matches.append((value, 0))
        for other, distance in matches:
            left, right = groups[other], members
            rows.append({
                "dhash_a": f"{other:016x}", "dhash_b": f"{value:016x}", "hamming_distance": distance,
                "image_pairs": math.comb(len(members), 2) if value == other else len(left) * len(right),
                "example_a": records[left[0]]["path"],
                "example_b": records[right[1] if value == other else right[0]]["path"],
            })
        tree.add(value)
        if number % 5000 == 0:
            print(f"Đã đối chiếu {number:,}/{len(groups):,} dHash khác nhau", flush=True)
    columns = ["dhash_a", "dhash_b", "hamming_distance", "image_pairs", "example_a", "example_b"]
    pairs = pd.DataFrame(rows, columns=columns)
    pairs.to_csv(output / "suspected_duplicate_hash_pairs.csv", index=False, encoding="utf-8-sig")
    return {"hash_pairs": len(pairs), "image_pairs": int(pairs["image_pairs"].sum()) if len(pairs) else 0, "threshold": radius, "unique_hashes": len(groups)}


def choose_samples(frame, seed, size=12):
    """Lấy mẫu ngẫu nhiên phân tầng để các thư mục đều được minh họa."""
    rng = random.Random(seed)
    groups = [list(group.index) for _, group in frame[frame["readable"]].groupby("folder", sort=True)]
    for group in groups:
        rng.shuffle(group)
    rng.shuffle(groups)
    chosen = []
    while groups and len(chosen) < size:
        remaining = []
        for group in groups:
            if group and len(chosen) < size:
                chosen.append(group.pop())
            if group:
                remaining.append(group)
        groups = remaining
    return chosen


def save_samples(frame, root, output, seed, convention):
    samples = choose_samples(frame, seed)
    if not samples:
        raise ValueError("Không có ảnh đọc được để tạo hình minh họa.")
    figure, axes = plt.subplots(4, 3, figsize=(19, 19), constrained_layout=True)
    for axis, index in zip(axes.flat, samples):
        row = frame.loc[index]
        with Image.open(root / row["path"]) as image:
            rgb = image.convert("RGB")
            axis.imshow(rgb)
            if convention == "xyxy" and row["xyxy_in_bounds"] == True:
                a, b, c, d = (int(row[k]) for k in "abcd")
                axis.add_patch(Rectangle((a, b), c - a, d - b, fill=False, edgecolor="lime", linewidth=1.8))
                inset = axis.inset_axes([0.60, 0.02, 0.39, 0.25])
                inset.imshow(rgb.crop((a, b, c, d)))
                inset.set_xticks([])
                inset.set_yticks([])
                inset.set_title("ROI (xyxy inference)", fontsize=7, color="darkgreen")
            title = f"{row['folder']} | {row['plate_text'] or '[no text label]'}"
            axis.set_title(title + f"\n{int(row['width'])} x {int(row['height'])}", fontsize=9)
            axis.axis("off")
    for axis in list(axes.flat)[len(samples):]:
        axis.axis("off")
    figure.suptitle(f"VNLP: {len(samples)} random stratified samples | seed={seed} | bbox={convention} (see report)", fontsize=14)
    figure.savefig(output / "sample_images.png", dpi=150)
    plt.close(figure)
    frame.loc[samples, ["path", "plate_text", "a", "b", "c", "d"]].to_csv(output / "sample_manifest.csv", index=False, encoding="utf-8-sig")
    # Đối chiếu hai cách hiểu bbox từ cùng bốn số, không sửa tọa độ gốc.
    annotated = frame[frame["readable"] & frame["filename_label_ok"]]
    examples = annotated[annotated["xywh_in_bounds"].eq(False)].groupby("folder", sort=True).head(1)
    if len(examples):
        fig, axes = plt.subplots(len(examples), 2, figsize=(13, 4 * len(examples)), squeeze=False, constrained_layout=True)
        for axes_row, (_, row) in zip(axes, examples.iterrows()):
            with Image.open(root / row["path"]) as image:
                a, b, c, d = (int(row[k]) for k in "abcd")
                for axis, name, width, height in [(axes_row[0], "xyxy (inference)", c-a, d-b), (axes_row[1], "xywh (README wording)", c, d)]:
                    axis.imshow(image)
                    axis.add_patch(Rectangle((a, b), width, height, fill=False, edgecolor="red", linewidth=2))
                    axis.set_xlim(0, image.width)
                    axis.set_ylim(image.height, 0)
                    axis.set_title(f"{row['plate_text']} | {name}")
                    axis.axis("off")
        fig.savefig(output / "bbox_convention_comparison.png", dpi=130)
        plt.close(fig)


def markdown_table(frame):
    """Tạo bảng Markdown mà không cần cài thêm tabulate."""
    def clean(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    header = "| " + " | ".join(map(clean, frame.columns)) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(map(clean, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *body])


def append_manual_review(frame, root, output, notes_path):
    """Gắn quan sát trực quan đã lưu, chỉ dùng khi SHA-256 nguồn còn khớp.

    Chuỗi quan sát là bằng chứng cần duyệt, không dùng để thay nhãn tự động.
    Hàm tách riêng để bổ sung nhận xét mà không cần giải mã lại toàn bộ tập.
    """
    if not notes_path.is_file():
        return {"accepted_observations": 0, "rejected_observations": 0}
    notes = pd.read_csv(notes_path, dtype=str, keep_default_na=False)
    lookup = frame.set_index("path")
    accepted, rejected = [], []
    for row in notes.to_dict("records"):
        if row["path"] not in lookup.index:
            rejected.append({**row, "reason": "path_not_in_dataset"})
        elif lookup.loc[row["path"], "sha256"] != row["sha256"]:
            rejected.append({**row, "reason": "source_hash_changed"})
        elif lookup.loc[row["path"], "plate_text"] != row["filename_text"]:
            rejected.append({**row, "reason": "filename_text_does_not_match"})
        else:
            accepted.append(row)
    columns = ["path", "sha256", "filename_text", "observed_text", "note"]
    valid = pd.DataFrame(accepted, columns=columns)
    valid.to_csv(output / "manual_label_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rejected, columns=[*columns, "reason"]).to_csv(output / "manual_review_rejected.csv", index=False, encoding="utf-8-sig")
    if accepted:
        figure, axes = plt.subplots(math.ceil(len(accepted) / 2), 2, figsize=(14, 3 * math.ceil(len(accepted) / 2)), squeeze=False, constrained_layout=True)
        for axis, record in zip(axes.flat, accepted):
            row = lookup.loc[record["path"]]
            with Image.open(root / record["path"]) as image:
                if row["xyxy_in_bounds"] == True:
                    axis.imshow(image.crop(tuple(int(row[k]) for k in "abcd")))
                else:
                    axis.imshow(image)
            axis.set_title(f"filename: {record['filename_text']} | visual: {record['observed_text']}\n{record['path']}", fontsize=8)
            axis.axis("off")
        for axis in list(axes.flat)[len(accepted):]:
            axis.axis("off")
        figure.suptitle("Targeted manual observations; original labels unchanged", fontsize=13)
        figure.savefig(output / "label_review_examples.png", dpi=140)
        plt.close(figure)
    heading = "\n## Kiểm tra trực quan có chủ đích\n"
    report_path = output / "dataset_report.md"
    report = report_path.read_text(encoding="utf-8").split(heading)[0]
    report += heading + f"""

Nguồn ghi chú: `{notes_path.as_posix()}`. Chọn kiểm tra 5 nhãn ngắn nhất (6 ký tự) và 2 nhãn có tiền tố `BC`, vì chúng bất thường khi khảo sát filename. Đây là mẫu có chủ đích, **không dùng để ước tính tỷ lệ lỗi toàn dataset**.

- Quan sát khớp SHA-256 và nhãn nguồn: **{len(accepted)}**; ghi chú bị loại do thiếu ảnh/khác hash/khác nhãn: **{len(rejected)}**.
- `observed_text` là chuỗi đọc trực quan bỏ dấu phân cách, cần người dùng duyệt; chương trình không chạy OCR hoặc sửa nhãn nguồn.

{markdown_table(valid[['path', 'filename_text', 'observed_text']]) if len(valid) else 'Không có ghi chú khớp dữ liệu hiện tại.'}

{'![Đối chiếu nhãn và biển số](label_review_examples.png)' if accepted else ''}

Các trường hợp này cho thấy phân tích đúng cú pháp filename **không bảo đảm nhãn OCR đúng**. Nên duyệt các nhãn bất thường và tạo bảng hiệu chỉnh riêng trước khi chuẩn hóa/chia tập; không huấn luyện trực tiếp từ filename mà chưa kiểm tra chất lượng. Chi tiết tại `manual_label_review.csv`, cùng các ghi chú không khớp tại `manual_review_rejected.csv`.
"""
    report_path.write_text(report, encoding="utf-8")
    return {"accepted_observations": len(accepted), "rejected_observations": len(rejected)}


def write_report(frame, metadata, list_summary, duplicate_summary, near, root, output, convention, before, after, elapsed, args):
    good = frame[frame["readable"]]
    labels = frame[frame["filename_label_ok"]]
    sizes = good[["width", "height"]].astype(int)
    folder_rows = []
    for folder, group in frame.groupby("folder", sort=True):
        valid = group[group["readable"]]
        folder_rows.append({
            "folder": folder, "images": len(group), "readable": len(valid), "unreadable": int((~group["readable"]).sum()),
            "filename_labels": int(group["filename_label_ok"].sum()),
            "width_min": valid["width"].min(), "width_max": valid["width"].max(), "width_mean": round(valid["width"].mean(), 3),
            "height_min": valid["height"].min(), "height_max": valid["height"].max(), "height_mean": round(valid["height"].mean(), 3),
        })
    folders = pd.DataFrame(folder_rows)
    folders.to_csv(output / "folder_statistics.csv", index=False, encoding="utf-8-sig")
    distributions = good.groupby(["width", "height"]).size().reset_index(name="count").sort_values("count", ascending=False)
    distributions.to_csv(output / "image_sizes.csv", index=False, encoding="utf-8-sig")
    plate_counts = labels["plate_text"].value_counts()
    normalized = labels["plate_text"].str.upper()
    characters = Counter("".join(labels["plate_text"]))
    pd.DataFrame(sorted(characters.items()), columns=["character", "count"]).to_csv(output / "character_counts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"plate_text": plate_counts.index, "image_count": plate_counts.values}).to_csv(output / "plate_text_counts.csv", index=False, encoding="utf-8-sig")
    repeated = plate_counts[plate_counts > 1]
    split_tokens = {"train", "training", "val", "valid", "validation", "test", "testing"}
    split_paths = sorted({part for path in frame["path"] for part in PurePosixPath(path).parts[:-1] if part.lower() in split_tokens})
    split_files = metadata[metadata["path"].map(lambda p: any(token in Path(p).stem.lower().split("_") for token in split_tokens))]["path"].tolist()
    issues = []
    for name, mask in [
        ("unreadable_image", ~frame["readable"]), ("unparsed_filename_label", ~frame["filename_label_ok"]),
        ("xyxy_out_of_bounds", frame["xyxy_in_bounds"].eq(False)), ("no_list_reference", frame["list_reference_count"].eq(0)),
        ("multiple_list_references", frame["list_reference_count"].gt(1)),
        ("exif_rotation", frame["exif_orientation"].notna() & ~frame["exif_orientation"].eq(1)),
    ]:
        for record in frame.loc[mask, ["path", "error"]].to_dict("records"):
            issues.append({"issue": name, **record})
    pd.DataFrame(issues, columns=["issue", "path", "error"]).to_csv(output / "image_issues.csv", index=False, encoding="utf-8-sig")
    extensions = frame.groupby("extension").size().reset_index(name="count")
    formats = good.groupby(["format", "mode"]).size().reset_index(name="count")
    xyxy = int(frame["xyxy_in_bounds"].eq(True).sum())
    xywh = int(frame["xywh_in_bounds"].eq(True).sum())
    testable = int((frame["filename_label_ok"] & frame["width"].notna()).sum())
    examples = "\n".join(f"- `{r.path}` → chuỗi `{r.plate_text}`, bốn số `{int(r.a)}, {int(r.b)}, {int(r.c)}, {int(r.d)}`." for r in labels.head(3).itertuples())
    unknown = metadata[metadata["role"].eq("unrecognized")]["path"].tolist()
    smallest = largest = None
    if len(good):
        areas = good["width"] * good["height"]
        smallest, largest = frame.loc[areas.idxmin()], frame.loc[areas.idxmax()]
    def area_line(row):
        return f"{int(row['width'])} × {int(row['height'])} px, `{row['path']}`" if row is not None else "không tính được"
    versions = {"Python": sys.version.split()[0], "Pillow": PIL.__version__, "NumPy": np.__version__, "Pandas": pd.__version__, "Matplotlib": matplotlib.__version__}
    report = f"""# Khảo sát dataset nhận diện biển số xe Việt Nam

## Phạm vi và cách chạy lại

- Dataset tìm từ ảnh thực tế: `{root.as_posix()}`.
- Thời điểm báo cáo (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}. Thời gian chạy: {elapsed:.1f} giây.
- Lệnh: `python src/inspect_dataset.py --data-dir "{root.as_posix()}" --output-dir "{output.as_posix()}" --seed {args.seed} --dhash-threshold {args.dhash_threshold}`.
- Phiên bản: {json.dumps(versions, ensure_ascii=False)}.
- Chỉ đọc ảnh/metadata; không sửa, xóa, di chuyển, chia tập hoặc augmentation dữ liệu gốc.
- Danh sách file, byte-size, mtime trước/sau: **{'khớp' if before == after else 'KHÔNG KHỚP; dữ liệu thay đổi trong lúc chạy'}**. Đây là kiểm tra metadata, không phải băm lại toàn bộ nguồn lần thứ hai.
- Mỗi ảnh được đọc toàn bộ byte, Pillow `verify()` và giải mã `load()`. Kích thước chỉ tổng hợp trên ảnh đọc được; không bật chấp nhận ảnh bị cắt cụt.

## Số lượng và kích thước ảnh

- Tổng ảnh theo phần mở rộng nhận diện: **{len(frame):,}**.
- Đọc thành công: **{len(good):,}**; ảnh lỗi/không đọc được: **{int((~frame['readable']).sum()):,}**.
- File không phải ảnh: **{len(metadata):,}**. File không có phần mở rộng ảnh không được tự coi là ảnh; chúng được liệt kê trong metadata.

{markdown_table(folders)}

Phần mở rộng ảnh:

{markdown_table(extensions)}

Định dạng thực tế/chế độ màu do Pillow đọc:

{markdown_table(formats)}

- Chiều rộng min / max / trung bình: **{sizes['width'].min()} / {sizes['width'].max()} / {sizes['width'].mean():.3f} px**.
- Chiều cao min / max / trung bình: **{sizes['height'].min()} / {sizes['height'].max()} / {sizes['height'].mean():.3f} px**.
- Nhỏ nhất theo diện tích: {area_line(smallest)}.
- Lớn nhất theo diện tích: {area_line(largest)}.
- Min/max từng chiều độc lập, không ghép thành kích thước ảnh giả định. Phân bố toàn bộ {len(distributions)} cặp kích thước ở `image_sizes.csv`.

## Cấu trúc nhãn thực tế

{markdown_table(metadata.drop(columns=['sha256']))}

Nguồn: `VNLP_readme` trong dataset mô tả tên file gồm 3 trường đầu, chuỗi biển số và 4 số vị trí. Không suy ra ý nghĩa hoặc dùng 3 trường đầu làm class/split vì README không giải thích chúng.

{examples}

- Nhãn filename phân tích được: **{len(labels):,}/{len(frame):,}**; thiếu/không phân tích được nhãn filename: **{int((~frame['filename_label_ok']).sum()):,}**.
- Không có file nhãn riêng tương ứng từng ảnh nếu bảng metadata chỉ chứa README và các danh sách đường dẫn. Nhãn nằm trong tên ảnh; thiếu file nhãn riêng không đồng nghĩa thiếu nhãn.
- Metadata chưa nhận diện: `{unknown}`; không tự coi nội dung chưa hỗ trợ là YOLO/COCO.
- **YOLO:** có 4 số vị trí biển số trong filename, nhưng chưa có nhãn dạng class và hộp chuẩn hóa. Phải giải quyết quy ước hộp và tạo dữ liệu dẫn xuất trước huấn luyện. Chưa xuất nhãn YOLO ở bước EDA.
- **CRNN:** có nhãn chuỗi toàn biển số ở filename ({len(labels):,} chuỗi trích xuất), chưa xác minh thủ công từng chuỗi trên mọi ảnh. Không có thông tin dấu chấm, gạch nối hay vị trí xuống dòng ngoài chuỗi này.
- **Nhãn từng ký tự:** không tìm thấy file vị trí/box từng ký tự trong cấu trúc đã khảo sát. CRNN với CTC có thể học từ nhãn chuỗi mà không cần box ký tự; nhãn chuỗi không phải nhãn vị trí ký tự.

### Mâu thuẫn quy ước bounding box

README gọi bốn số là `left-top` và `width-height`, tức `(x,y,w,h)`. Chương trình kiểm tra hai giả thuyết, giữ nguyên bốn số gốc:

- `xyxy`: `0 <= a < c <= W`, `0 <= b < d <= H`: **{xyxy:,}/{testable:,}** hộp hợp lệ về hình học.
- `xywh` theo câu chữ README: tọa độ không âm, kích thước dương, `a+c <= W`, `b+d <= H`: **{xywh:,}/{testable:,}** hợp lệ; **{testable-xywh:,}** không thỏa.
- Quy ước hiển thị: **`{convention}`**. Chỉ tự chọn `xyxy` khi mọi hộp kiểm tra được hợp lệ theo `xyxy` và có hộp không hợp lệ theo `xywh`. Đây là **suy luận từ dữ liệu**, chưa phải xác nhận của tác giả. Nếu thiếu bằng chứng, không vẽ bbox.
- Xem `bbox_convention_comparison.png` để đối chiếu trên ảnh thật. Một hộp nằm trong ảnh chưa chứng minh nó ôm đúng biển số. Cần duyệt crop và xác nhận nguồn trước khi chốt converter.
- Chưa có bằng chứng chắc chắn về tọa độ inclusive/exclusive hoặc quy ước làm tròn. Không xuất crop huấn luyện trong lần khảo sát này.

### File danh sách ảnh và kiểm tra thiếu nhãn

{markdown_table(pd.DataFrame(list_summary)) if list_summary else 'Không tìm thấy file danh sách đường dẫn.'}

- `/detection/...` là đường dẫn theo gói dữ liệu, không nên mở nguyên chuỗi như đường dẫn tuyệt đối trên Windows. Chương trình khớp hậu tố với file đã tìm thấy, không sửa list.
- Ảnh không được list nào tham chiếu: **{int(frame['list_reference_count'].eq(0).sum()):,}**; ảnh có nhiều tham chiếu: **{int(frame['list_reference_count'].gt(1).sum()):,}**. Độ phủ danh sách khác với việc có nhãn filename hay không.
- `list_references.csv` lưu mọi dòng đối chiếu. Chỉ khớp tên được đánh dấu cần xem lại; không tự coi là khớp đường dẫn.

### Train / validation / test

- Thư mục gợi ý split: `{split_paths}`; file gợi ý split: `{split_files}`.
- {'Không thấy train/validation/test được chỉ định. one_row, two_rows và two_rows_label_xe_may là các nhóm dữ liệu; ba file list liệt kê theo nhóm, không xác nhận split.' if not split_paths and not split_files else 'Có tên gợi ý split, cần xem nội dung để xác nhận.'}
- Không suy diễn các số đầu filename là xe/camera/phiên chụp/split. Nguồn không cung cấp đủ metadata để kiểm tra độc lập theo các yếu tố đó.

## Nhãn chuỗi và nguy cơ rò rỉ khi chia tập

- Chuỗi gốc phân biệt hoa/thường: **{labels['plate_text'].nunique():,}** giá trị. Nếu chỉ khảo sát phép viết hoa: **{normalized.nunique():,}** giá trị.
- Nhãn có chữ thường: **{int(labels['plate_text'].ne(normalized).sum()):,}**; chương trình giữ nguyên, chưa chuẩn hóa nhãn.
- Độ dài chuỗi: {json.dumps({int(k): int(v) for k, v in labels['plate_text'].str.len().value_counts().sort_index().items()}, ensure_ascii=False)}.
- Bộ ký tự quan sát: `{''.join(sorted(characters))}`. Xem `character_counts.csv`; không suy ra tính hợp lệ theo quy định biển số.
- Chuỗi lặp ở nhiều ảnh: **{len(repeated):,}** chuỗi, bao phủ **{int(repeated.sum()):,}** ảnh. Cùng chuỗi không đồng nghĩa ảnh trùng.
- Nếu đánh giá biển số chưa từng thấy, cần nhóm theo chuỗi đã kiểm tra/chuẩn hóa cùng nhóm trùng ảnh trước khi chia. Chuỗi filename chưa bảo đảm định danh duy nhất một xe thật.

## Trùng lặp và nghi ngờ trùng

{markdown_table(pd.DataFrame(duplicate_summary))}

- `file_sha256`: trùng byte file. `rgb_pixel_sha256`: trùng kích thước và toàn bộ pixel giải mã RGB, không xoay EXIF; bỏ qua metadata nhưng không phát hiện mọi biến đổi nén/crop.
- `extra_images` = tổng (kích thước nhóm - 1), `pairs` = tổng C(n,2). Hai loại trùng có thể chồng lấp, **không cộng số ảnh giữa hai hàng**.
- `duplicate_groups.csv` lưu thành viên, nhãn và tọa độ, đánh dấu nhóm khác chuỗi/hộp/thư mục. Cùng ảnh khác hộp có thể là cảnh nhiều mục tiêu, cần duyệt trước khi quyết định loại trùng.
- dHash 64 bit trên ảnh xám toàn cảnh resize 9×8, so chênh lệch ngang; Hamming **<= {near['threshold']}**: **{near['unique_hashes']:,}** hash khác nhau, **{near['hash_pairs']:,}** cặp nhóm hash, tương đương **{near['image_pairs']:,}** cặp ảnh nghi ngờ, **bao gồm trùng chính xác**.
- `suspected_duplicate_hash_pairs.csv` lưu mỗi cặp nhóm một lần và số cặp ảnh đại diện. Ghép `dhash_a/dhash_b` với cột `dhash` trong CSV chính để lấy mọi thành viên. Hash hex được lưu đủ 16 ký tự.
- dHash chỉ sàng lọc: nền đăng kiểm và xe gần giống nhau có thể có hash gần dù khác biển số. Không kết luận tất cả nghi ngờ là ảnh trùng; có thể bỏ sót ảnh đổi góc/crop/ánh sáng.

## 12 ảnh ngẫu nhiên

![Mẫu ảnh phân tầng](sample_images.png)

Lấy mẫu ngẫu nhiên phân tầng theo thư mục, seed {args.seed}; chọn 12 ảnh đọc được nếu đủ. Hộp và ROI dùng quy ước suy luận nói trên; tiêu đề giữ nguyên chuỗi filename. `sample_manifest.csv` lưu ảnh đã chọn. Mẫu không thay thế kiểm tra nhãn toàn tập.

## Các bước chuẩn bị trước huấn luyện

1. Chốt quy ước hộp từ nguồn và duyệt crop; xem lỗi đọc/nhãn trong `image_issues.csv`. Ghi quyết định vào danh sách hoặc dữ liệu dẫn xuất, giữ nguyên nguồn.
2. Duyệt trùng SHA/pixel và nghi ngờ dHash, đặc biệt nhóm khác nhãn/hộp. Không loại ảnh tự động chỉ theo dHash.
3. Thống nhất hoa/thường, dấu phân cách và biển hai dòng. Không tự tách hai dòng theo giữa chuỗi khi chưa có nhãn thứ tự dòng.
4. Sau khi xác nhận `xyxy`, converter YOLO có thể dùng `xc=(a+c)/(2W)`, `yc=(b+d)/(2H)`, `bw=(c-a)/W`, `bh=(d-b)/H` theo kích thước từng ảnh. Xác định class theo bài toán rồi mới gán ID; kiểm tra giới hạn/diện tích. Nếu xác nhận `xywh`, phải đổi công thức phù hợp.
5. Với CRNN, tạo crop biển số ở thư mục dẫn xuất sau khi chốt hộp; nhãn là chuỗi đã kiểm tra. Chọn resize giữ tỉ lệ/padding, chiều cao và số bước đầu ra CTC phù hợp chuỗi thực tế. Thiết kế xử lý biển hai dòng thay vì mặc định CRNN một dòng phù hợp mọi bố cục.
6. Khi được yêu cầu chia tập, chốt mục tiêu đánh giá/tỷ lệ, nhóm ảnh trùng và biển số, cân bằng ba nhóm. Thu thập nguồn/phiên chụp nếu có, kiểm tra giao nhau trước huấn luyện. EDA này **chưa chia tập hoặc augmentation**.
7. Đánh giá detection bằng mAP/precision/recall; OCR bằng CER và độ chính xác toàn chuỗi; đánh giá riêng toàn pipeline vì crop sai ảnh hưởng nhận dạng.

## Giới hạn thông tin

Chưa xác nhận thủ công tất cả chuỗi, không có metadata nguồn/xe/phiên chụp tin cậy, chưa chốt quy ước hộp theo tác giả, không kết luận chất lượng OCR từ độ phân giải. Không suy ra tỉnh/loại xe từ filename. Không có tập âm tính được chỉ định rõ; không đếm ảnh thực sự không có biển số chỉ dựa tên ảnh.

## Tệp kết quả

- `dataset_statistics.csv`: một dòng/ảnh, kích thước, trạng thái đọc, nhãn gốc, kiểm tra hộp, SHA/pixel hash/dHash và số tham chiếu.
- `folder_statistics.csv`, `image_sizes.csv`: tổng hợp thư mục/kích thước.
- `metadata_inventory.csv`, `list_references.csv`: metadata và đối chiếu danh sách.
- `duplicate_groups.csv`, `suspected_duplicate_hash_pairs.csv`: trùng/nghi ngờ trùng.
- `image_issues.csv`, `plate_text_counts.csv`, `character_counts.csv`: lỗi và phân bố nhãn.
- `sample_images.png`, `sample_manifest.csv`, `bbox_convention_comparison.png`: ảnh minh họa và đối chiếu hộp.
"""
    (output / "dataset_report.md").write_text(report, encoding="utf-8")
    return {"images": len(frame), "readable": len(good), "unreadable": int((~frame["readable"]).sum()), "filename_labels": len(labels), "bbox_convention_for_preview": convention, "exact_duplicates": duplicate_summary, "suspected_duplicates": near, "source_metadata_unchanged": before == after, "versions": versions}


def main():
    # Tránh UnicodeEncodeError với code page mặc định của terminal Windows.
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Bỏ trống để tìm dataset từ ảnh thực tế trong dự án.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "eda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-notes", type=Path, default=PROJECT_ROOT / "src" / "eda_manual_observations.csv", help="Ghi chú kiểm tra trực quan; chỉ dùng khi hash nguồn còn khớp.")
    parser.add_argument("--dhash-threshold", type=int, default=4, choices=range(0, 9))
    args = parser.parse_args()
    started = time.perf_counter()
    root = args.data_dir.resolve() if args.data_dir else discover_dataset(PROJECT_ROOT)
    output = args.output_dir.resolve()
    if not root.is_dir():
        parser.error(f"Không tồn tại thư mục: {root}")
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        parser.error("Kết quả phải nằm ngoài dataset và không được chứa dataset.")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    images = [path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        parser.error("Không tìm thấy ảnh với phần mở rộng được hỗ trợ.")
    before = file_signature(files, root)
    metadata, contents, documented = read_metadata(files, root)
    if not documented:
        parser.error("Chưa nhận diện mô tả nhãn VNLP trong README; không tự giả định quy tắc filename.")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Dataset tìm được: {root}\nGiải mã và băm {len(images):,} ảnh; lưu tại: {output}", flush=True)
    rows = []
    for number, path in enumerate(images, start=1):
        rows.append(inspect_image(path, root, documented))
        if number % 1000 == 0 or number == len(images):
            print(f"Đã xử lý {number:,}/{len(images):,} ảnh ({time.perf_counter()-started:.1f}s)", flush=True)
    frame = pd.DataFrame(rows)
    list_details, list_summary = audit_lists(metadata, contents, frame)
    metadata.to_csv(output / "metadata_inventory.csv", index=False, encoding="utf-8-sig")
    list_details.to_csv(output / "list_references.csv", index=False, encoding="utf-8-sig")
    duplicates, duplicate_summary = exact_duplicates(frame)
    duplicates.to_csv(output / "duplicate_groups.csv", index=False, encoding="utf-8-sig")
    print("Đang đối chiếu các dHash bằng chỉ mục Hamming...", flush=True)
    near = near_duplicates(frame, args.dhash_threshold, output)
    testable = frame[frame["filename_label_ok"] & frame["width"].notna()]
    convention = "xyxy" if len(testable) and testable["xyxy_in_bounds"].eq(True).all() and testable["xywh_in_bounds"].eq(False).any() else "unresolved"
    save_samples(frame, root, output, args.seed, convention)
    frame.to_csv(output / "dataset_statistics.csv", index=False, encoding="utf-8-sig")
    after = file_signature(sorted(path for path in root.rglob("*") if path.is_file()), root)
    summary = write_report(frame, metadata, list_summary, duplicate_summary, near, root, output, convention, before, after, time.perf_counter()-started, args)
    summary["manual_review"] = append_manual_review(frame, root, output, args.review_notes)
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Báo cáo: {output / 'dataset_report.md'}", flush=True)
    if before != after:
        raise RuntimeError("Dataset thay đổi trong lúc chạy; cần kiểm tra trước khi dùng kết quả.")


if __name__ == "__main__":
    main()
