"""Tạo ảnh kiểm tra bbox ở vị trí/kích thước khác nhau, chỉ đọc nguồn."""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source_from_report(eda_dir):
    report = (eda_dir / "dataset_report.md").read_text(encoding="utf-8")
    match = re.search(r"Dataset tìm từ ảnh thực tế: `([^`]+)`", report)
    if not match or not Path(match[1]).is_dir():
        raise ValueError("Không xác nhận được nguồn ảnh từ báo cáo EDA.")
    return Path(match[1]).resolve()


def select_diverse(frame, random_per_folder=4):
    """Lấy cực trị diện tích/tỉ lệ, vị trí và mẫu ngẫu nhiên theo từng nhóm."""
    work = frame.copy()
    work["area"] = (work.c-work.a)*(work.d-work.b)
    work["aspect"] = (work.c-work.a)/(work.d-work.b)
    work["cx"] = (work.a+work.c)/(2*work.width)
    work["cy"] = (work.b+work.d)/(2*work.height)
    selected, reasons = [], {}
    def add(index, reason):
        if index not in reasons:
            selected.append(index)
            reasons[index] = []
        reasons[index].append(reason)
    for folder, group in work.groupby("folder", sort=True):
        for metric in ["area", "aspect", "cx", "cy"]:
            add(group[metric].idxmin(), f"{metric}_min")
            add(group[metric].idxmax(), f"{metric}_max")
        for index in group.sample(min(random_per_folder,len(group)),random_state=42).index:
            add(index,"random")
    add((work.width*work.height).idxmax(),"largest_source_resolution")
    portrait = work[work.height > work.width]
    if len(portrait):
        add(portrait.index[0],"portrait_source")
    result = work.loc[selected].copy()
    result["selection_reason"] = [";".join(reasons[index]) for index in selected]
    return result


def draw_review_pages(samples, root, output, prefix="bbox_review", per_page=12):
    output.mkdir(parents=True, exist_ok=True)
    for page, start in enumerate(range(0,len(samples),per_page),start=1):
        figure, axes = plt.subplots(4,3,figsize=(18,17),constrained_layout=True)
        subset = samples.iloc[start:start+per_page]
        for axis, row in zip(axes.flat,subset.to_dict("records")):
            with Image.open(root/row["path"]) as image:
                axis.imshow(image)
                a,b,c,d = (int(row[key]) for key in "abcd")
                axis.add_patch(Rectangle((a,b),c-a,d-b,fill=False,edgecolor="lime",linewidth=2))
                inset=axis.inset_axes([.52,.01,.47,.30])
                inset.imshow(image.crop((a,b,c,d)))
                inset.axis("off")
            title = f"{row['folder']} | {row['plate_text']} | ROI {c-a}x{d-b}"
            axis.set_title(title+"\n"+row.get("selection_reason",""),fontsize=8)
            axis.axis("off")
        for axis in list(axes.flat)[len(subset):]:
            axis.axis("off")
        figure.savefig(output/f"{prefix}_{page:02d}.jpg",dpi=100)
        plt.close(figure)


def main():
    eda_dir=PROJECT_ROOT/"results"/"eda"
    output=PROJECT_ROOT/"results"/"preprocessing"
    frame=pd.read_csv(eda_dir/"dataset_statistics.csv",keep_default_na=False,dtype={"plate_text":str,"sha256":str,"dhash":str,"pixel_sha256":str})
    samples=select_diverse(frame)
    draw_review_pages(samples,source_from_report(eda_dir),output)
    samples.to_csv(output/"bbox_review_candidates.csv",index=False,encoding="utf-8-sig")
    print(f"Selected {len(samples)} source images for visual review.")


if __name__=="__main__":
    main()
