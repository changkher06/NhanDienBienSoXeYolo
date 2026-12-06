"""Kiểm tra chính sách duyệt, chia nhóm, chuyển hộp và dữ liệu dẫn xuất."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

SRC=Path(__file__).resolve().parents[1]/"src"
sys.path.insert(0,str(SRC))
import prepare_dataset as prep
import validate_prepared_dataset as validator


def fixture_frame():
    rows=[]
    for index,text in enumerate(["29A12345","29A12345","30B12345","31C12345","50A12345","51B12345"]):
        rows.append({"path":f"image{index}.jpg","plate_text":text,"normalized_text":text,
                     "sha256":f"{index+1:064x}","pixel_sha256":f"{index+100:064x}","dhash":f"{index:016x}",
                     "a":10,"b":10,"c":60,"d":30})
    rows[2]["sha256"]=rows[1]["sha256"]
    return pd.DataFrame(rows)


class PreprocessingTests(unittest.TestCase):
    def test_transitive_conflicts_and_candidate_grouping(self):
        frame=fixture_frame()
        flags=[set() for _ in range(len(frame))]
        pairs=pd.DataFrame([
            {"dhash_a":frame.at[2,"dhash"],"dhash_b":frame.at[3,"dhash"],"hamming_distance":1,"example_a":"image2.jpg","example_b":"image3.jpg"},
            {"dhash_a":frame.at[4,"dhash"],"dhash_b":frame.at[5,"dhash"],"hamming_distance":1,"example_a":"image4.jpg","example_b":"image5.jpg"},
        ])
        prep.build_groups_and_decisions(frame,flags,pairs)
        self.assertTrue(frame.iloc[:4].decision.eq("needs_review").all())
        self.assertEqual(frame.iloc[:4].group_id.nunique(),1)
        self.assertTrue(frame.iloc[4:].decision.eq("keep").all())
        self.assertEqual(frame.iloc[4:].group_id.nunique(),1)

    def test_only_identical_annotations_can_be_deduplicated(self):
        frame=fixture_frame().iloc[:2].copy()
        frame.loc[1,"sha256"]=frame.loc[0,"sha256"]
        empty=pd.DataFrame(columns=["dhash_a","dhash_b"])
        prep.build_groups_and_decisions(frame,[set(),set()],empty)
        self.assertEqual(frame.decision.tolist(),["keep","drop_redundant_derived_copy"])
        changed=fixture_frame().iloc[:2].copy()
        changed.loc[1,"sha256"]=changed.loc[0,"sha256"]
        changed.loc[1,"c"]+=1
        prep.build_groups_and_decisions(changed,[set(),set()],empty)
        self.assertTrue(changed.decision.eq("needs_review").all())

    def test_grouped_split_balance_and_reproducibility(self):
        rows=[]
        for group in range(300):
            for occurrence in range(1+group%3):
                rows.append({"group_id":f"g{group}","folder":["one_row","two_rows","two_rows_label_xe_may"][group%3],"decision":"keep"})
        first=pd.DataFrame(rows)
        second=first.copy()
        prep.assign_group_splits(first,42)
        prep.assign_group_splits(second,42)
        self.assertTrue(first.split.eq(second.split).all())
        self.assertTrue(first.groupby("group_id").split.nunique().eq(1).all())
        for _,group in first.groupby("folder"):
            fractions=group.split.value_counts()/len(group)
            for split,target in zip(prep.SPLITS,prep.RATIOS):
                self.assertLess(abs(fractions[split]-target),.025)

    def test_normalized_box_and_padding_geometry(self):
        self.assertEqual(prep.yolo_box(10,20,110,60,200,100),(.3,.4,.5,.4))
        with self.assertRaises(ValueError):
            prep.yolo_box(-1,0,10,10,100,100)
        crop,info=prep.padded_crop(Image.new("RGB",(40,30),"white"),(10,10,30,20),(100,40))
        self.assertEqual((info["resized_width"],info["resized_height"]),(80,40))
        pixels=np.asarray(crop)
        self.assertTrue((pixels[:,:80]==255).all())
        self.assertTrue((pixels[:,80:]==0).all())

    def test_export_preserves_source_and_validator_detects_bad_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source,output=root/"raw",root/"prepared"
            source.mkdir()
            path=source/"sample.jpg"
            Image.new("RGB",(100,80),"white").save(path)
            original=path.read_bytes()
            row={"path":"sample.jpg","sha256":hashlib.sha256(original).hexdigest(),"file_bytes":len(original),
                 "a":10,"b":20,"c":90,"d":36,"width":100,"height":80,"layout":"one_line","decision":"keep",
                 "yolo_image":"yolo/images/train/a.jpg","yolo_label":"yolo/labels/train/a.txt","crop_path":"crnn/one_line/train/a.png"}
            for key in ["yolo_image","yolo_label","crop_path"]:
                (output/row[key]).parent.mkdir(parents=True,exist_ok=True)
            receipt=prep.export_one(row,source,output)
            self.assertEqual(receipt["status"],"exported")
            complete={**row,**receipt}
            self.assertTrue(validator.validate_one(complete,output)["valid"])
            (output/row["yolo_label"]).write_text("1 0.5 0.35 0.8 0.2\n",encoding="utf-8")
            self.assertFalse(validator.validate_one(complete,output)["valid"])
            self.assertEqual(path.read_bytes(),original)
            row["sha256"]="invalid"
            self.assertEqual(prep.export_one(row,source,output)["status"],"error")

    def test_full_pipeline_on_temporary_dataset(self):
        # Chạy thật CLI và validator trên dữ liệu nhỏ, không đụng dataset dự án.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source,eda,output,results=[root/name for name in ["raw","eda","prepared","results"]]
            source.mkdir(); eda.mkdir()
            rows=[]
            for index in range(10):
                text=f"29A{index:05d}"
                path=source/f"1_{index}_1_{text}_10_20_90_36.jpg"
                Image.new("RGB",(100,80),(index*20,40,100)).save(path)
                data=path.read_bytes()
                rows.append({"path":path.name,"folder":"one_row","extension":".jpg","file_bytes":len(data),
                    "filename_label_ok":True,"plate_text":text,"a":10,"b":20,"c":90,"d":36,"readable":True,
                    "error":"","width":100,"height":80,"exif_orientation":1,"sha256":hashlib.sha256(data).hexdigest(),
                    "pixel_sha256":f"{index:064x}","dhash":f"{index:016x}"})
            pd.DataFrame(rows).to_csv(eda/"dataset_statistics.csv",index=False)
            pd.DataFrame(columns=["kind","path","hash"]).to_csv(eda/"duplicate_groups.csv",index=False)
            pd.DataFrame(columns=["dhash_a","dhash_b","hamming_distance","example_a","example_b"]).to_csv(eda/"suspected_duplicate_hash_pairs.csv",index=False)
            command=[sys.executable,str(SRC/"prepare_dataset.py"),"--eda-dir",str(eda),"--data-dir",str(source),
                     "--output-dir",str(output),"--results-dir",str(results),"--visual-notes",str(root/"none.csv"),"--workers","2"]
            run=subprocess.run(command,capture_output=True,encoding="utf-8",timeout=120)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            ready=json.loads((output/"READY.json").read_text(encoding="utf-8"))
            self.assertEqual(ready["status"],"complete")
            self.assertTrue(ready["source_metadata_unchanged"])
            self.assertEqual(ready["accepted_images"],10)
            self.assertEqual(ready["validation"]["errors"],0)


if __name__=="__main__":
    unittest.main()
