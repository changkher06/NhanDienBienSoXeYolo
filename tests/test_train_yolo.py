"""Kiểm tra lấy mẫu, cô lập nguồn và nhãn trước khi chạy GPU thật."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import train_yolo as training


class TrainingPreparationTests(unittest.TestCase):
    def test_sampling_is_stratified_repeatable_without_replacement(self):
        rows=[]
        for folder,count in [("one_row",50),("two_rows",30),("two_rows_label_xe_may",20)]:
            for index in range(count):
                rows.append({"folder":folder,"image_id":f"{folder}_{index}"})
        frame=pd.DataFrame(rows)
        first=training.stratified_sample(frame,20,42)
        second=training.stratified_sample(frame,20,42)
        self.assertEqual(first.image_id.tolist(),second.image_id.tolist())
        self.assertEqual(first.folder.value_counts().to_dict(),{"one_row":10,"two_rows":6,"two_rows_label_xe_may":4})
        self.assertEqual(first.image_id.nunique(),20)

    def test_same_normalized_plate_cannot_cross_splits(self):
        frame=pd.DataFrame([
            {"image_id":"a","normalized_text":"29A12345","group_id":"g1","sha256":"s1","pixel_sha256":"p1","split":"train"},
            {"image_id":"b","normalized_text":"29A12345","group_id":"g2","sha256":"s2","pixel_sha256":"p2","split":"val"},
        ])
        with self.assertRaisesRegex(ValueError,"normalized_text"):
            training.check_split_overlap(frame)

    def test_labels_roundtrip_and_reject_wrong_class_or_geometry(self):
        row={"width":200,"height":100,"a":10,"b":20,"c":110,"d":60}
        training.check_yolo_label("0 0.3 0.4 0.5 0.4",row)
        for text in ["1 0.3 0.4 0.5 0.4","0 0.3 0.4 0.6 0.4","0 nan 0.4 0.5 0.4"]:
            with self.assertRaises(ValueError):
                training.check_yolo_label(text,row)

    def test_private_copy_is_independent_and_source_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/"prepared"
            destination=root/"run"
            for folder in [source/"yolo/images/train",source/"yolo/labels/train",destination/"images/train",destination/"labels/train"]:
                folder.mkdir(parents=True)
            original=source/"yolo/images/train/a.jpg"
            Image.new("RGB",(200,100),"white").save(original)
            label=source/"yolo/labels/train/a.txt"
            label.write_text("0 0.3 0.4 0.5 0.4\n",encoding="utf-8")
            original_bytes=original.read_bytes()
            row={"yolo_image":"yolo/images/train/a.jpg","yolo_label":"yolo/labels/train/a.txt","split":"train",
                 "sha256":hashlib.sha256(original_bytes).hexdigest(),"width":200,"height":100,"a":10,"b":20,"c":110,"d":60}
            copy=training.copy_example(row,source,destination)
            Path(copy["local_image"]).write_bytes(b"only the private copy changes")
            self.assertEqual(original.read_bytes(),original_bytes)
            row["sha256"]="wrong"
            with self.assertRaisesRegex(ValueError,"manifest"):
                training.copy_example(row,source,destination)


if __name__=="__main__":
    unittest.main()
