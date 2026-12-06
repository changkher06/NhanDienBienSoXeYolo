"""Kiểm tra EDA bằng dữ liệu tạm, không ghi vào dataset gốc."""

import hashlib
import importlib.util
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
from PIL import Image, PngImagePlugin


MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "inspect_dataset.py"
SPEC = importlib.util.spec_from_file_location("inspect_dataset", MODULE_PATH)
eda = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eda)


class DatasetInspectionTests(unittest.TestCase):
    def test_discovery_ignores_derived_dataset_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            project=Path(directory)
            raw=project/"data"/"raw"/"detection"
            for folder in [raw/"one_row",raw/"two_rows"]:
                folder.mkdir(parents=True)
                (folder/"original.jpg").write_bytes(b"only path discovery is tested")
            (raw/"VNLP_readme").write_text("dataset description",encoding="utf-8")
            derived=project/"data"/"processed_custom_name"
            (derived/"yolo"/"images").mkdir(parents=True)
            (derived/".preprocessing_run.json").write_text("{}",encoding="utf-8")
            (derived/"yolo"/"images"/"copy.jpg").write_bytes(b"derived image")
            self.assertEqual(eda.discover_dataset(project),raw)

    def test_end_to_end_report_with_corrupt_and_missing_label(self):
        # Bài kiểm tra hoàn chỉnh chạy trên ảnh giả lập ở thư mục tạm.
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "eda"
            source.mkdir()
            (source / "VNLP_readme").write_text(
                "Each image's filename encodes LP; first three fields are unused.",
                encoding="utf-8",
            )
            for number in range(12):
                Image.new("RGB", (20, 16), (number * 15, 40, 100)).save(
                    source / f"1_{number}_0_29A{number:05d}_8_4_18_12.png"
                )
            Image.new("RGB", (20, 16), "white").save(source / "unlabeled.png")
            (source / "1_99_0_29A99999_8_4_18_12.jpg").write_bytes(b"not an image")
            run = subprocess.run(
                [sys.executable, str(MODULE_PATH), "--data-dir", str(source), "--output-dir", str(output)],
                capture_output=True, encoding="utf-8", timeout=90,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            frame = pd.read_csv(output / "dataset_statistics.csv")
            self.assertEqual(len(frame), 14)
            self.assertEqual(int(frame["readable"].sum()), 13)
            self.assertEqual(int((~frame["filename_label_ok"]).sum()), 1)
            self.assertEqual(len(pd.read_csv(output / "sample_manifest.csv")), 12)
            self.assertTrue((output / "dataset_report.md").is_file())
            with Image.open(output / "sample_images.png") as image:
                image.load()
                self.assertGreater(image.width, 1000)

    def test_bktree_matches_exhaustive_hamming_search(self):
        # So với mọi cặp để phát hiện bỏ sót ứng viên ở biên ngưỡng.
        rng = random.Random(21)
        values = [rng.getrandbits(64) for _ in range(100)]
        values += [values[0] ^ 1, values[0] ^ 15, values[0] ^ 255]
        tree = eda.BKTree()
        for value in values:
            tree.add(value)
        for query in values[:10]:
            for radius in [0, 1, 4, 8]:
                expected = {(value, (value ^ query).bit_count()) for value in values if (value ^ query).bit_count() <= radius}
                self.assertEqual(set(tree.find(query, radius)), expected)

    def test_full_decoding_and_two_bbox_conventions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "1_2_0_29A12345_8_4_18_12.png"
            Image.new("RGB", (20, 16), "red").save(path)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            row = eda.inspect_image(path, root, documented=True)
            self.assertTrue(row["readable"])
            self.assertTrue(row["xyxy_in_bounds"])
            self.assertFalse(row["xywh_in_bounds"])
            self.assertEqual(row["plate_text"], "29A12345")
            self.assertEqual((row["width"], row["height"]), (20, 16))
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
            # Header PNG hợp lệ nhưng dữ liệu pixel bị cắt vẫn phải báo lỗi.
            path.write_bytes(path.read_bytes()[:45])
            corrupt = eda.inspect_image(path, root, documented=True)
            self.assertFalse(corrupt["readable"])
            self.assertTrue(corrupt["error"])

    def test_same_pixels_different_metadata_and_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "1_2_0_29A12345_1_1_10_10.png"
            second = root / "1_3_0_30B67890_1_1_10_10.png"
            image = Image.new("RGB", (16, 16), "blue")
            image.save(first)
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("note", "different file, identical decoded pixels")
            image.save(second, pnginfo=metadata)
            rows = [eda.inspect_image(path, root, True) for path in [first, second]]
            self.assertNotEqual(rows[0]["sha256"], rows[1]["sha256"])
            self.assertEqual(rows[0]["pixel_sha256"], rows[1]["pixel_sha256"])
            frame = pd.DataFrame(rows)
            groups, summary = eda.exact_duplicates(frame)
            self.assertEqual(summary[0]["groups"], 0)
            self.assertEqual(summary[1]["groups"], 1)
            self.assertEqual(summary[1]["conflicting_text_groups"], 1)
            self.assertTrue(groups["conflicting_text"].all())
            near = eda.near_duplicates(frame, 0, root)
            self.assertEqual(near["image_pairs"], 1)
            # Ghi chú cũ không được gắn vào một file đã thay nội dung.
            (root / "dataset_report.md").write_text("# Test report\n", encoding="utf-8")
            notes = root / "notes.csv"
            pd.DataFrame([
                {"path": rows[0]["path"], "sha256": rows[0]["sha256"], "filename_text": rows[0]["plate_text"], "observed_text": "29A12345", "note": "test"},
                {"path": rows[1]["path"], "sha256": "invalid_hash", "filename_text": rows[1]["plate_text"], "observed_text": "30B67890", "note": "stale"},
            ]).to_csv(notes, index=False)
            review = eda.append_manual_review(frame, root, root, notes)
            self.assertEqual(review["accepted_observations"], 1)
            self.assertEqual(review["rejected_observations"], 1)

    def test_missing_labels_and_windows_package_paths(self):
        self.assertFalse(eda.parse_label(Path("unlabeled.jpg"), True)["filename_label_ok"])
        self.assertFalse(eda.parse_label(Path("1_2_0_29A12345_1_2_3_4.jpg"), False)["filename_label_ok"])
        frame = pd.DataFrame({"path": ["one_row/a.jpg", "two_rows/b.jpg", "two_rows/c.jpg"]})
        metadata = pd.DataFrame([{"path": "list.txt", "role": "image_path_list"}])
        contents = {"list.txt": "/detection/one_row/a.jpg\n/detection/two_rows/b.jpg\n/detection/two_rows/missing.jpg\n"}
        details, summary = eda.audit_lists(metadata, contents, frame)
        self.assertEqual(summary[0]["matched_relative_suffix"], 2)
        self.assertEqual(summary[0]["missing_image"], 1)
        self.assertEqual(frame["list_reference_count"].tolist(), [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
