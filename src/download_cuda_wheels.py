"""Tải wheel CUDA Windows/Python 3.14, xác minh SHA-256 của PyTorch.

Hỗ trợ tải lại từng phần khi kết nối chậm. Không cài hoặc sửa gói Python.
Sau khi tải, dùng pip trong .venv để cài các wheel đã xác minh.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import socket
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
# Hash đối chiếu từ https://download.pytorch.org/whl/cu130/{torch,torchvision}/.
WHEELS = [
    ("torch-2.11.0+cu130-cp314-cp314-win_amd64.whl",
     "d886f1c2f4406d7ad0c59f254ceb0a9c47a03e97a7c704b778a2066d752dde29"),
    ("torchvision-0.26.0+cu130-cp314-cp314-win_amd64.whl",
     "ab671ffe837aff470baad6af97133ea5a49f8ea2383832550e510a63caf711e4"),
]
CHUNK_SIZE = 16 * 1024**2


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def download_part(url, start, end, total, target):
    expected_size = end-start+1
    if target.is_file() and target.stat().st_size == expected_size:
        return expected_size
    for attempt in range(8):
        try:
            # Giữ phần đã tải để tiếp tục sau mất kết nối hoặc đổi số luồng.
            existing = target.stat().st_size if target.is_file() else 0
            if existing > expected_size:
                existing = 0
            if existing == expected_size:
                return expected_size
            offset = start + existing
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=30) as response:
                expected_range = f"bytes {offset}-{end}/{total}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise ValueError("Máy chủ không trả đúng phần dữ liệu yêu cầu.")
                with target.open("ab" if existing else "wb") as stream:
                    while block := response.read(1024**2):
                        stream.write(block)
            if target.stat().st_size != expected_size:
                raise ValueError("Phần tải xuống chưa đủ byte.")
            return expected_size
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(2**attempt,10))


def download_wheel(name, expected_hash, workers, use_mirrors=False):
    folder = ROOT / ".cache" / "wheels"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.is_file() and digest_file(target) == expected_hash:
        print(f"Đã có wheel đúng hash: {name}", flush=True)
        return {"file": str(target), "sha256": expected_hash, "cached": True}
    url = "https://download.pytorch.org/whl/cu130/" + name.replace("+", "%2B")
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        total = int(response.headers["Content-Length"])
    sources = [url]
    # Mirror chỉ cung cấp byte; nguồn xác nhận nội dung luôn là hash PyTorch.
    if use_mirrors:
        for base in ["https://mirrors.nju.edu.cn/pytorch/whl/cu130/", "https://mirrors.aliyun.com/pytorch-wheels/cu130/"]:
            alternate = base + name.replace("+", "%2B")
            try:
                with urllib.request.urlopen(urllib.request.Request(alternate,method="HEAD"),timeout=15) as response:
                    if int(response.headers.get("Content-Length",0)) == total:
                        sources.append(alternate)
            except Exception:
                pass
    parts = folder / (name + ".parts")
    parts.mkdir(exist_ok=True)
    ranges = [(index, start, min(start+CHUNK_SIZE-1,total-1)) for index,start in enumerate(range(0,total,CHUNK_SIZE))]
    started = time.perf_counter()
    completed = 0
    print(f"Tải {name}: {total/1024**2:.1f} MiB, {workers} kết nối, {len(sources)} nguồn.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_part,sources[index % len(sources)],start,end,total,parts/f"{index:05d}.part") for index,start,end in ranges]
        for number,future in enumerate(as_completed(futures),start=1):
            completed += future.result()
            if number % 4 == 0 or number == len(ranges):
                elapsed = time.perf_counter()-started
                print(f"{completed/total:.1%}: {completed/1024**2:.0f}/{total/1024**2:.0f} MiB ({completed/1024**2/max(elapsed,.001):.2f} MiB/s)", flush=True)
    incomplete = folder / (name + ".incomplete")
    digest = hashlib.sha256()
    with incomplete.open("wb") as merged:
        for index,_,_ in ranges:
            with (parts/f"{index:05d}.part").open("rb") as stream:
                for block in iter(lambda:stream.read(1024**2),b""):
                    merged.write(block)
                    digest.update(block)
    if incomplete.stat().st_size != total or digest.hexdigest() != expected_hash:
        raise ValueError("SHA-256 khác chỉ mục PyTorch; không sử dụng wheel này.")
    incomplete.replace(target)
    print(f"SHA-256 khớp: {name}", flush=True)
    return {"file": str(target), "url": url, "sources": sources, "sha256": expected_hash, "bytes": total, "cached": False}


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=32,choices=range(1,65))
    parser.add_argument("--mirrors",action="store_true",help="Dùng thêm mirror có cùng kích thước; vẫn bắt buộc đúng SHA-256 chính thức.")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3,14):
        parser.error("Các wheel cố định này dành cho Windows Python 3.14; môi trường khác dùng requirements-cuda.txt.")
    # Chỉ áp dụng trong tiến trình tải: tránh tuyến IPv6 không ổn định.
    # Không sửa DNS, driver hay cấu hình mạng của Windows.
    original_lookup=socket.getaddrinfo
    def ipv4_lookup(host,port,family=0,type=0,proto=0,flags=0):
        return original_lookup(host,port,socket.AF_INET,type,proto,flags)
    socket.getaddrinfo=ipv4_lookup
    report = [download_wheel(name,digest,args.workers,args.mirrors) for name,digest in WHEELS]
    output = ROOT / "results" / "environment" / "cuda_wheel_downloads.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
