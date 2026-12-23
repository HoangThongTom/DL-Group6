"""Download all data used by the practice notebooks into ./data.

Usage:
    python scripts/prepare_data.py
"""
import io
import os
import tempfile
import urllib.request

import pandas as pd
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(ROOT, exist_ok=True)

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CIFAR_PARQUET = {
    "train": "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
}
RAW_FILES = {
    "tinyshakespeare.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "sample_images/bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
    "sample_images/zidane.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
}


def download_cifar10():
    out = os.path.join(ROOT, "cifar10")
    if os.path.isdir(os.path.join(out, "train")) and len(os.listdir(os.path.join(out, "train"))) == 10:
        print("CIFAR-10 already prepared")
        return
    tmp = tempfile.gettempdir()
    for split, url in CIFAR_PARQUET.items():
        pq = os.path.join(tmp, f"cifar_{split}.parquet")
        if not os.path.exists(pq):
            print("Downloading CIFAR-10", split)
            urllib.request.urlretrieve(url, pq)
        df = pd.read_parquet(pq)
        for c in CIFAR_CLASSES:
            os.makedirs(os.path.join(out, split, c), exist_ok=True)
        for i, row in enumerate(df.itertuples(index=False)):
            img = row.img
            if isinstance(img, dict):
                img = img["bytes"]
            if isinstance(img, (bytes, bytearray)):
                img = Image.open(io.BytesIO(img))
            img.convert("RGB").save(os.path.join(out, split, CIFAR_CLASSES[int(row.label)], f"{i:05d}.png"))
        print("Prepared CIFAR-10", split, len(df))


def download_raw_files():
    for name, url in RAW_FILES.items():
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)


def download_fashion_mnist():
    from torchvision import datasets
    datasets.FashionMNIST(root=ROOT, train=True, download=True)
    datasets.FashionMNIST(root=ROOT, train=False, download=True)
    print("FashionMNIST ready")


if __name__ == "__main__":
    download_cifar10()
    download_raw_files()
    download_fashion_mnist()
    print("All data ready in", ROOT)
