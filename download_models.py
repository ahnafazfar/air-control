"""
Download ONNX tracking weights for Air Control's swappable backends.

Usage:
  python download_models.py          # Lightweight CPU/GPU models (~22 MB total)
  python download_models.py --rtx    # Also downloads ResNet-50 high-accuracy models for NVIDIA RTX GPUs
"""

import argparse
import os
import urllib.request
import zipfile

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

BASE_MODELS = {
    "6drepnet_mobilenetv3.onnx": "https://github.com/yakhyo/head-pose-estimation/releases/download/weights/mobilenetv3_large.onnx",
    "mobileone_s0_gaze.onnx": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx",
}

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"

RTX_MODELS = {
    "6drepnet_resnet50.onnx": "https://github.com/yakhyo/head-pose-estimation/releases/download/weights/resnet50.onnx",
    "resnet50_gaze.onnx": "https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50_gaze.onnx",
}


def download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        print(f"[SKIP] Already exists: {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        return
    print(f"[GET]  Downloading {os.path.basename(dest)} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[OK]   Saved {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")


def download_vosk_model():
    target_dir = os.path.join(MODELS_DIR, VOSK_MODEL_NAME)
    if os.path.isdir(target_dir) and os.path.isdir(os.path.join(target_dir, "am")):
        print(f"[SKIP] Already exists: {VOSK_MODEL_NAME}")
        return
    zip_path = os.path.join(MODELS_DIR, f"{VOSK_MODEL_NAME}.zip")
    print(f"[GET]  Downloading offline voice model {VOSK_MODEL_NAME} (~40 MB) ...")
    urllib.request.urlretrieve(VOSK_MODEL_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(MODELS_DIR)
    os.remove(zip_path)
    print(f"[OK]   Extracted {target_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download ONNX & offline Voice models for Air Control.")
    parser.add_argument(
        "--rtx",
        action="store_true",
        help="Also download heavy ResNet-50 weights for CUDA / TensorRT acceleration on NVIDIA RTX GPUs.",
    )
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    targets = dict(BASE_MODELS)
    if args.rtx:
        targets.update(RTX_MODELS)

    for filename, url in targets.items():
        download_file(url, os.path.join(MODELS_DIR, filename))
    download_vosk_model()
    print("All requested models are ready.")


if __name__ == "__main__":
    main()
