"""
setup_models.py
───────────────
Downloads the MediaPipe Tasks model bundle files required by
the Drowsiness Monitoring System.

Run ONCE before starting main.py:
    python setup_models.py

Models saved to:  models/
"""

import os
import urllib.request

MODELS_DIR = "models"

MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
}


def _reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = int(downloaded * 100 / max(total_size, 1))
    bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
    mb  = downloaded / (1024 * 1024)
    total_mb = total_size / (1024 * 1024)
    print(f"\r    [{bar}] {pct:3d}%  {mb:.1f}/{total_mb:.1f} MB", end="", flush=True)


def download_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    all_ok = True

    for name, url in MODELS.items():
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {name}  ({size:.1f} MB) — already downloaded")
            continue

        print(f"  ↓ Downloading {name} ...")
        try:
            urllib.request.urlretrieve(url, path, reporthook=_reporthook)
            print()  # newline after progress bar
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {name}  ({size:.1f} MB)")
        except Exception as e:
            print(f"\n  ✗ Failed: {e}")
            if os.path.exists(path):
                os.remove(path)
            all_ok = False

    return all_ok


if __name__ == "__main__":
    print("=" * 55)
    print("  MediaPipe Model Downloader")
    print("=" * 55)
    ok = download_models()
    if ok:
        print("\n  All models ready.  Run:  python main.py")
    else:
        print("\n  Some models failed. Check your internet connection.")
