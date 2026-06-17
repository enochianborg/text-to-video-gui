#!/usr/bin/env python3
"""CLI helper to download one or more Hugging Face models into the local `models/` folder.

Usage:
    .venv\Scripts\python.exe fetch_models.py damo-vilab/text-to-video-ms-1.7b cerspense/zeroscope_v2_576w

This script imports the project's download helper and uses it to download models.
"""
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from 3main import download_model_from_hf, VIDEO_MODELS_DIR
except Exception:
    # import with valid module name
    import importlib.util
    spec = importlib.util.spec_from_file_location("appmod", str(ROOT / "3main.py"))
    appmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(appmod)
    download_model_from_hf = appmod.download_model_from_hf
    VIDEO_MODELS_DIR = appmod.VIDEO_MODELS_DIR

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: fetch_models.py <model-id> [model-id ...]")
        sys.exit(1)

    for mid in sys.argv[1:]:
        print(f"Downloading {mid} into {VIDEO_MODELS_DIR} ...")
        try:
            dest = download_model_from_hf(mid, VIDEO_MODELS_DIR)
            print(f"Downloaded to {dest}")
        except Exception as e:
            print(f"Failed to download {mid}: {e}")
*** End Patch