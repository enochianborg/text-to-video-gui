
# -------------------------------------------------------------------
# Installer for Text-to-Video + Text-to-Audio Server (Maxwell SM 5.2)
# Optimized for Tesla M40 / GTX 9xx / Quadro M-series GPUs
# -------------------------------------------------------------------

import os
import sys
import subprocess
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODELS_DIR = ROOT / "models"
VIDEO_MODELS_DIR = MODELS_DIR / "video"
AUDIO_MODELS_DIR = MODELS_DIR / "audio"

OUTPUTS_DIR = ROOT / "outputs"
OUTPUT_AUDIO_DIR = OUTPUTS_DIR / "audio"
OUTPUT_VIDEO_DIR = OUTPUTS_DIR / "video"
OUTPUT_COMBINED_DIR = OUTPUTS_DIR / "combined"

CONFIG_FILE = ROOT / "config.json"
PRESETS_FILE = ROOT / "prompts.txt"


# -------------------------------------------------------------------
# Helper: run pip install
# -------------------------------------------------------------------

def pip_install(*args):
    print(f"[Installer] Installing: {' '.join(args)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *args])


# -------------------------------------------------------------------
# Step 1: Check Python version
# -------------------------------------------------------------------

def check_python_version():
    major, minor = sys.version_info.major, sys.version_info.minor
    print(f"[Installer] Python version detected: {major}.{minor}")

    if major < 3 or (major == 3 and minor < 10):
        print("[Installer] ERROR: Python 3.10+ is required.")
        sys.exit(1)


# -------------------------------------------------------------------
# Step 2: Install dependencies (Maxwell-safe)
# -------------------------------------------------------------------

def install_dependencies():
    print("[Installer] Installing dependencies for Maxwell SM 5.2 GPUs...")

    # Maxwell-compatible PyTorch (CUDA 11.8)
    pip_install(
        "torch==2.1.0+cu118",
        "torchvision==0.16.0+cu118",
        "torchaudio==2.1.0+cu118",
        "--index-url", "https://download.pytorch.org/whl/cu118"
    )

    # Remaining dependencies
    deps = [
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "moviepy",
        "fastapi",
        "uvicorn[standard]",
        "bark",
        "soundfile",
        "numpy"
    ]

    for d in deps:
        pip_install(d)

    print("[Installer] Dependencies installed (Maxwell-optimized).")


# -------------------------------------------------------------------
# Step 3: Create folder structure
# -------------------------------------------------------------------

def create_folders():
    print("[Installer] Creating folder structure...")

    VIDEO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_COMBINED_DIR.mkdir(parents=True, exist_ok=True)

    print("[Installer] Folders created.")


# -------------------------------------------------------------------
# Step 4: Create config.json and prompts.txt
# -------------------------------------------------------------------

def create_config_files():
    if not CONFIG_FILE.exists():
        print("[Installer] Creating config.json...")
        default_cfg = {
            "last_video_model": None,
            "voice_preset": "v2/en_speaker_6"
        }
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(default_cfg, f, indent=4)

    if not PRESETS_FILE.exists():
        print("[Installer] Creating prompts.txt...")
        PRESETS_FILE.write_text("", encoding="utf-8")

    print("[Installer] Config files ready.")


# -------------------------------------------------------------------
# Step 5: Launch main.py
# -------------------------------------------------------------------

def launch_main():
    print("[Installer] Launching main.py...")
    subprocess.run([sys.executable, "main.py"])


# -------------------------------------------------------------------
# Main installer flow
# -------------------------------------------------------------------

if __name__ == "__main__":
    print("====================================================")
    print(" Text-to-Video + Text-to-Audio Generator Installer")
    print("   Maxwell SM 5.2 Optimized Version (Tesla M40)")
    print("====================================================")

    check_python_version()
    install_dependencies()
    create_folders()
    create_config_files()

    print("[Installer] Installation complete.")
    print("[Installer] Starting the server...")

    launch_main()
