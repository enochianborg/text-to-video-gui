import os
import subprocess
import sys
import importlib

REQUIRED_PACKAGES = [
    "torch",
    "diffusers",
    "moviepy",
    "bark",
    "numpy",
    "soundfile",
    "fastapi",
    "uvicorn",
    "faster_whisper"
]

FOLDERS = [
    "models",
    "models/audio",
    "outputs",
    "outputs/audio",
    "outputs/video",
    "outputs/combined"
]

CHROME_PATH = "C:/Program Files/Google/Chrome/Application/chrome.exe"
import shutil

def check_python():
    return sys.version.startswith("3.10")

def check_pip():
    try:
        subprocess.check_output(["pip", "--version"])
        return True
    except:
        return False

def check_package(pkg):
    try:
        importlib.import_module(pkg)
        return True
    except:
        return False

def check_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False

def check_folders():
    missing = []
    for f in FOLDERS:
        if not os.path.exists(f):
            missing.append(f)
    return missing

def check_chrome():
    return os.path.exists(CHROME_PATH)


def check_ffmpeg():
    return shutil.which('ffmpeg') is not None

def banner():
    print("\n==============================================")
    print("   TEXT-TO-VIDEO ENVIRONMENT CHECKER")
    print("==============================================\n")

def status(label, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")

def main():
    banner()

    status("Python 3.10.x Installed", check_python())
    status("pip Installed", check_pip())

    print("\nRequired Python Packages:")
    for pkg in REQUIRED_PACKAGES:
        status(f" - {pkg}", check_package(pkg))

    print("\nCUDA / GPU:")
    status("CUDA Available", check_cuda())

    print("\nFFmpeg:")
    status("ffmpeg on PATH", check_ffmpeg())

    print("\nFolder Structure:")
    missing = check_folders()
    if not missing:
        status("All required folders exist", True)
    else:
        status("Missing folders", False)
        for m in missing:
            print(f"   -> {m}")

    print("\nChrome Browser:")
    status("Chrome Installed", check_chrome())

    print("\n==============================================")
    print("   CHECK COMPLETE")
    print("==============================================\n")

if __name__ == "__main__":
    main()
