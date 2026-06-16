📘 README — Text‑to‑Video + Text‑to‑Audio Generation Server (UI + API)
🎥 Overview
This project is a local, free, offline text‑to‑video and text‑to‑audio generation system.
It runs entirely on your machine using Python and open‑source models.

It provides:

A browser‑based UI (FastAPI + HTML)

Text‑to‑video generation

Text‑to‑speech generation

Audio/video synchronization

Negative prompts for both video and audio

A preset system for saving/loading prompt sets

A model‑selection dropdown (video + audio)

Automatic timestamped output files

A1111‑style folder structure

Installer script for dependencies

Everything runs locally — no cloud, no API keys, no external services.

🧠 Features
✔ Text‑to‑Video Generation
Uses free, open‑source diffusion models to generate short video clips from text prompts.

✔ Text‑to‑Audio Generation
Uses Bark or XTTS to generate natural speech from text.

✔ Audio/Video Sync
The system automatically matches audio length to video duration.

✔ Negative Prompts
Both video and audio support negative prompts to remove unwanted elements.

✔ Preset System
Save and load prompt sets with:

Video prompt

Video negative prompt

Audio prompt

Audio negative prompt

Short description

Presets are stored in prompts.txt and loaded at startup.

✔ Model Selection
Choose between multiple video and audio models stored in:

Code
models/video/
models/audio/
The system remembers the last used models via config.json.

✔ Timestamped Outputs
All generated files are saved as:

Code
audio-MM-DD-YYYY-HH-MM-SS.wav
video-MM-DD-YYYY-HH-MM-SS.mp4
combined-MM-DD-YYYY-HH-MM-SS.mp4
✔ Output Folder Structure
Automatically created on first run:

Code
outputs/
    audio/
    video/
    combined/
✔ Installer Script
install.py installs all dependencies and then launches main.py.

📁 Folder Structure
Code
project_root/
│
├─ main.py
├─ install.py
├─ README.md
├─ config.json
├─ prompts.txt
│
├─ models/
│   ├─ video/
│   └─ audio/
│
└─ outputs/
    ├─ audio/
    ├─ video/
    └─ combined/
📦 Recommended Free Models (Fully Legal to Use)
These models are free, open‑source, and compatible with your system.

🎥 Video Models (Text‑to‑Video)
ModelScope T2V (Recommended)
HuggingFace:
https://huggingface.co/damo-vilab/text-to-video-ms-1.7b (huggingface.co in Bing)

License: Apache 2.0

Works well on older GPUs

Good for short clips (24–48 frames)

ZeroScope V2
HuggingFace:
https://huggingface.co/cerspense/zeroscope_v2_576w (huggingface.co in Bing)

License: MIT

Lightweight, fast, good for stylized video

CogVideoX (Heavier)
HuggingFace:
https://huggingface.co/THUDM/CogVideoX-2B (huggingface.co in Bing)

License: Apache 2.0

Better quality, more VRAM required

🔊 Audio Models (Text‑to‑Speech)
Bark Small (Recommended)
HuggingFace:
https://huggingface.co/suno/bark-small

License: MIT

Natural voices

Supports tone, speed, and speaker presets

XTTS v2
HuggingFace:
https://huggingface.co/coqui/XTTS-v2

License: Apache 2.0

High‑quality multilingual TTS

Supports voice cloning

🚀 Installation
Run:

Code
python install.py
This will:

Install all dependencies

Create folder structure

Create config files

Launch the main server

Then open:

Code
http://localhost:8000
🎮 Usage
Enter your video prompt

Enter your video negative prompt

Enter your audio prompt

Enter your audio negative prompt

Choose video/audio models

Adjust toolbar settings (FPS, length, voice, tone, etc.)

Click Generate

Download or preview your output files

⚖️ Licensing & Legal Notes
Your code is your own — you may license it however you want (MIT recommended).

You may not redistribute model weights.

You may link to model download pages.

All recommended models are under MIT or Apache 2.0, which allow:

commercial use

modification

distribution

referencing

You are fully compliant as long as you do not upload the model files themselves.