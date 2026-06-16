📄 CONTRIBUTING.md
Contributing to the Text‑to‑Video + Text‑to‑Audio Generator
First off — thank you for your interest in contributing.
This project is built to be open, modular, and community‑friendly.
Whether you’re fixing a bug, improving performance, adding a new model, or enhancing the UI, your help is appreciated.

🧭 How to Contribute
1. Fork the Repository
Create your own fork of the project and clone it locally.

Code
git clone https://github.com/YOUR_USERNAME/YOUR_FORK.git
2. Create a Feature Branch
Use a descriptive name.

Code
git checkout -b feature/add-new-video-model
3. Make Your Changes
Keep your code:

Clean

Documented

Consistent with the existing style

Free of hard‑coded paths

Compatible with Maxwell GPUs when possible

4. Test Your Changes
Before submitting a pull request:

Run install.py or install-maxwell52.py

Launch the server

Generate at least one video + audio clip

Confirm no regressions

5. Submit a Pull Request
Explain:

What you changed

Why you changed it

Any new dependencies

Any new models added

Any breaking changes

Clear, concise PRs get merged faster.

🧩 Adding New Video or Audio Models
You can add new models by placing them under:

Code
models/video/<model_name>/
models/audio/<model_name>/
If the model requires a HuggingFace repo ID, include a file:

Code
model_id.txt
Example:

Code
models/video/zeroscope/
    model_id.txt  →  cerspense/zeroscope_v2_576w
The system will automatically detect and load it.

🧪 Coding Standards
Please follow these guidelines:

Use Python 3.10+

Keep functions small and focused

Avoid unnecessary complexity

Use descriptive variable names

Prefer readability over cleverness

Maintain compatibility with PyTorch 2.1.0 + CUDA 11.8

Avoid adding features that require CUDA 12+ (breaks Maxwell GPUs)

🐛 Reporting Bugs
If you find a bug, include:

OS version

Python version

GPU model

PyTorch version

Steps to reproduce

Relevant logs or stack traces

This helps diagnose issues quickly.

🚀 Feature Requests
Feature ideas are welcome.
When suggesting a feature, include:

What problem it solves

Why it’s useful

How it fits into the project

Any model or library requirements

🛡️ Licensing
By contributing, you agree that your contributions will be licensed under the MIT License, the same license used by this project.

❤️ Thank You
Your contributions help make this project better for everyone.
Whether you’re fixing a typo or adding a new generation pipeline, you’re part of the project’s growth.