

You should run the file install_check.py first to confirm installed dependencies.
Do not worry if the folders are fail because they autopopulate on first run. 
The only other thing required is the Model files must be placed in the /models folder 
You should run `install_check.py` first to confirm installed dependencies.
The `models/` folder will auto-populate for some workflows, but if you want
to run local generation you should place model files (or pointer files) into
the `models/` folder, or configure the code to use remote HF model IDs.

After confirming you have the basic environment:

- Run the installer helper:

    ```powershell
    .venv\Scripts\python.exe install.py
    # or, on some older NVIDIA GPUs:
    .venv\Scripts\python.exe install-maxwell52.py
    ```

- Start the server (local-only default):

    ```powershell
    # From project root (Windows PowerShell)
    .venv\Scripts\python.exe -m uvicorn 3main:app --host 127.0.0.1 --port 7860
    # Or using the included runner (opens a browser):
    .venv\Scripts\python.exe 3main.py
    ```

Local-only behavior and `ALLOW_REMOTE`
- By default the server only accepts requests from the local machine (loopback)
    to avoid accidentally exposing large-model endpoints or files. This includes
    browser access at `http://localhost:7860` or `http://127.0.0.1:7860` on the
    same machine.

- If you intentionally want to allow remote access (not recommended unless you
    understand the risks), set the environment variable `ALLOW_REMOTE=1` before
    starting the server. Example (PowerShell):

    ```powershell
    # Temporarily allow remote access for this process only
    $env:ALLOW_REMOTE = '1'
    .venv\Scripts\python.exe -m uvicorn 3main:app --host 0.0.0.0 --port 7860
    ```

    Note: enabling remote access without additional authentication or network
    protections can expose your machine. Consider using SSH port forwarding,
    firewall rules, or enabling a token/password if you must allow remote use.

Admin UI and debug endpoints
- An admin UI is available locally at `http://localhost:7860/admin`. It shows
    the persisted SSE event history and allows purging it. These endpoints are
    protected for local-only access by default.

Security recommendation
- Keep this server behind your local firewall and avoid exposing it publicly.
- If you need remote access, prefer SSH tunnels or add an admin token / HTTP
    Basic Auth before making it reachable on the network.

If you want, I can add optional token-based admin auth or update the README
with a short troubleshooting section — tell me which you'd prefer.

This file is deprecated. See `README.md` for usage, examples, and security notes.

Quick pointer:

    - Read `README.md` for instructions and `ALLOW_REMOTE`/`ADMIN_TOKEN` notes.
