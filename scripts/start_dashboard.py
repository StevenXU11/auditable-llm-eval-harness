from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


REQUIRED_IMPORTS = "streamlit, streamlit.web.cli, jsonschema, pdfplumber, pypdfium2, rapidocr_onnxruntime"


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1.0) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _open_when_ready(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _healthy(url):
            webbrowser.open(url, new=2)
            return
        time.sleep(0.25)


def _environment(root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    runtime = root / "artifacts" / ".runtime_deps"
    source = root / "src"
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(runtime), str(source), *([existing] if existing else [])]
    )
    temporary = root / "artifacts" / ".launcher_tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    environment["TEMP"] = str(temporary)
    environment["TMP"] = str(temporary)
    environment["TMPDIR"] = str(temporary)
    return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and start the local LLM Eval dashboard.")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
        print("Python 3.10, 3.11, or 3.12 is required.", file=sys.stderr)
        return 2
    if sys.platform == "darwin":
        try:
            macos_major = int(platform.mac_ver()[0].split(".", 1)[0])
        except (ValueError, IndexError):
            macos_major = 0
        if macos_major and macos_major < 12:
            print("macOS 12 or later is required by the bundled OCR dependencies.", file=sys.stderr)
            return 2

    root = Path(__file__).resolve().parents[1]
    runtime = root / "artifacts" / ".runtime_deps"
    runtime.mkdir(parents=True, exist_ok=True)
    environment = _environment(root)

    print("[1/3] Checking the isolated project runtime...", flush=True)
    check = subprocess.run(
        [sys.executable, "-c", f"import {REQUIRED_IMPORTS}"],
        cwd=root,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if check.returncode:
        print("Installing declared dependencies into artifacts/.runtime_deps ...", flush=True)
        install = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--target",
                str(runtime),
                "-r",
                str(root / "requirements.txt"),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        if install.returncode:
            print("Failed to install project dependencies.", file=sys.stderr)
            return install.returncode

    print("[2/3] Validating the public Dataset and Rubric Registry...", flush=True)
    validation = subprocess.run(
        [sys.executable, str(root / "run_cli.py"), "validate"],
        cwd=root,
        env=environment,
        check=False,
    )
    if validation.returncode:
        print("Project validation failed; the dashboard was not started.", file=sys.stderr)
        return validation.returncode

    url = f"http://127.0.0.1:{args.port}"
    print(f"[3/3] Starting the local dashboard: {url}", flush=True)
    print("Press Ctrl+C to stop the service.", flush=True)
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(root / "app.py"),
        "--global.developmentMode=false",
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={args.port}",
    ]
    try:
        return subprocess.run(command, cwd=root, env=environment, check=False).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
