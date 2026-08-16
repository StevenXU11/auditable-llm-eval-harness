from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any


def _healthy(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/_stcore/health", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def dashboard_url(port: int, run_id: str | None = None) -> str:
    base = f"http://127.0.0.1:{port}"
    if not run_id:
        return base
    return f"{base}/?{urllib.parse.urlencode({'run': run_id})}"


def _runtime_pythonpath(root: Path, environment: dict[str, str]) -> str:
    entries = [root / "artifacts" / ".runtime_deps", root / "src"]
    existing = environment.get("PYTHONPATH")
    values = [str(path) for path in entries if path.is_dir()]
    if existing:
        values.append(existing)
    return os.pathsep.join(values)


def open_dashboard(
    root: Path,
    *,
    run_id: str | None = None,
    port: int = 8501,
    open_browser: bool = True,
    wait_seconds: float = 15.0,
) -> dict[str, Any]:
    """Start the local read-only dashboard if needed, then open the selected Run."""
    root = root.resolve()
    app = root / "app.py"
    if not app.is_file():
        raise FileNotFoundError(f"Dashboard entrypoint is missing: {app}")

    health_base = f"http://127.0.0.1:{port}"
    url = dashboard_url(port, run_id)
    started = False
    if not _healthy(health_base):
        log_dir = root / "artifacts" / "dashboard"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "dashboard.log"
        environment = os.environ.copy()
        environment["LLM_EVAL_PROJECT_ROOT"] = str(root)
        environment["PYTHONPATH"] = _runtime_pythonpath(root, environment)
        command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--global.developmentMode=false",
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
        ]
        creationflags = 0
        popen_options: dict[str, Any] = {}
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        else:
            popen_options["start_new_session"] = True
        with log_path.open("ab") as log:
            subprocess.Popen(
                command,
                cwd=root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
                **popen_options,
            )
        started = True
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline and not _healthy(health_base):
            time.sleep(0.25)
        if not _healthy(health_base):
            raise RuntimeError(f"Dashboard did not become ready; inspect {log_path}")

    browser_opened = bool(open_browser and webbrowser.open(url, new=2))
    return {"url": url, "started": started, "browser_opened": browser_opened}
