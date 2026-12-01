"""Start the local API and Next.js together for development."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DEFAULT_API = "http://127.0.0.1:8000"


def api_ready() -> bool:
    try:
        with urlopen(f"{DEFAULT_API}/api/health", timeout=1) as response:
            body = json.load(response)
            return response.status == 200 and isinstance(body, dict) and body.get("status") == "ok"
    except (OSError, URLError, ValueError):
        return False


def stop(process: subprocess.Popen | None) -> None:
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def main() -> int:
    api = None
    web = None
    def handle_termination(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handle_termination)
    try:
        custom_api = os.environ.get("API_BACKEND_URL")
        if custom_api:
            print("Using the configured API_BACKEND_URL", flush=True)
        elif api_ready():
            print("Using the existing API at http://127.0.0.1:8000", flush=True)
        else:
            print("Starting the InsureLLM API on http://127.0.0.1:8000", flush=True)
            api = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
                cwd=ROOT, start_new_session=True,
            )
            deadline = time.monotonic() + 30
            while not api_ready():
                if api.poll() is not None:
                    print("API failed to start. Check the message above and whether port 8000 is available.", file=sys.stderr)
                    return 1
                if time.monotonic() >= deadline:
                    print("API did not become ready within 30 seconds.", file=sys.stderr)
                    return 1
                time.sleep(0.25)
        web = subprocess.Popen(["npm", "run", "dev:web", "--", *sys.argv[1:]], cwd=FRONTEND, start_new_session=True)
        while True:
            web_status = web.poll()
            if web_status is not None:
                return web_status
            if api is not None and api.poll() is not None:
                print("API stopped unexpectedly; shutting down the frontend.", file=sys.stderr)
                return 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        return 0
    finally:
        # Terminal supervisors can forward Ctrl-C more than once during cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop(web)
        stop(api)


if __name__ == "__main__":
    raise SystemExit(main())
