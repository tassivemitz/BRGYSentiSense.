"""Admin launcher must stay quiet on import, and port 8552 must fall back when busy."""

import os
import socket
import subprocess
import sys
from pathlib import Path

os.environ["BRGY_AUTOLOAD"] = "0"
os.environ["BRGY_LOAD_TRANSFORMER"] = "0"
os.environ["BRGY_INIT_RAG"] = "0"
os.environ.pop("PORT", None)
os.environ.pop("FLET_SERVER_PORT", None)
os.environ.pop("FLET_FORCE_WEB_SERVER", None)

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from prototype_main import choose_dashboard_port

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sys\n"
                "os.environ.pop('BRGY_INITIAL_VIEW', None)\n"
                "import admin_dashboard\n"
                "print('VIEW', os.environ.get('BRGY_INITIAL_VIEW'))\n"
                "print('LOADED', 'prototype_main' in sys.modules)\n"
            ),
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    print(probe.stdout)
    if probe.returncode != 0:
        print(probe.stderr)
    check("import admin_dashboard exits cleanly", probe.returncode, 0)
    check("import does not set the admin view", "VIEW None" in probe.stdout, True)
    check("import does not load prototype_main", "LOADED False" in probe.stdout, True)

    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        held.bind(("127.0.0.1", 8552))
    except OSError:
        held.close()
        held = None
    try:
        host, port = choose_dashboard_port(8552)
    finally:
        if held is not None:
            held.close()
    check("busy 8552 stays on localhost", host, "127.0.0.1")
    check("busy 8552 moves off 8552", port != 8552, True)
    check("busy 8552 uses the next candidate", port, 8553)

    free_host, free_port = choose_dashboard_port(8577)
    check("free preferred port is kept", (free_host, free_port), ("127.0.0.1", 8577))

    print("failures:", failures or "none")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
