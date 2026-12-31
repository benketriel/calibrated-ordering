#!/usr/bin/env python3
"""Install the isolated, pinned C-TeC robotics benchmark stack.

The upstream repository includes about 36 MB of MuJoCo assets.  We fetch the
exact revision instead of copying those assets into this repository, generate
the CALOR SAC trainer from the upstream RND scaffold, and apply a small audited
runtime patch.  Re-running this script is safe.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

UPSTREAM_URL = "https://github.com/FaisalAhmed0/c-tec.git"
UPSTREAM_COMMIT = "8775bc032cc67f5f72a60060472b4b1f0c01fcd9"
PATCH_VERSION = "calor-robotics-v10"


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def output(command: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-only", action="store_true", help="fetch and patch the source without creating/installing the venv"
    )
    parser.add_argument(
        "--python",
        default=shutil.which("python3.10") or sys.executable,
        help="Python used to create .venv-robotics (the reference stack used 3.10)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    checkout = root / ".robotics" / "c-tec"
    robotics_source = checkout / "ctec_robotics"
    marker = checkout / ".calor-patch-version"
    patch_path = root / "robotics" / "ctec_runtime.patch"

    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        run(["git", "clone", "--filter=blob:none", UPSTREAM_URL, str(checkout)])
    if not (checkout / ".git").is_dir():
        raise SystemExit(f"{checkout} exists but is not a Git checkout")

    has_commit = (
        subprocess.run(
            ["git", "cat-file", "-e", f"{UPSTREAM_COMMIT}^{{commit}}"],
            cwd=checkout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if not has_commit:
        run(["git", "fetch", "origin", UPSTREAM_COMMIT], cwd=checkout)
    if output(["git", "rev-parse", "HEAD"], cwd=checkout) != UPSTREAM_COMMIT:
        run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=checkout)
    if output(["git", "rev-parse", "HEAD"], cwd=checkout) != UPSTREAM_COMMIT:
        raise SystemExit("C-TeC checkout did not resolve to the required commit")

    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != PATCH_VERSION:
        # Reset only the ignored, dedicated checkout owned by this setup script.
        run(["git", "reset", "--hard", UPSTREAM_COMMIT], cwd=checkout)
        calor_source = (robotics_source / "rnd.py").read_text(encoding="utf-8")
        calor_source = calor_source.replace("RND", "CALOR").replace("rnd", "calor")
        (robotics_source / "calor.py").write_text(calor_source, encoding="utf-8")
        run(["git", "apply", "--whitespace=nowarn", str(patch_path)], cwd=checkout)
        marker.write_text(PATCH_VERSION + "\n", encoding="utf-8")

    if args.source_only:
        print(f"Pinned and patched robotics source is ready at {robotics_source}")
        return

    venv = root / ".venv-robotics"
    if not venv.exists():
        run([args.python, "-m", "venv", str(venv)])
    pip = venv / "bin" / "python"
    run([str(pip), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(pip), "-m", "pip", "install", "-r", str(root / "requirements-robotics.txt")])
    print(f"Robotics environment is ready: {venv}")


if __name__ == "__main__":
    main()
