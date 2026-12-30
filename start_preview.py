"""One-click launcher for the local ArcCreate 3D hand analyzer preview server.

If required packages (pydantic, click) are missing from the active Python
environment (for example, macOS Homebrew PEP 668 externally-managed Python),
this script automatically creates and bootstraps a local `.venv` inside the
project folder and re-runs itself inside that virtual environment.
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
VENV_DIR = ROOT / ".venv"
REQUIRED_PACKAGES = ("pydantic", "click")


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _missing_packages() -> list[str]:
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return missing


def _in_target_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV_DIR.resolve()
    except OSError:
        return False


def _bootstrap_venv_and_reexec(missing: list[str]) -> None:
    venv_py = _venv_python(VENV_DIR)
    print(f"偵測到目前 Python 環境缺少相依套件：{', '.join(missing)}")
    if not _in_target_venv():
        try:
            if not venv_py.exists():
                print(f"正在建立獨立虛擬環境：{VENV_DIR} ...")
                venv.create(VENV_DIR, with_pip=True)
            check = subprocess.run(
                [str(venv_py), "-c", "import pydantic, click"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if check.returncode != 0:
                print("正在安裝相依套件到 .venv（可避開 macOS Homebrew PEP 668 限制）...")
                subprocess.check_call(
                    [str(venv_py), "-m", "pip", "install", *REQUIRED_PACKAGES]
                )
            print("正在使用 .venv 啟動預覽伺服器...")
            cmd = [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]]
            if os.name == "nt":
                raise SystemExit(subprocess.call(cmd))
            os.execv(str(venv_py), cmd)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"自動建立/安裝 .venv 失敗：{exc}")
            print("請改為手動執行以下指令：")
            print(f"  {sys.executable} -m venv .venv")
            if os.name == "nt":
                print(r"  .venv\Scripts\python.exe -m pip install pydantic click")
                print(r"  .venv\Scripts\python.exe start_preview.py")
            else:
                print("  .venv/bin/python -m pip install pydantic click")
                print("  .venv/bin/python start_preview.py")
            raise SystemExit(1) from exc
    print("虛擬環境中仍缺少相依套件，請手動執行：")
    print(f"  {sys.executable} -m pip install {' '.join(missing)}")
    raise SystemExit(1)


def main() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    missing = _missing_packages()
    if missing:
        _bootstrap_venv_and_reexec(missing)

    from aff_hand_analyzer.server import run_preview_server

    run_preview_server(host="127.0.0.1", port=8765, open_browser=True)


if __name__ == "__main__":
    main()
