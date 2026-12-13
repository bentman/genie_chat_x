"""Optional: make `genie` work from any folder by adding one folder to the user's PATH."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from app.api.launch import REPO_ROOT, shim_dir

SHIM_NAMES = ("genie.cmd",)
OLD_SHIM_NAMES = ("genie-launch.cmd",)  # written by earlier installs; removed on --install and --uninstall


def edit_path(current: str, folder: str, *, add: bool) -> str:
    """Add or remove one folder, leaving every other PATH entry exactly as it was."""

    def same(entry: str) -> bool:
        return os.path.normcase(entry.strip().strip('"').rstrip("\\")) == os.path.normcase(folder.rstrip("\\"))

    entries = current.split(";") if current else []
    if add:
        return current if any(same(e) for e in entries) else ";".join([*(entries if entries != [""] else []), folder])
    return ";".join(e for e in entries if not same(e))


def _update_user_path(*, add: bool) -> None:
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            current, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, kind = "", winreg.REG_EXPAND_SZ
        updated = edit_path(current, str(shim_dir()), add=add)
        if updated == current:
            return
        winreg.SetValueEx(key, "Path", 0, kind, updated)
    # Tell Explorer, so newly opened terminals see the change without signing out.
    ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, None)


def install() -> None:
    folder = shim_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target: Path = REPO_ROOT / "genie.cmd"
    for name in SHIM_NAMES:
        # cmd.exe reads batch files in the console (OEM) code page.
        (folder / name).write_text(f'@"{target}" %*\n', encoding="oem")
    for name in OLD_SHIM_NAMES:
        (folder / name).unlink(missing_ok=True)
    _update_user_path(add=True)


def uninstall() -> None:
    _update_user_path(add=False)
    for name in SHIM_NAMES + OLD_SHIM_NAMES:
        (shim_dir() / name).unlink(missing_ok=True)
    try:
        shim_dir().rmdir()
    except OSError:
        pass
