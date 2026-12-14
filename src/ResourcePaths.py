"""Locate packaged resources and writable per-user files."""

import os
import sys
from pathlib import Path

from src.ApplicationIdentity import STORAGE_DIRECTORY, existing_or_default_path


def resource_path(relative_path: str) -> Path:
    """Return an absolute path for an asset shipped with the application."""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return (root / relative_path).resolve()


def recording_root(path: str) -> str:
    """Only the built-in demo alias is relative to the application."""
    if path.replace("\\", "/") == "assets/dummy_data":
        return str(resource_path("assets/dummy_data"))
    return path


def user_data_path(relative_path: str) -> Path:
    """Resolve writable app data independently of Qt application startup."""
    from PySide6.QtCore import QStandardPaths

    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    if not location or not Path(location).is_absolute():
        raise RuntimeError("No absolute user data directory available")
    return Path(location) / STORAGE_DIRECTORY / relative_path


def legacy_data_path(name: str) -> Path:
    """Previous releases used the XDG layout even on Windows and macOS."""
    root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return existing_or_default_path(root.expanduser(), name)


def cache_path(name: str) -> Path:
    """Reuse existing databases in place, including large embedding stores."""
    target = user_data_path("cache") / name
    if target.exists():
        return target
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    previous = base / STORAGE_DIRECTORY / name
    return previous if previous.exists() else target
