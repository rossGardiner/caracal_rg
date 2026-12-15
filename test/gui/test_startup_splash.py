import sys
from unittest.mock import Mock

import pytest


def test_splash_build_options(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QImage
    from scripts import build_binaries

    monkeypatch.setattr(build_binaries, "ROOT", tmp_path)
    assert build_binaries.splash_args("macos-arm64") == []
    assert build_binaries.splash_args("macos-x64") == []
    for platform in ("windows-x64", "linux-x64"):
        option, image = build_binaries.splash_args(platform)
        assert option == "--splash"
        assert not QImage(image).isNull()


@pytest.mark.parametrize("frozen,alive,expected", [
    (False, True, 0), (True, False, 0), (True, True, 1),
])
def test_close_only_live_bundled_splash(monkeypatch, frozen, alive, expected):
    from src.main import _close_startup_splash

    splash = Mock()
    splash.is_alive.return_value = alive
    monkeypatch.setitem(sys.modules, "pyi_splash", splash)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    _close_startup_splash()
    assert splash.close.call_count == expected


def test_source_splash_exits_when_parent_pipe_closes(monkeypatch):
    from src.main import _start_source_splash, _close_startup_splash

    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    import subprocess
    launch = subprocess.Popen

    def offscreen(*args, **kwargs):
        import os
        return launch(*args, **kwargs, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))

    monkeypatch.setattr(subprocess, "Popen", offscreen)
    helper = _start_source_splash()
    assert helper is not None
    try:
        _close_startup_splash(helper)
        assert helper.wait(timeout=10) == 0
    finally:
        if helper.poll() is None:
            helper.kill()
            helper.wait()


def test_frozen_and_headless_runs_skip_helper(monkeypatch):
    from src.main import _start_source_splash

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert _start_source_splash() is None
    monkeypatch.delenv("QT_QPA_PLATFORM")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert _start_source_splash() is None
