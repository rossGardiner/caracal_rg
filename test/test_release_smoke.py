"""Fast checks for the release gate. Native CI runs the actual frozen app."""

from pathlib import Path

import pytest

from scripts import build_binaries as build
from src import ReleaseSmoke


@pytest.mark.parametrize("platform", ["windows-x64", "linux-x64"])
@pytest.mark.parametrize("outcome", ["success", "early exit", "writes to install"])
def test_archive_gate(tmp_path, monkeypatch, platform, outcome):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    binary = tmp_path / "dist" / build.NAME / "demo"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"archived")
    archive = build.create_archive(platform)
    binary.write_bytes(b"not the release")

    def launch(command, *, cwd, env, check, timeout):
        extracted = Path(command[0])
        assert extracted.read_bytes() == b"archived"
        assert not cwd.is_relative_to(extracted.parent)
        assert env[build.CI_SMOKE_TEST_ENV] == env["CARACAL_RELEASE_TEST"] == "1"
        assert check and timeout > 0
        if outcome == "early exit":
            return
        if outcome == "writes to install":
            (extracted.parent / "cache").mkdir()
        (cwd / "release.log").write_text("Startup\nRELEASE TEST PASSED\n", encoding="utf-8")

    monkeypatch.setattr(build.subprocess, "run", launch)
    if outcome == "success":
        build.smoke_test(platform, archive, binary)
    else:
        reason = "modified" if outcome == "writes to install" else "without completing"
        with pytest.raises(RuntimeError, match=reason):
            build.smoke_test(platform, archive, binary)


def test_inference_failure_leaves_traceback(tmp_path, monkeypatch):
    def fail(workspace):
        raise RuntimeError("provider failed")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ReleaseSmoke, "run", fail)
    assert ReleaseSmoke.check_release(lambda: 0) != 0
    report = (tmp_path / "release.log").read_text(encoding="utf-8")
    assert "RuntimeError: provider failed" in report
    assert "RELEASE TEST PASSED" not in report
