"""Build, archive and smoke-test the app named in ApplicationIdentity.py.

Executed by .github/workflows/build-binaries.yml on the target OS. The
application is intentionally built in onedir mode to keep Qt, PyTorch and
ONNX Runtime native libraries next to the executable.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
# python scripts/build_binaries.py starts with scripts/ on sys.path; explicitly
# include the repository root to import the same identity as the application.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.ApplicationIdentity import BINARY_NAME, CI_SMOKE_TEST_ENV  # noqa: E402

NAME = BINARY_NAME


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def ensure_parser_available() -> None:
    try:
        from caracal import SyslogParser  # noqa: F401
    except (ImportError, ModuleNotFoundError) as exc:
        raise SystemExit(
            "Cannot build the Caracal adapter: `from caracal import SyslogParser` "
            "failed. Install the parser package in GitHub Actions first. "
            "See BUILDING_BINARIES.md."
        ) from exc


def ensure_model_available() -> Path:
    """Get the Perch model and verify its SHA-256 before bundling.

    GitHub Actions must set PERCH_ONNX_URL and PERCH_ONNX_SHA256 as env vars.
    Developers can build offline when they already have a local model file.
    """
    model = ROOT / "assets" / "perch_v2.onnx"
    url = os.environ.get("PERCH_ONNX_URL", "").strip()
    checksum = os.environ.get("PERCH_ONNX_SHA256", "").strip().lower()

    if checksum and (len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum)):
        raise SystemExit("PERCH_ONNX_SHA256 must contain 64 hexadecimal characters")
    if os.environ.get("CI") and not checksum:
        raise SystemExit("PERCH_ONNX_SHA256 must be set for CI builds")

    def digest(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    if model.is_file() and model.stat().st_size > 0:
        if not checksum or digest(model) == checksum:
            print(f"Using Perch model: {model}", flush=True)
            return model
        if not url:
            raise SystemExit("Local Perch model checksum mismatch; set PERCH_ONNX_URL to redownload")
        print("Local Perch model checksum mismatch; downloading verified copy", flush=True)

    if not url:
        raise SystemExit(
            "Perch ONNX model is missing at assets/perch_v2.onnx. "
            "Set PERCH_ONNX_URL and PERCH_ONNX_SHA256 or provide a verified model locally."
        )
    if not url.startswith("https://"):
        raise SystemExit("PERCH_ONNX_URL must be an HTTPS URL")
    if not checksum:
        raise SystemExit("PERCH_ONNX_SHA256 is required when downloading the model")

    model.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=model.parent, prefix=".perch-", suffix=".part", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            req = urllib.request.Request(url, headers={"User-Agent": f"{NAME}-CI/1.0"})
            with urllib.request.urlopen(req, timeout=120) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    tmp.write(chunk)
        actual = digest(tmp_path)
        if actual != checksum:
            raise SystemExit(f"Perch model SHA-256 mismatch: expected {checksum}, got {actual}")
        if tmp_path.stat().st_size == 0:
            raise SystemExit("Downloaded Perch model is empty")
        os.replace(tmp_path, model)
        print(f"Downloaded and verified Perch ONNX model: {model}", flush=True)
        return model
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def verify_dummy_data(root: Path) -> None:
    """Fail the build if any of the three bundled sample sessions is missing."""
    for session_number in range(1, 4):
        session = root / f"session_{session_number:03d}"
        if not (session / "syslog.txt").is_file() or not any(session.rglob("*.wav")):
            raise SystemExit(
                f"Missing Caracal demo session at {session}. "
                "Each session needs a syslog.txt and at least one WAV file."
            )


def verify_classifier_models(root: Path, expected: tuple[str, ...] = ("Lion.audioclassifier",)) -> tuple[str, ...]:
    """Check the shared classifier assets using the application's own loader."""
    from src.ModelLibrary import ModelLibrary

    if not root.is_dir():
        raise SystemExit(f"Missing bundled classifier library: {root}")
    names = tuple(sorted(p.name for p in root.iterdir()
                         if p.is_file() and p.suffix.lower() == ".audioclassifier" and not p.name.startswith(".")))
    for name in expected:
        if name not in names:
            raise SystemExit(f"Missing bundled classifier: {root / name}")
    for name in names:
        package = root / name
        try:
            ModelLibrary.load(package)
        except Exception as exc:
            raise SystemExit(f"Invalid bundled classifier at {package}: {exc}") from exc
    return names


def splash_args(platform: str) -> list[str]:
    """Render once during the build. Only the bootloader displays this PNG."""
    if platform.startswith("macos"):
        return []  # PyInstaller does not support a splash on macOS.

    from PySide6.QtGui import QGuiApplication
    from src.StartupSplash import splash_image

    app = QGuiApplication.instance() or QGuiApplication(["build", "-platform", "offscreen"])
    image = splash_image(app)
    path = ROOT / "build" / "startup.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(path)):
        raise SystemExit(f"Cannot write startup image to {path}")
    return ["--splash", str(path)]


def bundle(platform: str, model: Path) -> Path:
    # Real user recordings and embedding caches are referenced by path, not bundled.
    # Only the small synthetic sample dataset is packaged into the application.
    dummy_data = ROOT / "assets" / "dummy_data"
    verify_dummy_data(dummy_data)
    classifier_models = ROOT / "assets" / "models"
    classifier_names = verify_classifier_models(classifier_models)
    # During the application rename this resource was called caracal.qss.
    # Accept either checkout layout, and bundle both names so either version
    # of ApplicationTheme.py can find the stylesheet at runtime.
    styles_dir = ROOT / "src" / "styles"
    stylesheet = next((p for p in (
        styles_dir / "application.qss", styles_dir / "caracal.qss"
    ) if p.is_file()), None)
    if stylesheet is None:
        raise SystemExit(
            "Missing stylesheet: expected src/styles/application.qss or "
            "src/styles/caracal.qss. Check that the stylesheet is tracked by git."
        )

    staged_styles = ROOT / "build" / "ci-styles"
    staged_styles.mkdir(parents=True, exist_ok=True)
    for filename in ("application.qss", "caracal.qss"):
        shutil.copyfile(stylesheet, staged_styles / filename)
    print(f"Bundling stylesheet from {stylesheet.relative_to(ROOT)}", flush=True)

    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        # Keep support files beside the executable on Windows/Linux. macOS
        # .app bundles retain their native Contents/Frameworks layout.
        *([] if platform.startswith("macos") else ["--contents-directory", "."]),
        *splash_args(platform),
        "--name", NAME,
        "--paths", str(ROOT),
        "--add-data", f"{model}{os.pathsep}assets",
        "--add-data", f"{dummy_data}{os.pathsep}assets/dummy_data",
        "--add-data", f"{classifier_models}{os.pathsep}assets/models",
        "--add-data", f"{staged_styles / 'application.qss'}{os.pathsep}src/styles",
        "--add-data", f"{staged_styles / 'caracal.qss'}{os.pathsep}src/styles",
        # PipelineFactory loads the Caracal stage dynamically. Make sure it
        # and the parser integration are included, not just the entrypoint.
        "--hidden-import", "src.CaracalStreamer",
        "--collect-all", "caracal",
        "--collect-submodules", "onnxruntime",
        "--collect-binaries", "onnxruntime",
        str(ROOT / "src" / "main.py"),
    ]
    run(args)

    # Check the generated distribution, not just the source checkout. This
    # guards against accidentally shipping a build with missing assets.
    if platform.startswith("macos"):
        bundled_assets = ROOT / "dist" / f"{NAME}.app" / "Contents" / "Resources" / "assets"
    else:
        bundled_assets = ROOT / "dist" / NAME / "assets"
    verify_dummy_data(bundled_assets / "dummy_data")
    print(f"Bundled Caracal example data: {bundled_assets / 'dummy_data'}", flush=True)
    verify_classifier_models(bundled_assets / "models", expected=classifier_names)
    print(f"Bundled classifiers: {', '.join(classifier_names)}", flush=True)

    if platform.startswith(("windows", "linux")):
        # A frozen CUDA provider library is required for a GPU-capable build.
        # Its presence does not prove inference works on customers' hardware.
        bundled_root = ROOT / "dist" / NAME
        if not any(bundled_root.rglob("*onnxruntime_providers_cuda*")):
            raise SystemExit(
                "GPU-enabled build is missing ONNX Runtime's CUDA provider library. "
                "Check the onnxruntime-gpu install and PyInstaller collection."
            )

    if platform.startswith("macos"):
        expected = ROOT / "dist" / f"{NAME}.app" / "Contents" / "MacOS" / NAME
    else:
        suffix = ".exe" if platform.startswith("windows") else ""
        expected = ROOT / "dist" / NAME / f"{NAME}{suffix}"
    if not expected.is_file():
        raise SystemExit(f"PyInstaller did not create the expected executable: {expected}")
    return expected


def bundle_snapshot(directory: Path):
    result = {}
    for path in directory.rglob("*"):
        stat = path.lstat()
        result[path.relative_to(directory)] = (stat.st_size, stat.st_mtime_ns)
    return result


def smoke_test(platform: str, archive: Path, executable: Path) -> None:
    """Test the exact artifact that will be uploaded, away from the checkout."""
    with tempfile.TemporaryDirectory(prefix="release test ") as temp:
        root = Path(temp)
        install = root / "install"
        install.mkdir()
        if platform.startswith("macos"):
            run(["ditto", "-x", "-k", str(archive), str(install)])
        elif platform.startswith("windows"):
            with zipfile.ZipFile(archive) as package:
                package.extractall(install)
        else:
            with tarfile.open(archive) as package:
                package.extractall(install, filter="data")

        binary = install / executable.relative_to(ROOT / "dist")
        workspace = root / "work"
        workspace.mkdir()
        home = root / "profile"
        home.mkdir()
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PERCH_ONNX_URL"):
            env.pop(key, None)
        env.update(HOME=str(home), USERPROFILE=str(home), QT_QPA_PLATFORM="offscreen",
                   CARACAL_RELEASE_TEST="1")
        for key in ("APPDATA", "LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            (home / key).mkdir()
            env[key] = str(home / key)
        env[CI_SMOKE_TEST_ENV] = "1"
        before = bundle_snapshot(install)
        log = workspace / "release.log"
        try:
            subprocess.run([str(binary), "-platform", "offscreen"], cwd=workspace,
                           env=env, check=True, timeout=600)
        finally:
            report = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            print(report or "Executable produced no release log", flush=True)
        if not report.rstrip().endswith("\nRELEASE TEST PASSED"):
            raise RuntimeError("Executable exited without completing the release test")
        after = bundle_snapshot(install)
        if before != after:
            changed = [str(p) for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
            raise RuntimeError(f"Application modified the install directory: {changed[:10]}")


def create_archive(platform: str) -> Path:
    release = ROOT / "release"
    release.mkdir(exist_ok=True)

    if platform.startswith("macos"):
        app = ROOT / "dist" / f"{NAME}.app"
        output = release / f"{NAME}-{platform}.zip"
        # ditto preserves symlinks, permissions and bundle metadata. The
        # ordinary Python zipfile writer is NOT sufficient for a macOS .app.
        run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent",
             str(app), str(output)])
    elif platform.startswith("windows"):
        directory = ROOT / "dist" / NAME
        output = release / f"{NAME}-{platform}.zip"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True) as archive:
            for source in sorted(directory.rglob("*")):
                if source.is_file():
                    archive.write(source, f"{NAME}/{source.relative_to(directory).as_posix()}")
    else:
        directory = ROOT / "dist" / NAME
        output = release / f"{NAME}-{platform}.tar.gz"
        with tarfile.open(output, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            archive.add(directory, arcname=NAME)

    if not output.is_file() or output.stat().st_size == 0:
        raise SystemExit(f"Packaging failed: {output}")
    print(f"Created: {output} ({output.stat().st_size / (1024**2):.1f} MiB)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True, choices=(
        "windows-x64", "linux-x64", "macos-arm64", "macos-x64"
    ))
    args = parser.parse_args()
    # The offscreen smoke test has no display for the bootloader's Tk window.
    os.environ["PYINSTALLER_SUPPRESS_SPLASH_SCREEN"] = "1"
    ensure_parser_available()
    model = ensure_model_available()
    executable = bundle(args.platform, model)
    archive = create_archive(args.platform)
    smoke_test(args.platform, archive, executable)


if __name__ == "__main__":
    main()
