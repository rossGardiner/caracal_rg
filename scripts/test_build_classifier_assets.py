"""Exercise classifier packaging without a full PyInstaller build."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import build_binaries as build
from src.ModelLibrary import ModelLibrary


class ClassifierAssetsTests(unittest.TestCase):
    def test_source_classifier_valid(self):
        self.assertIn("lion", build.verify_classifier_models(build.ROOT / "assets" / "models"))

    def test_missing_or_invalid_classifier_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            with self.assertRaisesRegex(SystemExit, "Missing bundled classifier library"):
                build.verify_classifier_models(models)
            models.mkdir()
            with self.assertRaisesRegex(SystemExit, "Missing bundled classifier:"):
                build.verify_classifier_models(models)
            shutil.copytree(build.ROOT / "assets" / "models" / "lion", models / "lion")
            (models / "lion" / "weights.pt").write_bytes(b"invalid weights")
            with self.assertRaisesRegex(SystemExit, "Invalid bundled classifier"):
                build.verify_classifier_models(models)

    def test_bundle_and_install_all_platforms(self):
        for platform in ("windows-x64", "linux-x64", "macos-arm64", "macos-x64"):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                shutil.copytree(build.ROOT / "assets", root / "assets")
                (root / "src" / "styles").mkdir(parents=True)
                (root / "src" / "styles" / "application.qss").touch()
                model = root / "assets" / "perch_v2.onnx"
                model.touch()
                mac = platform.startswith("macos")
                dist = root / "dist" / (f"{build.NAME}.app" if mac else build.NAME)
                resources = dist / "Contents" / "Resources" if mac else dist
                executable = (dist / "Contents" / "MacOS" / build.NAME if mac else
                              dist / (build.NAME + (".exe" if platform.startswith("windows") else "")))

                def freeze(args, include_classifiers=True):
                    data = [args[i + 1] for i, arg in enumerate(args) if arg == "--add-data"]
                    self.assertIn(f"{root / 'assets' / 'models'}{os.pathsep}assets/models", data)
                    for entry in data:
                        source, destination = entry.rsplit(os.pathsep, 1)
                        if destination == "assets/models" and not include_classifiers:
                            continue
                        source, destination = Path(source), resources / destination
                        if source.is_dir():
                            shutil.copytree(source, destination, dirs_exist_ok=True)
                        else:
                            destination.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source, destination / source.name)
                    executable.parent.mkdir(parents=True, exist_ok=True)
                    executable.touch()
                    (dist / "onnxruntime_providers_cuda.test").touch()

                with patch.object(build, "ROOT", root), patch.object(build, "run", side_effect=lambda args: freeze(args, False)):
                    with self.assertRaisesRegex(SystemExit, "Missing bundled classifier library"):
                        build.bundle(platform, model)
                with patch.object(build, "ROOT", root), patch.object(build, "run", side_effect=freeze):
                    self.assertEqual(build.bundle(platform, model), executable)
                library = ModelLibrary(root / "user-models")
                with patch.object(sys, "_MEIPASS", str(resources), create=True):
                    library.seed_bundled_models()
                    self.assertEqual([data["name"] for _, data in library.entries()], ["Lion"])
                    library.seed_bundled_models()
                    self.assertEqual(len(library.entries()), 1)


if __name__ == "__main__":
    unittest.main()
