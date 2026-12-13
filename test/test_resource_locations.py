import shutil
import sys

from src import ResourcePaths as paths
from src.EmbeddingStore import EmbeddingStore


def test_new_databases_share_user_root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "user_data_path", lambda name: tmp_path / name)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "old"))
    assert EmbeddingStore().path == tmp_path / "cache/embeddings/embeddings.sqlite3"
    assert paths.cache_path("recordings.sqlite3") == tmp_path / "cache/recordings.sqlite3"
    assert EmbeddingStore(tmp_path / "custom.db").path == tmp_path / "custom.db"


def test_frozen_library_from_unrelated_directory(tmp_path, monkeypatch):
    from src import ModelLibrary as library
    from src.ProcessingIdentity import model_path
    from scripts.build_binaries import verify_classifier_models

    lion = paths.resource_path("assets/models/Lion.audioclassifier")
    bundle = tmp_path / "Example.app/Contents/Frameworks"
    resources = bundle.parent / "Resources"
    bundle.mkdir(parents=True)
    resources.mkdir()
    if sys.platform == "win32":
        bundle = resources
    else:
        (bundle / "assets").symlink_to(resources / "assets", target_is_directory=True)
    shipped = resources / "assets/models"
    user = tmp_path / "profile/models"
    old = tmp_path / "legacy/models"
    for folder, filename in ((shipped, lion.name), (user, "User.audioclassifier"),
                             (old, "Previous.audioclassifier")):
        folder.mkdir(parents=True)
        shutil.copyfile(lion, folder / filename)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(library, "user_data_path", lambda name: user.parent / name)
    monkeypatch.setattr(library, "legacy_data_path", lambda name: old.parent / name)
    assert model_path(r"assets\perch_v2.onnx") == resources / "assets/perch_v2.onnx"
    assert model_path("custom.onnx") == tmp_path / "custom.onnx"
    assert verify_classifier_models(shipped) == (lion.name,)
    assert library.published_library_root() == user
    entries = library.available_models(user, None)
    assert {entry.source.parent for entry in entries} == {shipped, user, old}
    assert len(library.available_models(old, None)) == 1
