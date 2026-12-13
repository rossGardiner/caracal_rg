"""Pipeline definitions are durable inside projects, not temporary JSON files."""
import json
from zipfile import ZipFile

import pytest

from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
from src.DetectionStore import DetectionStore
from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.ProjectFile import ProjectFile


def definition(name="Example"):
    return PipelineDefinition(name, "Fixture", (StageDefinition("high_pass_filter", "HPF", {"cutoff_hz": 90}),))


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "test.audioproj"
    classifiers = ActiveLearningClassifierStore(tmp_path / "classifiers.sqlite3")
    detections = DetectionStore(tmp_path / "detections.sqlite3")

    def save(pipelines):
        return ProjectFile.save(path, pipelines=pipelines, detection_store=detections,
                                classifier_store=classifiers, session={})
    return path, save


def test_save_and_load_preserve_order_and_editable_parameters(project, tmp_path):
    path, save = project
    expected = (definition("Second"), definition("First"))
    save(expected)
    payload = ProjectFile.open_into(path, tmp_path / "opened")
    assert tuple(PipelineDefinition.from_dict(p) for p in payload["pipelines"]) == expected
    assert payload["version"] == ProjectFile.VERSION
    assert set(p.name for p in (tmp_path / "opened").iterdir()) == set(ProjectFile.DATABASES)


def test_empty_save_replaces_existing_definitions(project):
    path, save = project
    save((definition(),))
    save(())
    assert ProjectFile.inspect(path)["pipelines"] == []


def test_duplicate_definitions_fail_without_overwriting_project(project):
    path, save = project
    save((definition(),))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="unique"):
        save((definition(), definition()))
    assert path.read_bytes() == original


@pytest.mark.parametrize("update", [
    {"version": -1}, {"format": "invalid"}, {"pipelines": {}}, {"session": []},
    {"classifiers": []}, {"pipelines": [definition().to_dict(), definition().to_dict()]},
])
def test_invalid_manifest_rejected(project, update):
    path, save = project
    save((definition(),))
    with ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    payload = json.loads(members[ProjectFile.MANIFEST])
    payload.update(update)
    members[ProjectFile.MANIFEST] = json.dumps(payload)
    with ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError):
        ProjectFile.inspect(path)


def test_atomic_save_failure_preserves_archive(project, monkeypatch):
    path, save = project
    save((definition(),))
    original = path.read_bytes()
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr("src.ProjectFile.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save((definition("Changed"),))
    assert path.read_bytes() == original
    assert not list(path.parent.glob(".audio-project-*.tmp"))


def test_partition_archive_roundtrip_and_legacy_import(tmp_path):
    from src.Partitions import PartitionCatalog
    from src.EmbeddingCorpus import EmbeddingRef
    path = tmp_path / 'large.audioproj'
    data = {'next_number': 2, 'space': {'pipeline_hash': 'p', 'embedding_name': 'm'}, 'chunk_duration': 5,
            'partitions': [{'number': 1, 'name': 'Large', 'blocks': [['r', 'c', [0, 350000]]]}]}
    session = {'partitions': data}
    ProjectFile.save(path, pipelines=[], session=session,
                     detection_store=DetectionStore(tmp_path / 'd.sqlite3'),
                     classifier_store=ActiveLearningClassifierStore(tmp_path / 'c.sqlite3'))
    assert session['partitions'] == data
    opened = ProjectFile.open_into(path, tmp_path / 'opened')
    assert PartitionCatalog.from_dict(opened['session']['partitions']).get(1).members[-1].ref == EmbeddingRef('r', 349999)
    with ZipFile(path) as archive:
        assert archive.getinfo(ProjectFile.PARTITIONS).file_size < 1000
        databases = {k: archive.read(k) for k in ProjectFile.DATABASES}
        manifest = json.loads(archive.read(ProjectFile.MANIFEST))
    with ZipFile(path, 'w') as archive:
        archive.writestr(ProjectFile.MANIFEST, json.dumps(manifest))
        for key, value in databases.items():
            archive.writestr(key, value)
    with pytest.raises(ValueError, match='partition'):
        ProjectFile.inspect(path)
    manifest['version'] = 3
    manifest['session'] = session
    part = data['partitions'][0]
    del part['blocks']
    part['members'] = [{'ref': {'recording_id': 'r', 'chunk_index': 5}, 'content_id': 'c'}]
    with ZipFile(path, 'w') as archive:
        archive.writestr(ProjectFile.MANIFEST, json.dumps(manifest))
        for key, value in databases.items():
            archive.writestr(key, value)
    legacy = ProjectFile.inspect(path)
    assert PartitionCatalog.from_dict(legacy['session']['partitions']).get(1).refs == (EmbeddingRef('r', 5),)
