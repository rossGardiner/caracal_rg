"""Versioned, portable application project archives.

A .audioproj contains project metadata and consistent snapshots of working
classifiers and detections. Published models, recordings and embedding caches
remain external.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, BadZipFile

from src.PipelineDefinition import PipelineDefinition
from src.PreparationProgress import PreparationReporter
from src.ReviewSession import decode_review_sessions
from src.ApplicationIdentity import (
    PROJECT_EXTENSION, PROJECT_FORMAT,
)


class ProjectFile:
    VERSION = 10
    PARTITIONS = "partitions.json"
    EXTENSION = PROJECT_EXTENSION
    FORMAT = PROJECT_FORMAT
    OPEN_FILTER = f"Project files (*{EXTENSION});;All files (*)"
    SAVE_FILTER = f"Project files (*{EXTENSION})"
    MANIFEST = "project.json"
    DETECTIONS = "detections.sqlite3"
    CLASSIFIERS = "classifiers.sqlite3"
    DATABASES = {DETECTIONS: {"detections", "detection_runs"},
                 CLASSIFIERS: {"classifiers", "revisions", "library_state"}}
    # Avoid extracting unexpected paths, and reject huge decompression bombs.
    MAX_MANIFEST_BYTES = 64 * 1024 * 1024
    MAX_ASSET_BYTES = 64 * 1024 * 1024 * 1024
    @classmethod
    def _validate_manifest(cls, payload):
        if not isinstance(payload, dict) or payload.get("format") != cls.FORMAT:
            raise ValueError("Not a supported project file")
        if payload.get("version") not in (3, 4, 5, 6, 7, 8, 9, cls.VERSION):
            raise ValueError(f"Unsupported project version: {payload.get('version')!r}")
        if "classifiers" in payload:
            raise ValueError("Classifier definitions belong in the project classifier database")
        if not isinstance(payload.get("pipelines"), list):
            raise ValueError("Project pipelines must be a list")
        if not isinstance(payload.get("session"), dict):
            raise ValueError("Project session must be an object")
        pipelines = tuple(PipelineDefinition.from_dict(item) for item in payload["pipelines"])
        if len({item.name for item in pipelines}) != len(pipelines):
            raise ValueError("Project pipeline names must be unique")
        # Detection history can outlive a deleted working classifier.
        decode_review_sessions(payload["session"].get("review_sessions", ()))
        from src.Partitions import PartitionCatalog
        PartitionCatalog.from_dict(payload["session"].get("partitions", {}))
        return pipelines

    @classmethod
    def save(cls, path, *, pipelines, detection_store, classifier_store, session, progress=None):
        """Write a complete, atomic project snapshot without modifying stores."""
        reporter = PreparationReporter(progress)
        reporter.update("Preparing project metadata")
        path = Path(path).expanduser().resolve()
        pipelines = tuple(pipelines)
        payload = {
            "format": cls.FORMAT,
            "version": cls.VERSION,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "external_files": (
                "Audio recordings, published library models, pipeline model files and embedding caches "
                "are referenced by IDs or paths and are NOT bundled."
            ),
            "pipelines": [item.to_dict() for item in pipelines],
            "session": dict(session),
        }
        cls._validate_manifest(payload)
        partitions = None
        if "partitions" in session:
            partitions = json.dumps(session["partitions"], separators=(",", ":"), ensure_ascii=False).encode()
            if len(partitions) > cls.MAX_MANIFEST_BYTES:
                raise ValueError("Project partition metadata is too large to save")
            payload["session"]["partitions"] = cls.PARTITIONS
        # Encode before creating the temporary archive so validation errors
        # never leave a partial file behind.
        manifest = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if len(manifest) > cls.MAX_MANIFEST_BYTES:
            raise ValueError("Project metadata is too large to save")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".audio-project-", suffix=".tmp", dir=path.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            with tempfile.TemporaryDirectory(prefix="audio-project-snapshot-") as temporary:
                # SQLite backup also captures committed WAL rows. Both stores
                # belong to this project; the caller excludes concurrent edits.
                sources = {cls.DETECTIONS: detection_store.path,
                           cls.CLASSIFIERS: classifier_store.path}
                for member, source_path in sources.items():
                    source_path = Path(source_path)
                    if not source_path.is_file():
                        raise FileNotFoundError(f"Project database missing: {source_path}")
                    with closing(sqlite3.connect(source_path, timeout=30)) as source:
                        cls._check_database(source, member)
                        with closing(sqlite3.connect(Path(temporary) / member)) as target:
                            stage = f"Snapshotting {cls._asset_name(member)} (pages)"
                            reporter.update(stage)
                            def copied(status, remaining, total):
                                if total > 0:
                                    reporter.update(stage, total - remaining, total)
                            source.backup(target, pages=128, progress=copied)
                with ZipFile(temp_path, "w", compression=ZIP_DEFLATED,
                             allowZip64=True) as archive:
                    archive.writestr(cls.MANIFEST, manifest)
                    if partitions is not None:
                        archive.writestr(cls.PARTITIONS, partitions)
                    for member in sources:
                        asset = Path(temporary) / member
                        with asset.open('rb') as source, archive.open(member, 'w', force_zip64=True) as target:
                            cls._copy_asset(source, target, asset.stat().st_size, reporter,
                                            f"Compressing {cls._asset_name(member)} (bytes)")
            reporter.update("Finalising project save")
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return path

    @classmethod
    def _asset_name(cls, member):
        return 'detections' if member == cls.DETECTIONS else 'classifiers'

    @staticmethod
    def _copy_asset(source, target, total, reporter, stage):
        completed = 0
        reporter.update(stage, completed, total)
        while block := source.read(1024 * 1024):
            target.write(block)
            completed += len(block)
            reporter.update(stage, completed, total)

    @classmethod
    def inspect(cls, path):
        """Validate the manifest and archive members without extracting anything."""
        try:
            with ZipFile(path, "r") as archive:
                return cls._inspect_archive(archive)
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid project archive: {exc}") from exc

    @classmethod
    def _inspect_archive(cls, archive):
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Project archive contains duplicate filenames")
        if cls.MANIFEST not in names:
            raise ValueError("Project is missing its manifest")
        if archive.getinfo(cls.MANIFEST).file_size > cls.MAX_MANIFEST_BYTES:
            raise ValueError("Project manifest is too large")
        payload = json.loads(archive.read(cls.MANIFEST))
        expected = {cls.MANIFEST, *cls.DATABASES}
        if isinstance(payload, dict) and payload.get("version") in (4, 5, 6, 7, 8, 9, cls.VERSION):
            session = payload.get("session")
            if isinstance(session, dict) and "partitions" in session:
                if session["partitions"] != cls.PARTITIONS or cls.PARTITIONS not in names:
                    raise ValueError("Invalid or missing project partition data")
                expected.add(cls.PARTITIONS)
                if archive.getinfo(cls.PARTITIONS).file_size > cls.MAX_MANIFEST_BYTES:
                    raise ValueError("Project partition metadata is too large")
                session["partitions"] = json.loads(archive.read(cls.PARTITIONS))
        cls._validate_manifest(payload)
        if set(names) != expected:
            raise ValueError("Project contains missing or unexpected files")
        for member in cls.DATABASES:
            if archive.getinfo(member).file_size > cls.MAX_ASSET_BYTES:
                raise ValueError(f"Project database is too large: {member}")
        return payload

    @classmethod
    def open_into(cls, path, directory, *, progress=None):
        """Load a project into isolated per-session stores, never global config.

        Only allowlisted paths are written; ZipFile.extractall is deliberately
        avoided to exclude directory traversal via a malicious archive.
        """
        reporter = PreparationReporter(progress)
        reporter.update("Reading project metadata")
        path = Path(path).expanduser().resolve()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # Validate and extract the same open archive, not a second file that
        # could have been replaced between inspection and extraction.
        with ZipFile(path, "r") as archive:
            payload = cls._inspect_archive(archive)
            for member in cls.DATABASES:
                with archive.open(member, "r") as source, (directory / member).open("wb") as target:
                    cls._copy_asset(source, target, archive.getinfo(member).file_size, reporter,
                                    f"Extracting {cls._asset_name(member)} (bytes)")
        reporter.update("Validating project databases")
        for member in cls.DATABASES:
            with closing(sqlite3.connect(directory / member)) as database:
                cls._check_database(database, member)
        return payload

    @classmethod
    def _check_database(cls, database, member):
        tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not cls.DATABASES[member] <= tables:
            raise ValueError(f"Project database has an invalid schema: {member}")
