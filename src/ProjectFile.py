"""Versioned, portable application project archives.

A .audioproj file is a ZIP containing a readable project.json, a consistent
SQLite snapshot. The global classifier library, recordings and embeddings
are referenced, not duplicated.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, BadZipFile

from src.PipelineDefinition import PipelineDefinition
from src.ReviewSession import decode_review_sessions
from src.ApplicationIdentity import (
    PROJECT_EXTENSION, PROJECT_FORMAT,
)


class ProjectFile:
    VERSION = 2
    EXTENSION = PROJECT_EXTENSION
    FORMAT = PROJECT_FORMAT
    OPEN_FILTER = f"Project files (*{EXTENSION});;All files (*)"
    SAVE_FILTER = f"Project files (*{EXTENSION})"
    MANIFEST = "project.json"
    DETECTIONS = "detections.sqlite3"
    # Avoid extracting unexpected paths, and reject huge decompression bombs.
    MAX_MANIFEST_BYTES = 64 * 1024 * 1024
    MAX_ASSET_BYTES = 64 * 1024 * 1024 * 1024
    @classmethod
    def _validate_manifest(cls, payload):
        if not isinstance(payload, dict) or payload.get("format") != cls.FORMAT:
            raise ValueError("Not a supported project file")
        if payload.get("version") != cls.VERSION:
            raise ValueError(f"Unsupported project version: {payload.get('version')!r}")
        if "classifiers" in payload:
            raise ValueError("Project cannot contain embedded classifier definitions")
        if not isinstance(payload.get("pipelines"), list):
            raise ValueError("Project pipelines must be a list")
        if not isinstance(payload.get("session"), dict):
            raise ValueError("Project session must be an object")
        pipelines = tuple(PipelineDefinition.from_dict(item) for item in payload["pipelines"])
        if len({item.name for item in pipelines}) != len(pipelines):
            raise ValueError("Project pipeline names must be unique")
        # A project is valid even if a classifier was deleted from the global library.
        decode_review_sessions(payload["session"].get("review_sessions", ()))
        return pipelines

    @classmethod
    def save(cls, path, *, pipelines, detection_store, session):
        """Write a complete, atomic project snapshot without modifying stores."""
        path = Path(path).expanduser().resolve()
        pipelines = tuple(pipelines)
        payload = {
            "format": cls.FORMAT,
            "version": cls.VERSION,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "external_files": (
                "Audio recordings, classifiers, pipeline model files and embedding caches "
                "are referenced by IDs or paths and are NOT bundled."
            ),
            "pipelines": [item.to_dict() for item in pipelines],
            "session": session,
        }
        cls._validate_manifest(payload)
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
                db_path = Path(temporary) / cls.DETECTIONS
                # SQLite backup is a transactionally consistent snapshot even
                # when its source uses WAL (a plain copy would miss WAL rows).
                source_path = Path(detection_store.path)
                if not source_path.is_file():
                    raise FileNotFoundError(f"Detection database is missing: {source_path}")
                with closing(sqlite3.connect(source_path, timeout=30)) as source:
                    tables = {row[0] for row in source.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )}
                    if not {"detections", "detection_runs"} <= tables:
                        raise ValueError("Source detection database has an invalid schema")
                    with closing(sqlite3.connect(db_path)) as target:
                        source.backup(target)
                with ZipFile(temp_path, "w", compression=ZIP_DEFLATED,
                             allowZip64=True) as archive:
                    archive.writestr(cls.MANIFEST, manifest)
                    archive.write(db_path, cls.DETECTIONS)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return path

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
        if cls.MANIFEST not in names or cls.DETECTIONS not in names:
            raise ValueError("Project is missing its manifest or detection database")
        if archive.getinfo(cls.MANIFEST).file_size > cls.MAX_MANIFEST_BYTES:
            raise ValueError("Project manifest is too large")
        payload = json.loads(archive.read(cls.MANIFEST))
        cls._validate_manifest(payload)
        if set(names) != {cls.MANIFEST, cls.DETECTIONS}:
            raise ValueError("Project contains an unexpected file")
        if archive.getinfo(cls.DETECTIONS).file_size > cls.MAX_ASSET_BYTES:
            raise ValueError("Project detection database is too large")
        return payload

    @classmethod
    def open_into(cls, path, directory):
        """Load a project into isolated per-session stores, never global config.

        Only allowlisted paths are written; ZipFile.extractall is deliberately
        avoided to exclude directory traversal via a malicious archive.
        """
        path = Path(path).expanduser().resolve()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        pipeline_path = directory / "pipelines.json"
        # Validate and extract the same open archive, not a second file that
        # could have been replaced between inspection and extraction.
        with ZipFile(path, "r") as archive:
            payload = cls._inspect_archive(archive)
            pipeline_path.write_text(json.dumps({"version": 1, "pipelines": payload["pipelines"]}, indent=2) + "\n", encoding="utf-8")
            with archive.open(cls.DETECTIONS, "r") as source, (directory / cls.DETECTIONS).open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        db_path = directory / cls.DETECTIONS
        with closing(sqlite3.connect(db_path)) as database:
            tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"detections", "detection_runs"} <= tables:
                raise ValueError("Project detection database has an invalid schema")
        return payload
