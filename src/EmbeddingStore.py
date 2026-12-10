"""Portable transactional embedding store; no per-vector files or shadow index.

The public adapter accepts recording event references, but the database stores
content identities only. Bind the current project inventory before reading or
writing. A database can be copied as a consistent snapshot or merged locally.
"""
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from src.ProcessingIdentity import identity, canonical_json
from src.PreparationProgress import PreparationReporter


class EmbeddingStore:
    FILENAME = 'embeddings.sqlite3'
    APPLICATION_ID = 0x43415245  # CARE
    VERSION = 1
    PAGE = 128
    SCHEMA = (
        '''CREATE TABLE pipelines (pipeline_hash TEXT PRIMARY KEY, configuration TEXT NOT NULL) WITHOUT ROWID''',
        '''CREATE TABLE spaces (id INTEGER PRIMARY KEY, pipeline_hash TEXT NOT NULL REFERENCES pipelines,
             output_name TEXT NOT NULL, dimension INTEGER NOT NULL CHECK(dimension > 0 AND dimension <= 65536),
             dtype TEXT NOT NULL CHECK(dtype = '<f4'), UNIQUE(pipeline_hash, output_name))''',
        '''CREATE TABLE audio_contents (content_id TEXT PRIMARY KEY, manifest TEXT NOT NULL) WITHOUT ROWID''',
        '''CREATE TABLE embeddings (space_id INTEGER NOT NULL REFERENCES spaces,
             content_id TEXT NOT NULL REFERENCES audio_contents, chunk_index INTEGER NOT NULL CHECK(chunk_index >= 0),
             vector BLOB NOT NULL, checksum BLOB NOT NULL CHECK(length(checksum)=32),
             metadata TEXT NOT NULL)''',
        # Cover identity-only queries without reading large BLOB pages.
        '''CREATE UNIQUE INDEX embedding_refs ON embeddings(space_id, content_id, chunk_index)''',
    )

    def __init__(self, root_directory='cache/embeddings'):
        if str(root_directory) == 'cache/embeddings':
            # No Qt or storage access is needed to resolve the default.
            from src.RecordingInventoryCache import default_catalogue_path
            root_directory = default_catalogue_path().parent / 'embeddings'
        path = Path(root_directory).expanduser().resolve()
        self.path = path if path.suffix.lower() in {'.sqlite3', '.db', '.sqlite'} else path / self.FILENAME
        self.root_directory = self.path.parent
        self._recordings = {}
        self._manifests = {}
        self._pipelines = {}

    def bind_recordings(self, packets):
        self._recordings = {str(p.recording_id): p.audio_content_id for p in packets
                            if p.audio_content_id is not None}
        self._manifests = {p.audio_content_id: p.audio_manifest for p in packets
                           if p.audio_content_id is not None}

    def register_pipeline(self, configuration):
        key = identity(configuration)
        self._pipelines[key] = canonical_json(configuration)
        return key

    @classmethod
    def _validate_database(cls, db):
        if (db.execute('PRAGMA application_id').fetchone()[0] != cls.APPLICATION_ID
                or db.execute('PRAGMA user_version').fetchone()[0] != cls.VERSION):
            raise ValueError('Not a supported Caracal embedding database')

    @contextmanager
    def _connect(self, *, write=False):
        # Read-only use of a closed snapshot also works on a network share.
        # Create an empty store on first access only if the path is absent.
        if not self.path.exists():
            self.root_directory.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=30)) as init:
                init.execute('PRAGMA page_size=16384')
                with init:
                    init.execute('BEGIN IMMEDIATE')
                    app = init.execute('PRAGMA application_id').fetchone()[0]
                    version = init.execute('PRAGMA user_version').fetchone()[0]
                    if app == 0 and version == 0 and not init.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone():
                        for statement in self.SCHEMA:
                            init.execute(statement)
                        init.execute(f'PRAGMA application_id={self.APPLICATION_ID}')
                        init.execute(f'PRAGMA user_version={self.VERSION}')
                    self._validate_database(init)
        uri = self.path.as_uri() + ('?mode=rw' if write else '?mode=ro')
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
            self._validate_database(db)
            db.execute('PRAGMA foreign_keys=ON')
            if write:
                db.execute('PRAGMA synchronous=FULL')
            yield db

    def _space(self, db, pipeline_hash, embedding_name):
        return db.execute('SELECT id, dimension FROM spaces WHERE pipeline_hash=? AND output_name=?',
                          (pipeline_hash, embedding_name)).fetchone()

    def _content(self, recording_id):
        return self._recordings.get(str(recording_id))

    @staticmethod
    def _decode(blob, checksum, dimension):
        if len(blob) != dimension * 4 or hashlib.sha256(blob).digest() != checksum:
            raise ValueError('Corrupt embedding vector: length or checksum mismatch')
        values = np.frombuffer(blob, dtype='<f4')
        if not np.isfinite(values).all():
            raise ValueError('Non-finite stored embedding')
        return values

    @staticmethod
    def _encode(values):
        vector = np.asarray(values, dtype='<f4').reshape(-1)
        if not 0 < vector.size <= 65536 or not np.isfinite(vector).all():
            raise ValueError('Invalid embedding dimension or non-finite values')
        blob = vector.tobytes()
        return vector.size, blob, hashlib.sha256(blob).digest()

    @staticmethod
    def _insert_identity(db, table, key, description):
        column = 'pipeline_hash' if table == 'pipelines' else 'content_id'
        field = 'configuration' if table == 'pipelines' else 'manifest'
        if identity(json.loads(description)) != key or canonical_json(json.loads(description)) != description:
            raise ValueError('Invalid portable identity')
        db.execute(f'INSERT OR IGNORE INTO {table} VALUES (?,?)', (key, description))
        if db.execute(f'SELECT {field} FROM {table} WHERE {column}=?', (key,)).fetchone()[0] != description:
            raise ValueError('Conflicting portable identity')

    def _ensure_space(self, db, key, name, dimension):
        if not name or not 0 < dimension <= 65536:
            raise ValueError('Invalid embedding space')
        db.execute("INSERT OR IGNORE INTO spaces(pipeline_hash,output_name,dimension,dtype) VALUES (?,?,?,'<f4')",
                   (key, name, dimension))
        row = self._space(db, key, name)
        if row[1] != dimension:
            raise ValueError('Embedding dimension differs from registered space')
        return row[0]

    @staticmethod
    def _insert_vector(db, row):
        space_id, content, index, blob, checksum, metadata = row
        if type(index) is not int or index < 0:
            raise ValueError('Invalid chunk index')
        cursor = db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?,?,?,?,?)', row)
        if cursor.rowcount:
            return 1
        existing = db.execute('SELECT vector,checksum FROM embeddings WHERE space_id=? AND content_id=? AND chunk_index=?',
                              (space_id, content, index)).fetchone()
        if existing != (blob, checksum):
            raise ValueError('Conflicting vectors for the same embedding identity')
        return 0

    def save_batch(self, rows):
        """Atomic bounded batch; existing vectors are immutable."""
        with self._connect(write=True) as db, db:
            db.execute('BEGIN IMMEDIATE')
            count = 0
            spaces, contents = {}, set()
            for recording_id, index, key, name, values, metadata in rows:
                content = self._content(recording_id)
                if content is None or key not in self._pipelines:
                    raise ValueError('Register pipeline and bind identified audio before saving')
                dimension, blob, checksum = self._encode(values)
                space_key = (key, name, dimension)
                if space_key not in spaces:
                    self._insert_identity(db, 'pipelines', key, self._pipelines[key])
                    spaces[space_key] = self._ensure_space(db, key, name, dimension)
                if content not in contents:
                    self._insert_identity(db, 'audio_contents', content, canonical_json(self._manifests[content]))
                    contents.add(content)
                count += self._insert_vector(db, (spaces[space_key], content, index, blob, checksum,
                                                  canonical_json(metadata or {})))
            return count

    def save(self, recording_id, chunk_index, pipeline_hash, embedding_name, values, metadata=None):
        return self.save_batch([(recording_id, chunk_index, pipeline_hash, embedding_name, values, metadata)])

    def _result(self, recording_id, index, key, name, row, dimension):
        blob, checksum, metadata = row
        return {'recording_id': recording_id, 'chunk_index': index, 'pipeline_hash': key,
                'embedding_name': name, 'values': self._decode(blob, checksum, dimension),
                'metadata': json.loads(metadata), 'loaded_from_cache': True}

    def load(self, recording_id, chunk_index, pipeline_hash, embedding_name):
        return self.load_many(pipeline_hash, embedding_name, [(recording_id, chunk_index)])[0]

    def load_many(self, key, name, refs):
        """One connection for a bounded group of requested references."""
        with self._connect() as db:
            space = self._space(db, key, name)
            result = []
            for recording_id, index in refs:
                content = self._content(recording_id)
                row = None if space is None or content is None else db.execute(
                    'SELECT vector,checksum,metadata FROM embeddings WHERE space_id=? AND content_id=? AND chunk_index=?',
                    (space[0], content, index)).fetchone()
                result.append(None if row is None else self._result(recording_id, index, key, name, row, space[1]))
            return result

    @contextmanager
    def coverage_index(self):
        with self._connect() as db:
            def indices(recording_id, key, name):
                space = self._space(db, key, name)
                content = self._content(recording_id)
                if space is None or content is None:
                    return set()
                return {row[0] for row in db.execute('SELECT chunk_index FROM embeddings INDEXED BY embedding_refs '
                            'WHERE space_id=? AND content_id=?', (space[0], content))}
            yield indices

    @contextmanager
    def coverage_counts(self):
        """Return (valid chunk count, final chunk present), using only the index."""
        with self._connect() as db:
            def counts(recording_id, key, name, expected):
                space = self._space(db, key, name)
                content = self._content(recording_id)
                if space is None or content is None or expected <= 0:
                    return 0, False
                count, last = db.execute(
                    'SELECT count(*), max(chunk_index) FROM embeddings INDEXED BY embedding_refs '
                    'WHERE space_id=? AND content_id=? AND chunk_index>=0 AND chunk_index<?',
                    (space[0], content, expected)).fetchone()
                return count, last == expected - 1
            yield counts

    def has_embedding(self, recording_id, chunk_index, pipeline_hash, embedding_name):
        with self._connect() as db:
            space = self._space(db, pipeline_hash, embedding_name)
            return bool(space and db.execute('SELECT 1 FROM embeddings INDEXED BY embedding_refs '
                        'WHERE space_id=? AND content_id=? AND chunk_index=?',
                        (space[0], self._content(recording_id), chunk_index)).fetchone())

    def _events(self, recording_ids):
        return sorted(self._recordings if recording_ids is None else set(recording_ids) & self._recordings.keys())

    def count_embeddings(self, pipeline_hash, embedding_name, recording_ids=None):
        with self._connect() as db:
            space = self._space(db, pipeline_hash, embedding_name)
            if space is None:
                return 0
            return sum(db.execute('SELECT count(*) FROM embeddings INDEXED BY embedding_refs '
                       'WHERE space_id=? AND content_id=?', (space[0], self._content(event))).fetchone()[0]
                       for event in self._events(recording_ids))

    estimate_embedding_count = count_embeddings

    def _iterate(self, key, name, recording_ids, vectors):
        # Keyset paging, no OFFSET and no long-running read transaction while
        # the caller trains/scores. Each page has a bounded number of vectors.
        with self._connect() as db:
            space = self._space(db, key, name)
            if space is None:
                return
            for event in self._events(recording_ids):
                last = -1
                while True:
                    columns = 'chunk_index,vector,checksum,metadata' if vectors else 'chunk_index'
                    index = '' if vectors else ' INDEXED BY embedding_refs'
                    rows = db.execute(f'SELECT {columns} FROM embeddings{index} WHERE space_id=? '
                                      'AND content_id=? AND chunk_index>? ORDER BY chunk_index LIMIT ?',
                                      (space[0], self._content(event), last,
                                       min(self.PAGE, max(1, 8 * 1024 * 1024 // (space[1] * 4))) if vectors else self.PAGE)).fetchall()
                    if not rows:
                        break
                    for row in rows:
                        last = row[0]
                        yield self._result(event, last, key, name, row[1:], space[1]) if vectors else {
                            'recording_id': event, 'chunk_index': last}

    def indexed_embedding_refs(self, pipeline_hash, embedding_name, recording_ids=None):
        yield from self._iterate(pipeline_hash, embedding_name, recording_ids, False)

    iter_embedding_refs = indexed_embedding_refs

    def iter_embeddings(self, pipeline_hash, embedding_name, recording_ids=None):
        yield from self._iterate(pipeline_hash, embedding_name, recording_ids, True)

    def list_embeddings(self, recording_id, pipeline_hash, embedding_name):
        return list(self.iter_embeddings(pipeline_hash, embedding_name, [recording_id]))

    def export_snapshot(self, destination, *, check=lambda: None, progress=None):
        """Publish a consistent standalone database; never overwrite a file."""
        reporter = PreparationReporter(progress)
        reporter.update("Opening database for export")
        check()
        destination = Path(destination).expanduser().resolve()
        if destination == self.path or destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=destination.parent, suffix='.sqlite3')
        os.close(fd)
        try:
            with self._connect() as source, closing(sqlite3.connect(temporary)) as target:
                def copied(status, remaining, total):
                    check()
                    if total > 0:
                        reporter.update('Copying database pages', total - remaining, total)
                source.backup(target, pages=128, progress=copied)
                check()
                reporter.update('Finalising database export')
                target.execute('PRAGMA journal_mode=DELETE')
                self._validate_database(target)
                target.commit()
            # Exclusive reservation also works on external filesystems that
            # do not support hard links. Publish only the completed backup.
            check()
            reservation = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(reservation)
            try:
                os.replace(temporary, destination)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination

    def merge(self, source_path, *, check=lambda: None, progress=None):
        """Merge a closed/read-only snapshot in a single transaction.

        Identical duplicates are skipped. Conflicting bytes fail the entire
        import; neither the existing store nor the input is modified on error.
        """
        reporter = PreparationReporter(progress)
        reporter.update('Opening database for import')
        check()
        path = Path(source_path).expanduser().resolve(strict=True)
        if path == self.path:
            raise ValueError('Cannot merge a database into itself')
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)) as source:
            self._validate_database(source)
            source.execute('BEGIN')
            total = source.execute('SELECT count(*) FROM embeddings INDEXED BY embedding_refs').fetchone()[0]
            check()
            reporter.update('Importing database identities')
            with self._connect(write=True) as db, db:
                db.execute('BEGIN IMMEDIATE')
                for table in ('pipelines', 'audio_contents'):
                    for key, description in source.execute(f'SELECT * FROM {table}'):
                        check()
                        self._insert_identity(db, table, key, description)
                spaces = {}
                for sid, key, name, dimension, dtype in source.execute('SELECT * FROM spaces'):
                    check()
                    if dtype != '<f4':
                        raise ValueError('Unsupported vector type')
                    spaces[sid] = (self._ensure_space(db, key, name, dimension), dimension)
                inserted = duplicates = 0
                reporter.update('Importing embeddings', 0, total)
                for sid, content, index, blob, checksum, metadata in source.execute('SELECT * FROM embeddings'):
                    check()
                    target, dimension = spaces[sid]
                    self._decode(blob, checksum, dimension)
                    json.loads(metadata)
                    added = self._insert_vector(db, (target, content, index, blob, checksum, metadata))
                    inserted += added
                    duplicates += 1 - added
                    reporter.update('Importing embeddings', inserted + duplicates, total)
                check()
                reporter.update('Committing embedding import')
                check()
                return inserted, duplicates
