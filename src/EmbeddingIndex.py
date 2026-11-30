"""Rebuildable SQLite catalogue of NPZ identities, never embedding vectors.

The filesystem remains authoritative. Directory fingerprints let us skip all
unchanged recording directories; changed directories are reconciled in one SQL
transaction, with archive metadata read only for new/changed files. No database
work is added to the per-chunk inference/write path. Connections are short lived
and never shared between threads. The default rollback journal avoids requiring
WAL shared memory on custom cache volumes.
"""
from contextlib import closing, contextmanager
import sqlite3


class IndexChanged(OSError):
    """A directory changed during reconciliation; retry or use the raw cache."""


class EmbeddingIndex:
    FILENAME = 'index.sqlite3'
    SCHEMA = (
        '''CREATE TABLE IF NOT EXISTS directories (
            pipeline_hash TEXT NOT NULL, embedding_name TEXT NOT NULL,
            directory TEXT NOT NULL, stamp TEXT NOT NULL,
            entry_count INTEGER NOT NULL,
            PRIMARY KEY (pipeline_hash, embedding_name, directory)
        ) WITHOUT ROWID''',
        '''CREATE TABLE IF NOT EXISTS refs (
            pipeline_hash TEXT NOT NULL, embedding_name TEXT NOT NULL,
            directory TEXT NOT NULL, filename TEXT NOT NULL,
            recording_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
            stamp TEXT NOT NULL,
            PRIMARY KEY (pipeline_hash, embedding_name, directory, filename)
        ) WITHOUT ROWID''',
    )

    def __init__(self, cache):
        self.cache = cache
        self.path = cache.root_directory / self.FILENAME

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return ':'.join(str(value) for value in (
            stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns,
            stat.st_size,
        ))

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=5.0)) as db:
            for statement in self.SCHEMA:
                db.execute(statement)
            yield db

    def _space_directory(self, space):
        pipeline_hash, embedding_name = space
        return (self.cache.root_directory
                / self.cache._cache_hash_directory_name(pipeline_hash)
                / self.cache._safe_filename(embedding_name))

    def _reconcile_directory(self, db, space, directory, stamp):
        key = (*space, directory.name)
        previous = dict(db.execute(
            'SELECT filename, stamp FROM refs WHERE pipeline_hash=? '
            'AND embedding_name=? AND directory=?', key))
        existing = set()
        pending = []
        for path in sorted(directory.glob('[!.]*.npz')):
            file_stamp = self._stamp(path)
            existing.add(path.name)
            if previous.get(path.name) == file_stamp:
                continue
            identity = self.cache._read_embedding_ref(path, *space)
            if self._stamp(path) != file_stamp:
                raise IndexChanged(f'Cache file changed during indexing: {path}')
            pending.append((*key, path.name, identity['recording_id'],
                            identity['chunk_index'], file_stamp))
            if len(pending) >= 1000:
                db.executemany('INSERT OR REPLACE INTO refs VALUES (?,?,?,?,?,?,?)', pending)
                pending.clear()
        db.executemany('INSERT OR REPLACE INTO refs VALUES (?,?,?,?,?,?,?)', pending)
        db.executemany('DELETE FROM refs WHERE pipeline_hash=? AND embedding_name=? '
                       'AND directory=? AND filename=?',
                       ((*key, name) for name in previous.keys() - existing))
        if self._stamp(directory) != stamp:
            raise IndexChanged(f'Cache directory changed during indexing: {directory}')
        db.execute('INSERT OR REPLACE INTO directories VALUES (?,?,?,?,?)',
                   (*key, stamp, len(existing)))

    def _sync(self, db, space):
        # The lock serialises catalogue writers, not NPZ writers. Directory and
        # file fingerprints detect interrupted/concurrent filesystem changes.
        with db:
            db.execute('BEGIN IMMEDIATE')
            known = dict(db.execute('SELECT directory, stamp FROM directories '
                                    'WHERE pipeline_hash=? AND embedding_name=?', space))
            base = self._space_directory(space)
            before = self._stamp(base) if base.is_dir() else None
            seen = set()
            if before is not None:
                for directory in sorted(base.iterdir()):
                    if not directory.is_dir():
                        continue
                    seen.add(directory.name)
                    stamp = self._stamp(directory)
                    if known.get(directory.name) != stamp:
                        self._reconcile_directory(db, space, directory, stamp)
            for name in known.keys() - seen:
                for table in ('refs', 'directories'):
                    db.execute(f'DELETE FROM {table} WHERE pipeline_hash=? '
                               'AND embedding_name=? AND directory=?', (*space, name))
            after = self._stamp(base) if base.is_dir() else None
            if before != after:
                raise IndexChanged(f'Cache space changed during indexing: {base}')

    def count(self, pipeline_hash, embedding_name):
        space = (str(pipeline_hash), str(embedding_name))
        with self._connect() as db:
            self._sync(db, space)
            return db.execute('SELECT COALESCE(SUM(entry_count), 0) FROM directories WHERE pipeline_hash=? '
                              'AND embedding_name=?', space).fetchone()[0]

    def iter_refs(self, pipeline_hash, embedding_name):
        space = (str(pipeline_hash), str(embedding_name))
        with self._connect() as db:
            self._sync(db, space)
            cursor = db.execute('SELECT recording_id, chunk_index FROM refs '
                                'WHERE pipeline_hash=? AND embedding_name=? '
                                'ORDER BY directory, filename', space)
            for recording_id, chunk_index in cursor:
                yield {'recording_id': recording_id, 'chunk_index': chunk_index}

    @contextmanager
    def coverage_reader(self):
        """Reuse one connection for preparation inventory; never migrate here.

        Unindexed or modified directories fall back to the old filename scan.
        That keeps the first preparation check cheap, without opening archives.
        """
        if not self.path.is_file():
            yield None
            return
        with self._connect() as db:
            def indices(recording_id, pipeline_hash, embedding_name):
                space = (str(pipeline_hash), str(embedding_name))
                directory = self.cache._get_path(recording_id, 0, *space).parent
                try:
                    stamp = self._stamp(directory)
                except FileNotFoundError:
                    return None
                key = (*space, directory.name)
                row = db.execute('SELECT stamp FROM directories WHERE pipeline_hash=? '
                                 'AND embedding_name=? AND directory=?', key).fetchone()
                if row is None or row[0] != stamp:
                    return None
                return {row[0] for row in db.execute(
                    'SELECT chunk_index FROM refs WHERE pipeline_hash=? AND embedding_name=? '
                    'AND directory=? AND recording_id=?', (*key, str(recording_id)))}
            yield indices
