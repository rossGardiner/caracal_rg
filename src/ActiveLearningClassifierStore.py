"""Project-owned working classifiers and fitted model revisions in SQLite.

A revision and its definition are committed together. Published inference
packages are separate files and are never modified by this store.
"""
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition


class ActiveLearningClassifierStore:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._generation = None
        self._definitions = ()
        self._revisions = {}
        self._history = {}
        with self._database() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS library_state (id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL);
                INSERT OR IGNORE INTO library_state VALUES (1, 0);
                CREATE TABLE IF NOT EXISTS classifiers (
                    id TEXT PRIMARY KEY, definition TEXT NOT NULL, revision TEXT);
                CREATE TABLE IF NOT EXISTS revisions (
                    id TEXT PRIMARY KEY, classifier_id TEXT NOT NULL REFERENCES classifiers(id) ON DELETE CASCADE,
                    weights BLOB NOT NULL, metadata TEXT NOT NULL);
            ''')

    @property
    def generation(self):
        """In-memory durable-change token for project dirty-state checks."""
        return self._generation

    @contextmanager
    def _database(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                yield db
        except sqlite3.Error as exc:
            raise OSError(f'Project classifier store: {exc}') from exc
        finally:
            db.close()

    @staticmethod
    def _version(db):
        return db.execute('SELECT generation FROM library_state WHERE id=1').fetchone()[0]

    def load(self):
        with self._database() as db:
            db.execute('BEGIN')
            generation = self._version(db)
            rows = tuple(db.execute('SELECT id, definition, revision FROM classifiers ORDER BY rowid'))
            definitions = tuple(ActiveLearningClassifierDefinition.from_dict(json.loads(row[1])) for row in rows)
            revisions = {row[0]: row[2] for row in rows}
            history = {}
            for cid, revision in db.execute('SELECT classifier_id, id FROM revisions ORDER BY rowid'):
                history.setdefault(cid, []).append(revision)
        self._history = {cid: tuple(ids) for cid, ids in history.items()}
        definitions = tuple(self._restore_run(item, revisions[item.classifier_id]) for item in definitions)
        self._validate_unique(definitions)
        self._generation = generation
        self._definitions = definitions
        self._revisions = revisions
        return definitions

    def assert_current(self):
        """Reject stale sessions instead of overwriting another instance's work."""
        with self._database() as db:
            if self._generation != self._version(db):
                raise OSError('The project classifier store changed in another session. Reopen this project to refresh it.')

    def save(self, definitions, *, clear_model_id=None):
        self._commit(definitions, clear_model_id=clear_model_id)

    def commit_model(self, definitions, classifier_id, state, *, revision=None):
        """Publish new weights and metadata in one transaction; preserve old revisions."""
        import torch
        from src.ModelLibrary import validate_state, MAX_WEIGHTS
        definitions = tuple(definitions)
        item = next((item for item in definitions if item.classifier_id == classifier_id), None)
        if item is None:
            raise ValueError('Unknown classifier for new model revision')
        # Validate shape and finiteness without stripping local training metrics.
        validate_state(state, item.classifier_parameters.hidden_dimension)
        data = BytesIO()
        torch.save(state, data)
        if data.tell() > MAX_WEIGHTS:
            raise ValueError('Classifier weights exceed the library size limit')
        from dataclasses import asdict
        metadata = json.dumps({'pipeline_signature': item.pipeline_signature,
                               'classifier_parameters': asdict(item.classifier_parameters),
                               'name': item.name}, allow_nan=False)
        self._commit(definitions, new_model=(classifier_id, revision or uuid4().hex, data.getvalue(), metadata))

    def training_runs(self, definition):
        """One revision per Train, optionally preceded by imported weights. Find saves none."""
        ids = self._history.get(definition.classifier_id, ())
        runs = [i for i, row in enumerate(definition.learning_history, 1) if row.epochs]
        if len(ids) == len(runs) + 1:
            runs.insert(0, 0)
        if len(ids) != len(runs):
            return ()  # Never guess when legacy history is incomplete.
        return tuple(zip(runs, ids))

    def run_revisions(self, definition):
        """Find reuses its parent's weights. A random start has no revision."""
        revisions = dict(self.training_runs(definition))
        for number, parent in enumerate(definition.run_parents, 1):
            if not definition.learning_history[number - 1].epochs and parent in revisions:
                revisions[number] = revisions[parent]
        return revisions

    def _restore_run(self, definition, revision):
        # Older projects only stored the selected weights. Respect an earlier
        # selection when the recorded Train rows map unambiguously to revisions.
        if revision is not None:
            runs = self.run_revisions(definition)
            if runs and runs.get(definition.current_run) != revision:
                number = next((n for n, rev in self.training_runs(definition) if rev == revision), None)
                if number is not None:
                    return replace(definition, active_run=number,
                                   learning_probes=replace(definition.learning_probes, predictions=()))
        return definition

    def select_revision(self, definition, revision, *, run_number=None):
        """Switch the active pointer without copying or deleting saved weights."""
        import torch
        from src.ModelLibrary import validate_state

        cid = definition.classifier_id
        if definition not in self._definitions or revision not in self._history.get(cid, ()):
            raise ValueError("Unknown training run for this classifier")
        if run_number is None:
            run_number = next((n for n, rev in self.training_runs(definition) if rev == revision), None)
        if self.run_revisions(definition).get(run_number) != revision:
            raise ValueError("Saved weights do not match this run")
        with self._database() as db:
            row = db.execute('SELECT weights, metadata FROM revisions WHERE classifier_id=? AND id=?',
                             (cid, revision)).fetchone()
        if row is None:
            raise ValueError("Saved weights are missing")
        metadata = json.loads(row[1])
        hidden = definition.classifier_parameters.hidden_dimension
        if (metadata['pipeline_signature'] != definition.pipeline_signature
                or metadata['classifier_parameters']['hidden_dimension'] != hidden):
            raise ValueError("This run used a different pipeline or network architecture")
        validate_state(torch.load(BytesIO(row[0]), map_location='cpu', weights_only=True), hidden)
        updated = replace(definition, weights_stale=False, active_run=run_number,
                          learning_probes=replace(definition.learning_probes, predictions=()))
        items = tuple(updated if item.classifier_id == cid else item for item in self._definitions)
        self._commit(items, activate=(cid, revision))
        return updated

    def _commit(self, definitions, *, new_model=None, clear_model_id=None, activate=None):
        definitions = tuple(definitions)
        self._validate_unique(definitions)
        # Encode before opening a write transaction.
        previous = {item.classifier_id: item for item in self._definitions}
        rows = [(item.classifier_id, json.dumps(item.to_dict(), allow_nan=False)) for item in definitions
                if previous.get(item.classifier_id) != item]
        ids = {item.classifier_id for item in definitions}
        with self._database() as db:
            db.execute('BEGIN IMMEDIATE')
            version = self._version(db)
            if self._generation != version and not (self._generation is None and version == 0):
                raise OSError('The project classifier store changed in another session. Reopen this project to refresh it.')
            for old_id in previous.keys() - ids:
                db.execute('DELETE FROM classifiers WHERE id=?', (old_id,))
            db.executemany('''INSERT INTO classifiers(id, definition) VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET definition=excluded.definition''', rows)
            if clear_model_id is not None:
                db.execute('UPDATE classifiers SET revision=NULL WHERE id=?', (clear_model_id,))
            if new_model is not None:
                classifier_id, revision, weights, metadata = new_model
                db.execute('INSERT INTO revisions VALUES (?, ?, ?, ?)', (revision, classifier_id, weights, metadata))
                activate = (classifier_id, revision)
            if activate is not None:
                db.execute('UPDATE classifiers SET revision=? WHERE id=?', (activate[1], activate[0]))
            db.execute('UPDATE library_state SET generation=generation+1 WHERE id=1')
        self._generation = version + 1
        self._definitions = definitions
        revisions = {cid: self._revisions.get(cid) for cid in ids}
        if clear_model_id is not None and clear_model_id in revisions:
            revisions[clear_model_id] = None
        if activate is not None:
            revisions[activate[0]] = activate[1]
        for cid in previous.keys() - ids:
            self._history.pop(cid, None)
        if new_model is not None:
            self._history[classifier_id] = self._history.get(classifier_id, ()) + (revision,)
        # Publish one immutable-by-convention mapping after a successful commit.
        self._revisions = revisions

    def cached_model_revision(self, classifier_id):
        """Last loaded/committed revision; no disk access. For rendering only."""
        return self._revisions.get(classifier_id)

    def model_state_signature(self, classifier_id):
        with self._database() as db:
            row = db.execute('SELECT revision FROM classifiers WHERE id=?', (classifier_id,)).fetchone()
        return row[0] if row else None

    def revision_ids(self, classifier_id):
        with self._database() as db:
            return tuple(row[0] for row in db.execute('SELECT id FROM revisions WHERE classifier_id=? ORDER BY rowid', (classifier_id,)))

    def has_model_state(self, classifier_id):
        return self.model_state_signature(classifier_id) is not None

    def load_model_state(self, classifier_id):
        import torch
        with self._database() as db:
            db.execute('BEGIN')
            if self._generation != self._version(db):
                raise OSError('The project classifier store changed. Reopen the project to refresh it.')
            row = db.execute('''SELECT weights FROM revisions JOIN classifiers
                ON revisions.id=classifiers.revision WHERE classifiers.id=?''', (classifier_id,)).fetchone()
        return torch.load(BytesIO(row[0]), map_location='cpu', weights_only=True) if row else None

    @staticmethod
    def _validate_unique(definitions):
        if not all(isinstance(item, ActiveLearningClassifierDefinition) for item in definitions):
            raise TypeError('Expected classifier definitions')
        if len({item.classifier_id for item in definitions}) != len(definitions):
            raise ValueError('Classifier IDs must be unique')
        if len({item.name for item in definitions}) != len(definitions):
            raise ValueError('Classifier names must be unique')
