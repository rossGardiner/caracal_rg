"""Small project partition manager; playback uses the existing shared viewer."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QSizePolicy, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QInputDialog, QMenu, QMessageBox, QPushButton, QSpinBox, QStackedWidget, QTableWidget, QToolButton,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.ApplicationIcons import icon
from src.Partitions import MainChunkIndex, partition_folders
from src.DetectionMetadata import DetectionMetadata
from src.DetectionsView import DetectionTableModel, DetectionTableView
from src.RecordingInspection import duration_text


def _button(text, action, layout, icon_name):
    button = QPushButton(text)
    button.setIcon(icon(icon_name))
    button.clicked.connect(action)
    layout.addWidget(button)
    return button


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    return table


def _fill(table, rows):
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            table.setItem(i, j, QTableWidgetItem(str(value)))


class CreatePartitionDialog(QDialog):
    def __init__(self, catalog, context, selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Create partition')
        self.resize(550, 530)
        self.catalog, self.context, self.selected = catalog, context, selected
        self.result_catalog = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        self.name = QLineEdit()
        form.addRow('Name', self.name)
        self.usage = QComboBox()
        self.usage.addItems(['Test', 'Train'])
        form.addRow('Usage', self.usage)
        self.scope = QComboBox()
        self.scope.addItem('Entire dataset', 'all')
        if selected:
            self.scope.addItem(f'Selected recordings ({len(selected)})', 'selected')
            self.scope.setCurrentIndex(1)
        folders = partition_folders(context)
        if folders:
            self.scope.addItem('Folder within dataset', 'folder')
        form.addRow('Sampling area', self.scope)
        self.folder = QComboBox()
        self.folder.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.folder.setMinimumContentsLength(14)
        for folder, count in folders:
            self.folder.addItem(f'{folder} ({count} recordings)', folder)
        self.folder.setToolTip('Choose a folder containing discovered recordings, including subfolders.')
        form.addRow('Folder', self.folder)
        self.scope.currentIndexChanged.connect(self._update_scope_controls)
        self._update_scope_controls()
        self.restrict = QCheckBox('Restrict recording-relative time')
        form.addRow(self.restrict)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self.start, self.end):
            box.setRange(0, 1e9)
            box.setDecimals(3)
            box.setSuffix(' s')
            box.setEnabled(False)
            self.restrict.toggled.connect(box.setEnabled)
        self.end.setValue(60)
        form.addRow('Start offset', self.start)
        form.addRow('End offset', self.end)
        self.method = QComboBox()
        self.method.addItem('Random chunks', 'random')
        self.method.addItem('All chunks in selection', 'all')
        form.addRow('Selection method', self.method)
        self.sample_unit = QComboBox()
        self.sample_unit.addItem('Percentage', 'percentage')
        self.sample_unit.addItem('Chunk count', 'count')
        self.percentage = QDoubleSpinBox()
        self.percentage.setDecimals(2)
        self.percentage.setRange(0.01, 100)
        self.percentage.setSuffix(' %')
        self.percentage.setValue(5)
        self.count = QSpinBox()
        self.count.setRange(1, min(2**31 - 1, max(1, MainChunkIndex(context).count)))
        self.count.setValue(100)
        self.sample_size = QStackedWidget()
        self.sample_size.addWidget(self.percentage)
        self.sample_size.addWidget(self.count)
        self.sample_unit.currentIndexChanged.connect(self.sample_size.setCurrentIndex)
        sample_row = QHBoxLayout()
        sample_row.setSpacing(8)
        sample_row.addWidget(self.sample_unit)
        sample_row.addWidget(self.sample_size, 1)
        form.addRow('Random sample size', sample_row)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        form.addRow('Random seed', self.seed)
        self.method.currentIndexChanged.connect(self._update_sampling_controls)
        self._update_sampling_controls()
        note = QLabel('Only complete canonical chunks within the time window are selected. '
                      'Folder sampling includes recordings wholly contained in the chosen folder and its subfolders. '
                      'Existing partition audio is excluded. '
                      'Percentages use the remaining eligible chunks and round up to a whole chunk.')
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        create = buttons.button(QDialogButtonBox.StandardButton.Ok)
        create.setText('Create')
        create.setIcon(icon('plus', light=True))
        create.setProperty('primary', True)
        buttons.accepted.connect(self._create)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_sampling_controls(self, *_):
        random = self.method.currentData() == 'random'
        for widget in (self.sample_unit, self.sample_size, self.seed):
            widget.setEnabled(random)

    def _update_scope_controls(self, *_):
        self.folder.setEnabled(self.scope.currentData() == 'folder')

    def _create(self):
        random = self.method.currentData() == 'random'
        unit = self.sample_unit.currentData()
        try:
            self.result_catalog = self.catalog.create(
                self.context, self.name.text(),
                recording_ids=self.selected if self.scope.currentData() == 'selected' else None,
                folder=self.folder.currentData() if self.scope.currentData() == 'folder' else None,
                start=self.start.value() if self.restrict.isChecked() else None,
                end=self.end.value() if self.restrict.isChecked() else None,
                random_count=self.count.value() if random and unit == 'count' else None,
                random_percentage=self.percentage.value() if random and unit == 'percentage' else None,
                seed=self.seed.value(), usage=self.usage.currentText())
        except ValueError as exc:
            QMessageBox.warning(self, 'Could not create partition', str(exc))
            return
        self.accept()


class PartitionChunkModel(DetectionTableModel):
    """Reuse the detection browser's column names and formatting, without scores."""
    FIELDS = tuple(field for field in DetectionTableModel.FIELDS
                   if field not in ('score', 'group', 'verification')) + ('ground_truth',)
    HEADERS = tuple(DetectionTableModel.HEADERS[DetectionTableModel.FIELDS.index(field)]
                    for field in FIELDS[:-1]) + ('Ground truth',)


class PartitionPanel(QWidget):
    PAGE_SIZE = 500

    def __init__(self, *, catalog, context, selected, classifiers, update, preview, can_edit, player=None, parent=None):
        super().__init__(parent)
        self.catalog, self.context, self.selected = catalog, context, selected
        self.classifiers, self.update_catalog, self.preview = tuple(classifiers), update, preview
        self.can_edit = can_edit
        self.player = player
        self._review_row = None
        if player is not None:
            player.partition_action.connect(self._review_action)
        self._parts = ()
        self._page = 0
        self._main = MainChunkIndex(context, catalog.partitions)
        self._metadata = DetectionMetadata()
        self._metadata.set_context(context)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        note = QLabel('Main and other Train partitions are available for learning. '
                      'Test partitions are excluded from learning and may share chunks across species.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.parts = _table(('ID', 'Name', 'Chunks', 'Duration', 'Usage', 'Annotations for target'))
        self.parts.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.parts.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.parts.setMinimumHeight(94)
        layout.addWidget(self.parts, 2)
        row = QHBoxLayout()
        self.create = _button('Create partition…', self._create, row, 'plus')
        self.import_labels = _button('Import ground truth…', self._import_labels, row, 'import')
        self.merge = _button('Merge partition…', self._merge, row, 'merge')
        self.delete = _button('Delete partition', self._delete, row, 'trash')
        row.addStretch()
        layout.addLayout(row)
        self.target = QComboBox()
        self.target.setEditable(True)
        self._sync_targets()
        self.target.setPlaceholderText('Enter target class')
        self.target.lineEdit().setPlaceholderText('Enter target class')
        form = QFormLayout()
        form.addRow('Ground-truth target', self.target)
        layout.addLayout(form)
        self.chunks = DetectionTableView(self)
        self.chunk_model = PartitionChunkModel(self.chunks)
        self.chunks.setModel(self.chunk_model)
        self.chunks.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.chunks.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.chunks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.chunks.setAlternatingRowColors(True)
        self.chunks.setShowGrid(False)
        self.chunks.setWordWrap(False)
        header = self.chunks.horizontalHeader()
        header.setMinimumSectionSize(80)
        header.setSectionResizeMode(self.chunk_model.FIELDS.index('recording'), QHeaderView.ResizeMode.Stretch)
        self.chunks.setToolTip('Double-click or press Enter to listen. Ctrl/Shift-click to select multiple chunks.')
        self.chunks.doubleClicked.connect(lambda index: self._listen_row(index.row()))
        self.chunks.open_at_selection.connect(self._listen)
        self.chunks.previous_at_boundary.connect(lambda: self._change_page(-1, keyboard=True))
        self.chunks.next_at_boundary.connect(lambda: self._change_page(1, keyboard=True))
        self.chunks.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.chunks.setMinimumHeight(100)
        layout.addWidget(self.chunks, 3)
        row = QHBoxLayout()
        self.listen = _button('Listen', self._listen, row, 'listen')
        self.all_chunks = _button('Select page', self.chunks.selectAll, row, 'select')
        row.addStretch()
        self.label_buttons = []
        for value, label, symbol in (('present', 'Present', 'check'), ('absent', 'Absent', 'close'),
                                     ('uncertain', 'Uncertain', 'uncertain'), (None, 'Clear label', 'minus')):
            self.label_buttons.append(_button(label, lambda checked=False, v=value: self._annotate(v), row, symbol))
        layout.addLayout(row)
        row = QHBoxLayout()
        self.prev = _button('Previous page', lambda: self._change_page(-1), row, 'back')
        self.page_status = QLabel()
        row.addWidget(self.page_status)
        self.next = _button('Next page', lambda: self._change_page(1), row, 'next')
        row.addStretch()
        columns = QToolButton()
        columns.setText('Columns…')
        columns.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        columns.setIcon(icon('settings'))
        columns.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(columns)
        columns.setMenu(menu)
        widths = {'start_s': 80, 'capture_start': 194, 'partition_id': 80, 'partition_name': 124,
                  'ground_truth': 110}
        for col, (field, label) in enumerate(zip(self.chunk_model.FIELDS, self.chunk_model.HEADERS)):
            if field in widths:
                self.chunks.setColumnWidth(col, widths[field])
            visible = field not in ('recording_id', 'chunk', 'end_s', 'duration_s', 'latitude', 'longitude')
            self.chunks.setColumnHidden(col, not visible)
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(visible)
            action.toggled.connect(lambda checked, c=col: self.chunks.setColumnHidden(c, not checked))
        row.addWidget(columns)
        layout.addLayout(row)
        self.parts.currentCellChanged.connect(self._partition_changed)
        self.target.currentTextChanged.connect(self._refresh)
        self.chunks.selectionModel().selectionChanged.connect(self._update_actions)
        self._refresh()

    def _sync_targets(self):
        current = self.target.currentText()
        names = [item.name for item in self.classifiers]
        names.extend(part.species for part in self.catalog.partitions if part.species)
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItems(list(dict.fromkeys(names)))
        if current and (current in names or not any(p.species == current for p in self._parts)):
            self.target.setEditText(current)
        self.target.blockSignals(False)

    def _current(self):
        row = self.parts.currentRow()
        return self._parts[row - 1] if 0 < row <= len(self._parts) else None

    def _refresh(self, *_):
        previous = self._current()
        self._parts = self.catalog.partitions
        self._metadata.set_partitions(self.catalog)
        self.parts.blockSignals(True)
        rows = [(0, 'Main', self._main.count, duration_text(self._main.duration), 'Train', '—')]
        for p in self._parts:
            duration = p.members.duration(self.context)
            rows.append((p.number, p.name, len(p.members), duration_text(duration), p.usage,
                         f'{len(p.labels_for(p.species or self.target.currentText()))}/{len(p.members)}'))
        _fill(self.parts, rows)
        row = next((i+1 for i,p in enumerate(self._parts) if previous and p.number == previous.number), 0)
        self.parts.setCurrentCell(row, 0)
        self.parts.selectRow(row)
        self.parts.blockSignals(False)
        self._show_chunks()

    def _partition_changed(self, *_):
        self._page = 0
        self._show_chunks()

    def _show_chunks(self):
        self.end_review()
        p = self._current()
        self.target.setEnabled(not (p and p.species))
        if p and p.species and self.target.currentText() != p.species:
            self.target.blockSignals(True)
            self.target.setEditText(p.species)
            self.target.blockSignals(False)
        count = self._main.count if p is None else len(p.members)
        self._page = min(self._page, max(0, (count - 1) // self.PAGE_SIZE))
        offset = self._page * self.PAGE_SIZE
        if p is None:
            refs = self._main.page(offset, self.PAGE_SIZE)
            labels = self.catalog.main_labels(self.context, self.target.currentText())
            def label(ref):
                return labels.get((self.context.packets[ref.recording_id].audio_content_id, ref.chunk_index))
        else:
            refs = tuple(m.ref for m in p.members[offset:offset + self.PAGE_SIZE])
            labels = p.labels_for(self.target.currentText())
            label = labels.get
        self.page_status.setText(f'{offset+1 if refs else 0:,}–{offset+len(refs):,} of {count:,} chunks')
        self.prev.setEnabled(offset > 0)
        self.next.setEnabled(offset + len(refs) < count)
        self.chunk_model.set_page(refs, [dict(self._metadata.resolve_ref(self.context.space, ref),
                                ground_truth=(label(ref) or 'Unlabelled').capitalize()) for ref in refs])
        self._update_actions()

    def _change_page(self, delta, *, keyboard=False):
        if not (self.prev.isEnabled() if delta < 0 else self.next.isEnabled()):
            return
        self._page += delta
        self._show_chunks()
        if keyboard and self.chunk_model.rows:
            row = len(self.chunk_model.rows) - 1 if delta < 0 else 0
            self.chunks.selectRow(row)
            self.chunks.setCurrentIndex(self.chunk_model.index(row, 0))

    def _update_actions(self, *_):
        p = self._current()
        chosen = bool(self._selected_refs())
        self.create.setEnabled(not self.classifiers)
        self.import_labels.setEnabled(not self.classifiers)
        self.import_labels.setToolTip('Import before creating classifiers to keep Test data independent.')
        self.delete.setEnabled(not self.classifiers and p is not None)
        fixed = p is not None and p.number in dict(self.catalog.stability).values()
        self.merge.setEnabled(p is not None and not fixed)
        self.merge.setToolTip('A fixed stability reference must remain held out.' if fixed else
                              'Combine partitions, or return audio to Main while retaining ground truth.')
        self.create.setToolTip('Create partitions before creating classifiers.' if self.classifiers else
                               'Assign unpartitioned chunks to Train or Test.')
        self.delete.setToolTip('Delete the partition and its ground truth, not the audio or embeddings.')
        self.listen.setEnabled(chosen and self.preview is not None)
        self.all_chunks.setEnabled(p is not None)
        for button in self.label_buttons:
            button.setEnabled(p is not None and chosen)

    def _apply(self, updated, *, select=None, reviewing=False):
        try:
            self.update_catalog(self.catalog, updated)
        except ValueError as exc:
            QMessageBox.warning(self, 'Partitions', str(exc))
            return False
        if reviewing:
            self._review_row = None
        self.catalog = updated
        self._sync_targets()
        self._main = MainChunkIndex(self.context, updated.partitions)
        self._refresh()
        if select is not None:
            row = next((i+1 for i,p in enumerate(self._parts) if p.number == select), 0)
            self.parts.setCurrentCell(row, 0)
        return True

    def _import_labels(self):
        if self.classifiers or not self.can_edit():
            return
        from src.GroundTruthDialog import GroundTruthDialog
        dialog = GroundTruthDialog(self.catalog, self.context, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_catalog is not None:
            self._apply(dialog.result_catalog, select=self.catalog.next_number)

    def _create(self):
        if not self.can_edit():
            return
        dialog = CreatePartitionDialog(self.catalog, self.context, self.selected, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._apply(dialog.result_catalog, select=dialog.result_catalog.next_number - 1)

    def _merge(self):
        p = self._current()
        if p is None or not self.can_edit():
            return
        fixed = set(dict(self.catalog.stability).values())
        targets = [(0, '0 — Main (Train)')]
        if p.number not in fixed:
            targets.extend((other.number, f'{other.number} — {other.name}') for other in self._parts
                           if other.usage == p.usage and bool(other.species) == bool(p.species)
                           and other.number != p.number and other.number not in fixed)
        names = [name for _, name in targets]
        choice, ok = QInputDialog.getItem(self, 'Merge partition', f'Merge {p.name} into:', names, 0, False)
        if not ok:
            return
        destination = targets[names.index(choice)][0]
        message = ('Release this partition and end future testing? Shared chunks stay held out. '
                   'Ground truth and historical results are retained. Released audio is no longer independent test data.'
                   if destination == 0 else 'Combine the selected partitions and retain their ground truth?')
        if destination and p.species:
            target = self.catalog.get(destination)
            message = (f'Merge “{p.species}” into “{target.species}”? The combined Test partition will use '
                       f'“{target.species}” for scoring. Shared chunks count once. Original event labels are kept.')
        if destination == 0 and p.usage == 'Train':
            message = 'Move these chunks back to Main and retain their annotations?'
        if QMessageBox.question(self, 'Merge partition', message) != QMessageBox.StandardButton.Yes:
            return
        try:
            updated = self.catalog.merge(p.number, destination)
        except ValueError as exc:
            QMessageBox.warning(self, 'Partitions', str(exc))
            return
        self._apply(updated, select=destination)

    def _delete(self):
        p = self._current()
        if p is None or not self.can_edit():
            return
        if QMessageBox.question(self, 'Delete partition', f'Delete partition {p.number} and its annotations? Audio and embeddings will not be deleted.') == QMessageBox.StandardButton.Yes:
            self._apply(self.catalog.remove(p.number), select=0)

    def _selected_refs(self):
        return tuple(self.chunk_model.rows[i.row()] for i in self.chunks.selectionModel().selectedRows()
                     if 0 <= i.row() < len(self.chunk_model.rows))

    def _listen_row(self, row):
        if self.preview is not None and self.can_edit() and 0 <= row < len(self.chunk_model.rows):
            ref = self.chunk_model.rows[row]
            self.preview(self.context.space, ref)
            part = self._current()
            if part is None or self.player is None:
                return
            self._review_row = row
            position = self._page * self.PAGE_SIZE + row
            target = part.species or self.target.currentText().strip()
            label = self.chunk_model.metadata[row]['ground_truth']
            description = (f"{part.name} · {target or 'Choose target when labelling'} · "
                           f"{position + 1:,} of {len(part.members):,} · {label}")
            self.player.show_partition_actions(ref, description, can_back=position > 0)

    def end_review(self):
        if self._review_row is not None and self.player.partition_ref is not None:
            self.player.close()
        self._review_row = None

    def _review_action(self, action):
        """Edit only the playing row, even when multiple table rows are selected."""
        part = self._current()
        row = self._review_row
        if (row is None or part is None or not self.can_edit() or not self.isEnabled()
                or not self.player.isVisible() or self.player.partition_ref is None):
            return
        ref = self.chunk_model.rows[row]
        if ref != self.player.loaded_ref or ref != self.player.partition_ref:
            return
        position = self._page * self.PAGE_SIZE + row
        if action not in ("skip", "back"):
            target = part.species or self.target.currentText().strip()
            if not target:
                target, ok = QInputDialog.getText(self.player, "Ground truth", "Target class")
                target = target.strip()
                if not ok or not target or not self.can_edit() or self._review_row != row:
                    return
                self.target.blockSignals(True)
                self.target.setEditText(target)
                self.target.blockSignals(False)
            value = None if action == "clear" else action
            updated = self.catalog.replace_partition(part.label((ref,), target, value))
            if not self._apply(updated, reviewing=True):
                return
        self._review_row = None
        position += -1 if action == "back" else 1
        if position >= len(part.members):
            self.player.close()
            return
        page, row = divmod(max(0, position), self.PAGE_SIZE)
        if page != self._page:
            self._page = page
            self._show_chunks()
        self.chunks.setCurrentIndex(self.chunk_model.index(row, 0))
        self.chunks.selectRow(row)
        self._listen_row(row)

    def _listen(self):
        index = self.chunks.currentIndex()
        if index.isValid():
            self._listen_row(index.row())

    def _annotate(self, value):
        p = self._current()
        refs = self._selected_refs()
        if p is None or not refs or not self.can_edit():
            return
        target = p.species or self.target.currentText().strip()
        if not target:
            QMessageBox.warning(self, 'Ground truth', 'Enter a target class first.')
            return
        if len(refs) > 1 and QMessageBox.question(self, 'Bulk ground truth',
                f'Apply {value or "clear"} to {len(refs):,} chunks for {target}?') != QMessageBox.StandardButton.Yes:
            return
        self._apply(self.catalog.replace_partition(p.label(refs, target, value)))


class ClassifierDataDialog(QDialog):
    """Choose training sources independently of the progress display."""

    def __init__(self, catalog, classifier, context, parent=None):
        super().__init__(parent)
        self.catalog, self.classifier, self.context = catalog, classifier, context
        self.result_catalog = None
        self.setWindowTitle(f'Training data — {classifier.name}')
        self.setMinimumWidth(410)
        self.resize(460, 300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(QLabel('Training data'))
        self.training = QListWidget()
        selected = catalog.training_for(classifier.classifier_id)
        choices = [(0, 'Main')] + [(p.number, f'{p.number} — {p.name}')
                                   for p in catalog.partitions if p.usage == 'Train']
        for number, name in choices:
            item = QListWidgetItem(name, self.training)
            item.setData(Qt.ItemDataRole.UserRole, number)
            item.setCheckState(Qt.CheckState.Checked if number in selected else Qt.CheckState.Unchecked)
        layout.addWidget(self.training, 1)
        locked = bool(classifier.learning_history)
        self.training.setEnabled(not locked)
        note = QLabel('Selections are fixed after the first learning round.' if locked else
                      'Select one or more training sources. Test audio is always excluded from training. '
                      'View recall under Learning progress → Test.')
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close if locked else
                                   QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        if not locked:
            buttons.accepted.connect(self._save)
        layout.addWidget(buttons)

    def _save(self):
        ids = [self.training.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.training.count())
               if self.training.item(i).checkState() == Qt.CheckState.Checked]
        cid = self.classifier.classifier_id
        try:
            updated = self.catalog.with_training(cid, ids)
            if self.classifier.labels:
                excluded = updated.training_exclusions(cid, self.context)
                if any(label.ref in excluded for label in self.classifier.labels):
                    raise ValueError('The selection excludes existing training labels. Include their partitions first.')
            self.result_catalog = updated
        except ValueError as exc:
            QMessageBox.warning(self, 'Training data', str(exc))
            return
        self.accept()
