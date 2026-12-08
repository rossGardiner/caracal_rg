"""Top-level application shell with individually dockable workspaces.

Each MVC view lives in a movable dock whose content scrolls independently
when the user shrinks the main window or splits several workspaces.
"""

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QToolBar,
    QToolButton,
    QWidget,
)

from src.WelcomeWindow import WelcomePage, add_documentation_menu
from src.ApplicationIdentity import APP_NAME


class _WorkspaceTitleBar(QWidget):
    """Support native dragging, double-click detaching, and right-click snapping.

    Mouse events other than the double-click are ignored so QDockWidget
    continues handling its normal dock-and-split drag gestures.
    """

    def __init__(self, dock: QDockWidget, detach, snap):
        super().__init__(dock)
        self._detach = detach
        self._snap = snap
        self.setObjectName("workspace_title_bar")
        self.setToolTip(
            "Drag to rearrange · Right-click to snap · Double-click to detach"
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(7, 4, 4, 4)
        layout.setSpacing(6)

        grip = QLabel("⋮⋮", self)
        grip.setObjectName("workspace_drag_grip")
        grip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        grip.setToolTip("Drag this bar to rearrange")
        layout.addWidget(grip)
        self._drag_grip = grip

        title = QLabel(dock.windowTitle(), self)
        title.setObjectName("workspace_title_label")
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(title, 1)

        close = QToolButton(self)
        close.setObjectName("workspace_close_button")
        close.setText("×")
        close.setToolTip("Hide workspace")
        close.clicked.connect(dock.hide)
        layout.addWidget(close)
        self._close_button = close

    def set_detached(self, detached: bool):
        """Hide the dock's close control while in its own window."""
        self._close_button.setVisible(not detached)
        self._drag_grip.setVisible(not detached)
        self.setCursor(
            Qt.CursorShape.ArrowCursor if detached
            else Qt.CursorShape.OpenHandCursor
        )
        self.setToolTip(
            "Right-click to snap into the main pane · Double-click to dock back"
            if detached else
            "Drag to rearrange · Right-click to snap · Double-click to detach"
        )

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        actions = {
            menu.addAction(label): area
            for label, area in (
                ("Snap to left", Qt.DockWidgetArea.LeftDockWidgetArea),
                ("Snap to right", Qt.DockWidgetArea.RightDockWidgetArea),
                ("Snap to top", Qt.DockWidgetArea.TopDockWidgetArea),
                ("Snap to bottom", Qt.DockWidgetArea.BottomDockWidgetArea),
            )
        }
        selected = menu.exec(event.globalPos())
        menu.deleteLater()
        if selected in actions:
            self._snap(actions[selected])
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._detach()
            event.accept()
        else:
            event.ignore()

    def mousePressEvent(self, event):
        event.ignore()

    def mouseMoveEvent(self, event):
        event.ignore()

    def mouseReleaseEvent(self, event):
        event.ignore()


class _DetachedWorkspaceWindow(QMainWindow):
    """A regular OS-managed window, not a floating QDockWidget tool window."""

    def __init__(self, owner: "MainWindow", dock: QDockWidget):
        # No QWidget parent: this is a real top-level window, with its own
        # taskbar/window-manager presence and independent monitor placement.
        super().__init__(None, Qt.WindowType.Window)
        self._owner = owner
        self._dock = dock
        self.setWindowTitle(f"{dock.windowTitle()} — {APP_NAME}")

        toolbar = QToolBar("Workspace", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        dock_back = QAction("Dock back", self)
        dock_back.triggered.connect(lambda: owner._redock_workspace(dock))
        toolbar.addAction(dock_back)

    def closeEvent(self, event):
        if not self._owner._closing:
            # Closing a popped-out workspace returns it to the main window;
            # the view and its controller are not destroyed.
            self._owner._redock_workspace(self._dock)
        super().closeEvent(event)


class MainWindow(QMainWindow):
    """Application shell containing the application's independent MVC views.

    The shell owns layout only. Explorer, pipeline, active-learning,
    detections, and terminal behaviour remains inside their existing MVC objects.
    """

    guided_mode_changed = Signal(bool)

    def __init__(
        self,
        explorer_view: QWidget | None = None,
        pipeline_view: QWidget | None = None,
        active_learning_view: QWidget | None = None,
        terminal_view: QWidget | None = None,
        parent=None,
        *,
        detections_view: QWidget | None = None,
    ):
        super().__init__(parent)

        if explorer_view is not None and not isinstance(explorer_view, QWidget):
            raise TypeError(
                "explorer_view must be a QWidget"
            )

        if pipeline_view is not None and not isinstance(pipeline_view, QWidget):
            raise TypeError(
                "pipeline_view must be a QWidget"
            )

        if (
            active_learning_view is not None
            and not isinstance(active_learning_view, QWidget)
        ):
            raise TypeError(
                "active_learning_view must be a QWidget or None"
            )

        if (
            terminal_view is not None
            and not isinstance(terminal_view, QWidget)
        ):
            raise TypeError(
                "terminal_view must be a QWidget or None"
            )

        if detections_view is not None and not isinstance(detections_view, QWidget):
            raise TypeError("detections_view must be a QWidget or None")

        self.explorer_view = explorer_view
        self.pipeline_view = pipeline_view
        self.active_learning_view = active_learning_view
        self.terminal_view = terminal_view
        self.detections_view = detections_view

        self._view_docks: dict[int, QDockWidget] = {}
        self._workspace_docks: list[QDockWidget] = []
        self._workspace_actions: dict[QDockWidget, QAction] = {}
        self._detached_windows: dict[QDockWidget, _DetachedWorkspaceWindow] = {}
        self._dock_return_areas: dict[QDockWidget, Qt.DockWidgetArea] = {}
        self._closing = False
        self.guided_view = None
        self._guided_mode = False
        self._guided_dock_visibility = {}
        self._advanced_layout_state = None

        # Keep ordinary docking/splitting native. Pop-out workspaces use real
        # top-level windows rather than floating QDockWidget tool windows.
        self.setDockOptions(QMainWindow.DockOption.AllowNestedDocks)

        # The main window exists before and after any project. Its central
        # welcome page remains alive while project-owned docks come and go.
        self.explorer_dock = None
        self.pipeline_dock = None
        self.active_learning_dock = None
        self.detections_dock = None
        self.terminal_dock = None
        self._create_project_menu()
        self._create_view_menu()
        self._create_tools_menu()
        add_documentation_menu(self)
        self.welcome_page = WelcomePage(self)
        self.setCentralWidget(self.welcome_page)
        self.show_welcome()
        if explorer_view is not None:
            self.attach_project_views(
                explorer_view=explorer_view, pipeline_view=pipeline_view,
                active_learning_view=active_learning_view,
                detections_view=detections_view, terminal_view=terminal_view,
            )

        self.setWindowTitle(
            APP_NAME
        )

        # The preferred opening size must also fit on smaller displays.
        # Dock combinations must never force the shell to grow to fit their
        # content; the scroll areas absorb that overflow instead.
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(
                min(1450, max(1, int(available.width() * 0.9))),
                min(900, max(1, int(available.height() * 0.9))),
            )
        else:
            self.resize(1450, 900)

    def attach_project_views(self, *, explorer_view, pipeline_view,
                             active_learning_view=None, detections_view=None,
                             terminal_view=None):
        """Install a project's independent views into this *same* window."""
        if self._workspace_docks:
            raise RuntimeError("Close the current project before attaching another")
        if not isinstance(explorer_view, QWidget) or not isinstance(pipeline_view, QWidget):
            raise TypeError("Explorer and Pipelines views are required")
        self.explorer_view = explorer_view
        self.pipeline_view = pipeline_view
        self.active_learning_view = active_learning_view
        self.detections_view = detections_view
        self.terminal_view = terminal_view
        self.takeCentralWidget()  # Keep self.welcome_page alive for next Close.
        self.welcome_page.hide()
        self.explorer_dock = self._add_workspace("Explorer", "explorer_workspace_dock", explorer_view)
        self.pipeline_dock = self._add_workspace("Pipelines", "pipelines_workspace_dock", pipeline_view)
        self.active_learning_dock = (
            self._add_workspace("Active Learning", "active_learning_workspace_dock", active_learning_view)
            if active_learning_view is not None else None
        )
        self.detections_dock = (
            self._add_workspace("Detections", "detections_workspace_dock", detections_view)
            if detections_view is not None else None
        )
        self.terminal_dock = (
            self._add_workspace("Terminal", "terminal_workspace_dock", terminal_view)
            if terminal_view is not None else None
        )
        self._populate_workspace_actions()
        self.reset_workspace_layout()
        self._set_project_actions(True)

    def install_guided_view(self, guided_view: QWidget):
        """Expose Guided Mode for an already composed project session."""
        if not self._workspace_docks or self.guided_view is not None:
            raise RuntimeError("Guided view must be installed once per project")
        self.guided_view = guided_view
        self._set_project_actions(True)
        # Each project opens in Guided Mode by default, even if the user
        # switched to Advanced Mode in a previous project or session.
        self.set_guided_mode(True)

    def set_guided_mode(self, enabled: bool):
        """Switch presentation only; keep every worker/controller alive."""
        if not self._workspace_docks or self.guided_view is None:
            return
        enabled = bool(enabled)
        if enabled == self._guided_mode:
            self.workspace_toolbar.setVisible(not enabled)
            return
        if enabled:
            self._advanced_layout_state = self.saveState()
            self._guided_dock_visibility = {
                dock: (self._detached_windows[dock].isVisible()
                       if dock in self._detached_windows else dock.isVisible())
                for dock in self._workspace_docks
            }
            for dock in self._workspace_docks:
                detached = self._detached_windows.get(dock)
                if detached is not None:
                    detached.hide()
                else:
                    dock.hide()
            self.setCentralWidget(self.guided_view)
            self._guided_mode = True
            self._place_detections_view(in_guided=True)
            self.guided_view.set_active(True)
        else:
            if not self.guided_view.prepare_for_advanced_mode():
                return
            self.guided_view.set_active(False)
            self._place_detections_view(in_guided=False)
            self.takeCentralWidget()
            self.guided_view.setParent(self)  # Retain the same project-owned view.
            self._guided_mode = False
            for dock, was_visible in self._guided_dock_visibility.items():
                detached = self._detached_windows.get(dock)
                if detached is not None:
                    detached.setVisible(was_visible)
                else:
                    dock.setVisible(was_visible)
                self._sync_workspace_action(dock)
            self._guided_dock_visibility.clear()
        self.workspace_toolbar.setVisible(not enabled)
        self._sync_mode_actions()
        self.guided_mode_changed.emit(enabled)

    def _place_detections_view(self, *, in_guided):
        """Transfer the same MVC widget, never its dock or controller."""
        if self.detections_dock is None or self.guided_view is None:
            return
        advanced = self.detections_dock.widget()
        guided = self.guided_view.detections_host
        source, target = (advanced, guided) if in_guided else (guided, advanced)
        if target.widget() is self.detections_view:
            return
        if source.widget() is not self.detections_view or target.widget() is not None:
            raise RuntimeError("Unexpected detections view ownership")
        # setWidget alone deletes any previous scroll-area child. Explicitly
        # take ownership first; keep the dock registered for layout saving.
        view = source.takeWidget()
        target.setWidget(view)
        view.show()

    def project_workspace_state(self):
        """Persist the Advanced layout, not temporarily hidden Guided docks."""
        if self._guided_mode and self._advanced_layout_state is not None:
            return self._advanced_layout_state
        return self.saveState()

    def restore_project_workspace_state(self, state):
        """Restore dock layout without exposing docks over Guided Mode."""
        restored = self.restoreState(state)
        if restored and self._guided_mode:
            self._advanced_layout_state = self.saveState()
            self._guided_dock_visibility = {
                dock: (self._detached_windows[dock].isVisible()
                       if dock in self._detached_windows else dock.isVisible())
                for dock in self._workspace_docks
            }
            for dock in self._workspace_docks:
                detached = self._detached_windows.get(dock)
                if detached is not None:
                    detached.hide()
                else:
                    dock.hide()
        # Qt restores toolbar visibility alongside dock layout. The saved
        # layout describes Advanced Mode; the current mode owns visibility.
        # Apply this after capturing the Advanced layout, even if restoration
        # failed (Qt may have already changed widget visibility).
        self.workspace_toolbar.setVisible(
            bool(self._workspace_docks) and not self._guided_mode
        )
        return restored

    def clear_project_views(self):
        """Detach (without deleting) old project docks; caller retires them safely."""
        for dock in tuple(self._detached_windows):
            self._redock_workspace(dock)
        if self._guided_mode:
            self.guided_view.set_active(False)
            self._place_detections_view(in_guided=False)
            self.takeCentralWidget()
            self._guided_mode = False
        if self.guided_view is not None:
            self.guided_view.set_active(False)
            self.guided_view.hide()
            self.guided_view.deleteLater()
            self.guided_view = None
            self._guided_dock_visibility.clear()
            self._advanced_layout_state = None
        docks = tuple(self._workspace_docks)
        for dock in docks:
            dock.hide()
            self.removeDockWidget(dock)
            dock.setParent(None)
        self._workspace_docks.clear()
        self._view_docks.clear()
        self._workspace_actions.clear()
        self._detached_windows.clear()
        self._dock_return_areas.clear()
        self._populate_workspace_actions()
        self.explorer_dock = self.pipeline_dock = None
        self.active_learning_dock = self.detections_dock = self.terminal_dock = None
        self.explorer_view = self.pipeline_view = None
        self.active_learning_view = self.detections_view = self.terminal_view = None
        self.show_welcome()
        return docks

    def _set_project_actions(self, is_open):
        for action in (self.save_project_action, self.save_as_project_action,
                       self.close_project_action):
            action.setEnabled(is_open)
        self.workspace_toolbar.setVisible(is_open and not self._guided_mode)
        self.view_menu.menuAction().setVisible(is_open)

    def show_welcome(self):
        if self._workspace_docks:
            raise RuntimeError("Cannot display Getting Started over an open project")
        if self.centralWidget() is not self.welcome_page:
            self.setCentralWidget(self.welcome_page)
        self.welcome_page.show()
        self.setWindowTitle(APP_NAME)
        self._set_project_actions(False)
        self.statusBar().clearMessage()

    def _add_workspace(
        self,
        title: str,
        object_name: str,
        view: QWidget,
    ) -> QDockWidget:
        """Wrap one top-level application view in a movable dock."""

        dock = QDockWidget(
            title,
            self,
        )
        dock.setObjectName(
            object_name
        )
        dock.setAllowedAreas(
            Qt.DockWidgetArea.AllDockWidgetAreas
        )
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        dock.setTitleBarWidget(
            _WorkspaceTitleBar(
                dock,
                lambda d=dock: self._detach_workspace(d),
                lambda area, d=dock: self._snap_workspace(d, area),
            )
        )
        # A dock's child determines its minimum size. Give the dock a
        # shrinkable scroll area instead of the potentially large MVC view;
        # otherwise one view can prevent the whole window from being resized.
        scroll_area = QScrollArea(dock)
        scroll_area.setObjectName(f"{object_name}_scroll_area")
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        # Keep a small, usable dock footprint. ``Ignored`` plus a zero
        # minimum lets Qt collapse a dock until its title bar/drop target is
        # effectively unusable. ``Expanding`` still allows the scroll area
        # to shrink below the view's preferred size; its scrollbars handle
        # the overflowing content instead.
        scroll_area.setMinimumSize(160, 100)
        scroll_area.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        scroll_area.setWidget(view)
        dock.setWidget(scroll_area)

        self.addDockWidget(
            Qt.DockWidgetArea.LeftDockWidgetArea,
            dock,
        )

        self._workspace_docks.append(
            dock
        )
        self._view_docks[id(view)] = dock

        return dock

    def _create_project_menu(self):
        """Project actions are implemented by the application composition root."""
        project_menu = self.menuBar().addMenu("&File")
        self.new_project_action = QAction("New Project", self)
        self.new_project_action.setShortcut("Ctrl+N")
        self.open_project_action = QAction("Open Project…", self)
        self.save_project_action = QAction("Save Project", self)
        self.save_as_project_action = QAction("Save Project As…", self)
        project_menu.addAction(self.new_project_action)
        project_menu.addAction(self.open_project_action)
        project_menu.addSeparator()
        project_menu.addAction(self.save_project_action)
        project_menu.addAction(self.save_as_project_action)
        project_menu.addSeparator()
        self.close_project_action = QAction("Close Project", self)
        project_menu.addAction(self.close_project_action)
        self.save_project_action.setShortcut("Ctrl+S")
        self.open_project_action.setShortcut("Ctrl+O")

    def _create_tools_menu(self):
        tools_menu = self.menuBar().addMenu("&Tools")
        self.onnx_runtime_diagnostics_action = QAction("ONNX Runtime Diagnostics…", self)
        tools_menu.addAction(self.onnx_runtime_diagnostics_action)
        self._onnx_runtime_diagnostics_dialog = None
        self.onnx_runtime_diagnostics_action.triggered.connect(self._open_onnx_runtime_diagnostics)

    def _open_onnx_runtime_diagnostics(self):
        if self._onnx_runtime_diagnostics_dialog is None:
            from src.ONNXRuntimeDiagnosticsDialog import ONNXRuntimeDiagnosticsDialog

            self._onnx_runtime_diagnostics_dialog = ONNXRuntimeDiagnosticsDialog(self)
        self._onnx_runtime_diagnostics_dialog.show()
        self._onnx_runtime_diagnostics_dialog.raise_()
        self._onnx_runtime_diagnostics_dialog.activateWindow()

    def _create_view_menu(self):
        """Keep every workspace accessible even when its dock is hidden."""

        view_menu = self.menuBar().addMenu("&View")
        self.view_menu = view_menu
        workspace_toolbar = QToolBar("Workspaces", self)
        workspace_toolbar.setObjectName("workspace_switcher_toolbar")
        workspace_toolbar.setMovable(False)
        workspace_toolbar.setFloatable(False)
        workspace_toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        self.addToolBar(workspace_toolbar)
        self.workspace_toolbar = workspace_toolbar

        self.reset_layout_action = QAction("Reset workspace layout", self)
        self.reset_layout_action.triggered.connect(self.reset_workspace_layout)
        self.guided_mode_action = QAction("Guided Mode", self)
        self.advanced_mode_action = QAction("Advanced Mode", self)
        self.guided_mode_action.triggered.connect(lambda: self.set_guided_mode(True))
        self.advanced_mode_action.triggered.connect(lambda: self.set_guided_mode(False))
        self._populate_workspace_actions()

    def _sync_mode_actions(self):
        """Mode commands are actions, not persistent check-boxes."""
        available = bool(self._workspace_docks and self.guided_view is not None)
        self.guided_mode_action.setEnabled(available and not self._guided_mode)
        self.advanced_mode_action.setEnabled(available and self._guided_mode)

    def _populate_workspace_actions(self):
        """Rebuild actions, so no QAction points at a destroyed project dock."""
        self.view_menu.clear()
        self.workspace_toolbar.clear()
        self._workspace_actions.clear()
        self._sync_mode_actions()
        if self._workspace_docks:
            self.view_menu.addAction(self.guided_mode_action)
            self.view_menu.addAction(self.advanced_mode_action)
            self.view_menu.addSeparator()
        for dock in self._workspace_docks:
            action = QAction(dock.windowTitle(), self.view_menu)
            action.setCheckable(True)
            action.toggled.connect(lambda visible, d=dock: self._set_workspace_visible(d, visible))
            dock.visibilityChanged.connect(lambda _visible, d=dock: self._sync_workspace_action(d))
            self._workspace_actions[dock] = action
            self.view_menu.addAction(action)
            self.workspace_toolbar.addAction(action)
        if self._workspace_docks:
            self.view_menu.addSeparator()
            self.view_menu.addAction(self.reset_layout_action)

    def _sync_workspace_action(self, dock: QDockWidget):
        action = self._workspace_actions.get(dock)
        if action is None:
            return
        detached = self._detached_windows.get(dock)
        visible = detached.isVisible() if detached is not None else dock.isVisible()
        action.blockSignals(True)
        action.setChecked(visible)
        action.blockSignals(False)

    def _set_workspace_visible(self, dock: QDockWidget, visible: bool):
        if self._guided_mode:
            return  # Workspaces are accessible again when leaving Guided Mode.
        detached = self._detached_windows.get(dock)
        if detached is not None:
            if visible:
                detached.showNormal()
                detached.raise_()
                detached.activateWindow()
            else:
                detached.hide()
        else:
            dock.setVisible(visible)
            if visible:
                dock.raise_()
        self._sync_workspace_action(dock)

    def _detach_workspace(self, dock: QDockWidget):
        """Move an existing workspace into its own ordinary top-level window."""
        existing = self._detached_windows.get(dock)
        if existing is not None:
            self._redock_workspace(dock)
            return

        # Move the entire QDockWidget, including its QScrollArea and MVC view.
        # QDockWidget has no takeWidget() API: setWidget(None) is *not* a safe
        # ownership transfer and caused blank/destroyed detached workspaces.
        origin = dock.mapToGlobal(QPoint(0, 0))
        width, height = dock.width(), dock.height()
        area = self.dockWidgetArea(dock)
        self._dock_return_areas[dock] = (
            area if area != Qt.DockWidgetArea.NoDockWidgetArea
            else Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.removeDockWidget(dock)  # hides, but does not delete the dock

        window = _DetachedWorkspaceWindow(self, dock)
        window.setCentralWidget(dock)  # transfers the whole intact dock
        self._detached_windows[dock] = window

        # This dock is now regular content inside the standalone window.
        # Move the *outer* OS window, not the inner dock, when dragging.
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        title_bar = dock.titleBarWidget()
        if isinstance(title_bar, _WorkspaceTitleBar):
            title_bar.set_detached(True)
        dock.show()  # removeDockWidget() hid the dock

        screen = QGuiApplication.screenAt(origin) or self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(max(480, width), available.width())
            height = min(max(320, height), available.height())
            window.resize(width, height)
            window.move(
                max(available.left(), min(origin.x() + 24, available.right() - width + 1)),
                max(available.top(), min(origin.y() + 24, available.bottom() - height + 1)),
            )
        else:
            window.resize(max(480, width), max(320, height))
            window.move(origin + QPoint(24, 24))

        window.show()
        window.raise_()
        window.activateWindow()
        self._sync_workspace_action(dock)

    def _redock_workspace(self, dock: QDockWidget):
        """Return the intact dock and its existing view to the main window."""
        window = self._detached_windows.pop(dock, None)
        if window is None:
            return

        # takeCentralWidget() explicitly transfers ownership, unlike
        # QDockWidget.setWidget(None). The scroll area never leaves its dock.
        returned_dock = window.takeCentralWidget()
        if returned_dock is not dock:
            raise RuntimeError("Detached window lost its workspace dock")

        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        title_bar = dock.titleBarWidget()
        if isinstance(title_bar, _WorkspaceTitleBar):
            title_bar.set_detached(False)

        area = self._dock_return_areas.pop(
            dock, Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.addDockWidget(area, dock)
        dock.show()
        dock.raise_()
        window.hide()
        window.deleteLater()
        self._sync_workspace_action(dock)

    def _snap_workspace(self, dock: QDockWidget, area: Qt.DockWidgetArea):
        """Place one workspace on an outer edge without dragging or recreating it."""

        self._redock_workspace(dock)
        opposite, corners, orientation = {
            Qt.DockWidgetArea.LeftDockWidgetArea: (
                Qt.DockWidgetArea.RightDockWidgetArea,
                (Qt.Corner.TopLeftCorner, Qt.Corner.BottomLeftCorner),
                Qt.Orientation.Horizontal,
            ),
            Qt.DockWidgetArea.RightDockWidgetArea: (
                Qt.DockWidgetArea.LeftDockWidgetArea,
                (Qt.Corner.TopRightCorner, Qt.Corner.BottomRightCorner),
                Qt.Orientation.Horizontal,
            ),
            Qt.DockWidgetArea.TopDockWidgetArea: (
                Qt.DockWidgetArea.BottomDockWidgetArea,
                (Qt.Corner.TopLeftCorner, Qt.Corner.TopRightCorner),
                Qt.Orientation.Vertical,
            ),
            Qt.DockWidgetArea.BottomDockWidgetArea: (
                Qt.DockWidgetArea.TopDockWidgetArea,
                (Qt.Corner.BottomLeftCorner, Qt.Corner.BottomRightCorner),
                Qt.Orientation.Vertical,
            ),
        }[area]

        # Give the requested edge to this workspace. Otherwise Qt may stack
        # it below/alongside a peer already occupying that same dock area.
        for peer in self._workspace_docks:
            if (peer is dock or peer in self._detached_windows
                    or self.dockWidgetArea(peer) != area):
                continue
            hidden = peer.isHidden()
            self.removeDockWidget(peer)
            self.addDockWidget(opposite, peer)
            peer.setVisible(not hidden)

        self.removeDockWidget(dock)
        dock.setFloating(False)
        self.addDockWidget(area, dock)
        for corner in corners:
            self.setCorner(corner, area)
        dock.show()
        dock.raise_()
        extent = self.width() if orientation == Qt.Orientation.Horizontal else self.height()
        self.resizeDocks([dock], [max(1, extent // 2)], orientation)
        self._sync_workspace_action(dock)

    def reset_workspace_layout(self):
        """Show Explorer and Active Learning side by side with title bars.

        Pipelines and Terminal start hidden to avoid squeezing the two larger
        views; users can reveal them from the Workspaces toolbar or View menu.
        """
        if not self._workspace_docks:
            return
        for dock in tuple(self._detached_windows):
            self._redock_workspace(dock)

        for dock in self._workspace_docks:
            dock.setFloating(False)
            self.removeDockWidget(dock)

        # Register the docks before splitting to keep Qt's dock area bookkeeping
        # consistent when the user resets after moving/hiding workspaces.
        for dock in self._workspace_docks:
            self.addDockWidget(
                Qt.DockWidgetArea.LeftDockWidgetArea,
                dock,
            )

        secondary = (
            self.active_learning_dock
            or self.pipeline_dock
            or self.terminal_dock
        )
        self.splitDockWidget(
            self.explorer_dock,
            secondary,
            Qt.Orientation.Horizontal,
        )

        # Hidden docks are pre-positioned; revealing one creates a split,
        # rather than a tab group or a separate top-level window.
        if self.pipeline_dock is not secondary:
            self.splitDockWidget(
                secondary,
                self.pipeline_dock,
                Qt.Orientation.Vertical,
            )
        if self.detections_dock is not None and self.detections_dock is not secondary:
            self.splitDockWidget(
                secondary,
                self.detections_dock,
                Qt.Orientation.Vertical,
            )
        if self.terminal_dock is not None and self.terminal_dock is not secondary:
            self.splitDockWidget(
                self.explorer_dock,
                self.terminal_dock,
                Qt.Orientation.Vertical,
            )

        for dock in self._workspace_docks:
            dock.setVisible(
                dock is self.explorer_dock or dock is secondary
            )

        QTimer.singleShot(0, self._size_default_workspaces)
        for dock in self._workspace_docks:
            self._sync_workspace_action(dock)

    def _size_default_workspaces(self):
        """Give Explorer slightly more width when its partner is visible."""
        secondary = (
            self.active_learning_dock
            or self.pipeline_dock
            or self.terminal_dock
        )
        if secondary is not None and self.explorer_dock is not None and secondary.isVisible() and self.explorer_dock.isVisible():
            self.resizeDocks(
                [self.explorer_dock, secondary],
                [850, 650],
                Qt.Orientation.Horizontal,
            )

    def focus_view(
        self,
        view: QWidget,
    ):
        """Reveal and select one composed application view."""

        if self._guided_mode:
            self.statusBar().showMessage(
                "Choose View → Advanced Mode to open this workspace.", 5000
            )
            return
        dock = self._view_docks.get(
            id(view)
        )
        if dock is None:
            raise ValueError(
                "view is not managed by this MainWindow"
            )

        detached = self._detached_windows.get(dock)
        if detached is not None:
            detached.showNormal()
            detached.raise_()
            detached.activateWindow()
        else:
            dock.show()
            dock.raise_()
        self._sync_workspace_action(dock)
        view.setFocus(
            Qt.FocusReason.OtherFocusReason
        )

    def closeEvent(
        self,
        event,
    ):
        """Allow composed views to release background resources cleanly."""

        before_close = getattr(self, "project_before_close", None)
        if callable(before_close) and not before_close():
            event.ignore()
            return
        self._closing = True
        for window in tuple(self._detached_windows.values()):
            window.close()

        shutdown = getattr(
            self.explorer_view,
            "shutdown",
            None,
        )

        if callable(shutdown):
            shutdown()

        super().closeEvent(
            event
        )
