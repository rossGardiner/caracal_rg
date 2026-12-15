"""Single application shell; project pages have one permanent owner."""
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtWidgets import QMainWindow

from src.WelcomeWindow import WelcomePage, add_documentation_menu
from src.ApplicationIdentity import APP_NAME
from src.ApplicationIcons import icon


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.project_view = None
        self._create_project_menu()
        self._create_tools_menu()
        add_documentation_menu(self)
        self.welcome_page = WelcomePage(self)
        self.show_welcome()
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(1450, int(available.width() * 0.9)),
                        min(900, int(available.height() * 0.9)))
        else:
            self.resize(1450, 900)

    def install_project_view(self, view):
        if self.project_view is not None:
            raise RuntimeError("A project is already installed")
        welcome = self.takeCentralWidget()
        if welcome is not None:
            welcome.hide()
            welcome.setParent(self)
        self.project_view = view
        self.setCentralWidget(view)
        view.show()
        self._set_project_actions(True)
        view.set_active(True)

    def clear_project_views(self):
        """Detach the project; the session retains it until its workers retire."""
        view = self.project_view
        if view is not None:
            view.set_active(False)
            self.takeCentralWidget()
            view.hide()
            view.setParent(None)
            self.project_view = None
        self.show_welcome()
        return (view,) if view is not None else ()

    def _set_project_actions(self, is_open):
        for action in (self.save_project_action, self.save_as_project_action,
                       self.close_project_action, self.pipeline_editor_action, self.log_action):
            action.setEnabled(is_open)

    def show_welcome(self):
        if self.project_view is not None:
            raise RuntimeError("Cannot display welcome over an open project")
        if self.centralWidget() is not self.welcome_page:
            self.setCentralWidget(self.welcome_page)
        self.welcome_page.show()
        self.setWindowTitle(APP_NAME)
        self._set_project_actions(False)
        self.statusBar().clearMessage()

    def _create_project_menu(self):
        """Project actions are implemented by the application composition root."""
        project_menu = self.menuBar().addMenu("&File")
        self.new_project_action = QAction(icon("plus"), "New Project", self)
        self.new_project_action.setShortcut("Ctrl+N")
        self.open_project_action = QAction(icon("folder"), "Open Project…", self)
        self.save_project_action = QAction(icon("save"), "Save Project", self)
        self.save_as_project_action = QAction(icon("copy"), "Save Project As…", self)
        project_menu.addAction(self.new_project_action)
        project_menu.addAction(self.open_project_action)
        project_menu.addSeparator()
        project_menu.addAction(self.save_project_action)
        project_menu.addAction(self.save_as_project_action)
        project_menu.addSeparator()
        self.close_project_action = QAction(icon("close"), "Close Project", self)
        project_menu.addAction(self.close_project_action)
        self.save_project_action.setShortcut("Ctrl+S")
        self.open_project_action.setShortcut("Ctrl+O")

    def _create_tools_menu(self):
        tools_menu = self.menuBar().addMenu("&Tools")
        self.log_action = QAction(icon("file"), "Application log…", self)
        tools_menu.addAction(self.log_action)
        self.pipeline_editor_action = QAction(icon("settings"), "Edit pipeline…", self)
        tools_menu.addAction(self.pipeline_editor_action)
        self.onnx_runtime_diagnostics_action = QAction(icon("verify"), "ONNX Runtime Diagnostics…", self)
        tools_menu.addAction(self.onnx_runtime_diagnostics_action)
        self._onnx_runtime_diagnostics_dialog = None
        self.onnx_runtime_diagnostics_action.triggered.connect(self._open_onnx_runtime_diagnostics)

    def _open_onnx_runtime_diagnostics(self):
        if self._onnx_runtime_diagnostics_dialog is None:
            from src.ONNXRuntimeDiagnosticsDialog import ONNXRuntimeDiagnosticsDialog

            self._onnx_runtime_diagnostics_dialog = ONNXRuntimeDiagnosticsDialog(self)
        self._onnx_runtime_diagnostics_dialog.refresh()
        self._onnx_runtime_diagnostics_dialog.show()
        self._onnx_runtime_diagnostics_dialog.raise_()
        self._onnx_runtime_diagnostics_dialog.activateWindow()

    def closeEvent(self, event):
        before_close = getattr(self, "project_before_close", None)
        if callable(before_close) and not before_close():
            event.ignore()
            return
        super().closeEvent(event)
