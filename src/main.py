"""Caracal application entry point.

A single QMainWindow hosts Getting Started and successive project sessions.
Projects own their workers, working classifiers and detections.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def _initialise_training_runtime():
    """Load Adam's lazy native dependencies before Qt and multimedia.

    A playback-then-train sequence can segfault during Triton's first
    import on some installations. Use the real optimiser API on a tiny
    CPU parameter to establish the tested startup order without training
    a model, touching CUDA, or advancing the application's random state.
    """
    print("Initialising PyTorch training runtime…", flush=True)
    import torch

    parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32, device="cpu"))
    optimizer = torch.optim.Adam([parameter])
    del optimizer, parameter
    print("PyTorch training runtime ready", flush=True)


def _start_source_splash():
    if getattr(sys, "frozen", False) or os.environ.get("QT_QPA_PLATFORM") in ("offscreen", "minimal"):
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "src.StartupSplash"],
            cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
        )
    except OSError:
        return None  # A missing splash should never prevent startup.


def _close_startup_splash(helper=None):
    if helper is not None:
        if not helper.stdin.closed:
            from threading import Thread
            helper.stdin.close()
            # Reap the helper without delaying the main window's first paint.
            Thread(target=helper.wait, daemon=True).start()
        return
    if not getattr(sys, "frozen", False) or sys.platform == "darwin":
        return
    try:
        import pyi_splash
    except ImportError:
        return
    if pyi_splash.is_alive():
        pyi_splash.close()


def main():
    if not getattr(sys, "frozen", False) and not __package__:
        # Direct execution (python src/main.py) puts src/ on sys.path.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    helper = _start_source_splash()
    try:
        return _run_application(helper)
    finally:
        if helper is not None:
            helper.stdin.close()
            try:
                helper.wait(timeout=1)
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()


def _run_application(helper):
    # Keep all Qt and application imports below this call. Importing the
    # GUI modules at module scope defeats the required native load order.
    _initialise_training_runtime()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from src.ErrorDialogs import show_error
    from src.ArchiveProgress import ArchiveProgress
    from src.ApplicationTheme import apply_application_theme
    from src.MainWindow import MainWindow
    from src.ProjectFile import ProjectFile
    from src.ApplicationIdentity import APP_NAME, ORGANIZATION_NAME, CI_SMOKE_TEST_ENV
    from src.QtSignalHandler import QtSignalHandler

    parser = argparse.ArgumentParser(add_help=False)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--project", default=None)
    choices.add_argument("--new-project", action="store_true")
    options, qt_args = parser.parse_known_args(sys.argv[1:])

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORGANIZATION_NAME)
    apply_application_theme(app)
    signal_handler = QtSignalHandler(app)  # Create once, not for every project.
    window = MainWindow()
    current = None
    retired = []
    allow_close = False

    closing = False
    transition_pending = False

    def show_window():
        window.show()
        _close_startup_splash(helper)

    def poll_retired():
        """Retire resources only after their explicitly owned workers exit."""
        nonlocal allow_close
        for session in tuple(retired):
            if session.drained:
                session.dispose()
                retired.remove(session)
        if not retired:
            retire_timer.stop()
            if closing and not allow_close:
                allow_close = True
                QTimer.singleShot(0, window.close)

    retire_timer = QTimer(window)
    retire_timer.setInterval(100)
    retire_timer.timeout.connect(poll_retired)

    def retire(session):
        session.shutdown()
        retired.append(session)
        retire_timer.start()
        poll_retired()

    def dispose_current():
        nonlocal current
        if current is not None:
            old, current = current, None
            retire(old)

    def activate_project(project_path=None):
        nonlocal current, transition_pending
        if closing:
            return
        if project_path == "welcome":
            dispose_current()
            transition_pending = False
            return
        transition_pending = True
        try:
            from src.ProjectSession import ProjectSession
            session = ProjectSession(window, project_path)
        except Exception as exc:
            transition_pending = False
            show_window()
            show_error(window, "Could not open project", str(exc))
            return

        progress = None

        def finish_open():
            nonlocal transition_pending
            if progress is not None:
                session.archive_ready.disconnect(install)
                session.archive_failed.disconnect(failed)
                session.archive_progress.disconnect(update_progress)
                progress.close()
                progress.deleteLater()
            transition_pending = False
            if not window.isVisible():
                show_window()

        def failed(message):
            retire(session)
            finish_open()
            show_error(window, "Could not open project", str(message))

        def install(payload=None):
            nonlocal current
            # Archive validation/extraction succeeded. Keep the previous project
            # available until this point, including on a failed archive read.
            dispose_current()
            try:
                session.open(payload)
                current = session
            except Exception as exc:
                failed(exc)
                return
            finish_open()

        progress = ArchiveProgress(window, "Opening project…" if project_path is not None
                                   else "Starting new project…")

        def update_progress(state):
            progress.update(state)

        session.archive_ready.connect(install)
        session.archive_failed.connect(failed)
        session.archive_progress.connect(update_progress)
        try:
            session.prepare_open()
        except Exception as exc:
            failed(exc)

    def begin_close():
        nonlocal closing, transition_pending
        transition_pending = False
        closing = True
        window.setEnabled(False)
        window.statusBar().showMessage("Closing project…")
        dispose_current()
        poll_retired()

    def request_transition(destination, title):
        """One save/discard/cancel policy for new, open, close and application exit."""
        nonlocal transition_pending
        if closing or transition_pending:
            return
        owner = current
        if owner is not None and owner.busy():
            QMessageBox.warning(window, "Project busy", "Finish the current operation first.")
            return
        transition_pending = True

        def proceed():
            nonlocal transition_pending
            if current is not owner or closing:
                transition_pending = False
                return
            if destination == "exit":
                begin_close()
            else:
                activate_project(destination)

        if owner is None or not owner.needs_save():
            QTimer.singleShot(0, proceed)
            return
        dialog = QMessageBox(window)
        dialog.setWindowTitle(title)
        dialog.setText("Save the current project before continuing?")
        dialog.setInformativeText("Discard loses unsaved project work, including classifier changes. Models already saved to the model library are unaffected.")
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel
        )
        dialog.setDefaultButton(QMessageBox.StandardButton.Save)
        choice = dialog.exec()
        if choice == QMessageBox.StandardButton.Discard:
            QTimer.singleShot(0, proceed)
        elif choice == QMessageBox.StandardButton.Save and owner.save():
            # A failed archive write must release the transition guard too.
            owner.after_save(proceed, on_failure=cancel_transition)
        else:
            transition_pending = False

    def cancel_transition():
        nonlocal transition_pending
        transition_pending = False

    def open_project():
        if closing or transition_pending:
            return
        filename, _ = QFileDialog.getOpenFileName(
            window, "Open Project", str(Path.home()), ProjectFile.OPEN_FILTER)
        if not filename:
            return
        path = Path(filename).expanduser().resolve()
        if current is not None and current.path() == path:
            window.statusBar().showMessage("That project is already open.", 4000)
            return
        request_transition(path, "Open Project")

    def before_close():
        if allow_close:
            return True
        if not closing:
            request_transition("exit", f"Close {APP_NAME}")
        return False

    signal_handler.set_close_callback(window.close)
    window.project_before_close = before_close
    window.new_project_action.triggered.connect(
        lambda: request_transition(None, "New Project"))
    window.close_project_action.triggered.connect(
        lambda: request_transition("welcome", "Close Project"))
    window.open_project_action.triggered.connect(open_project)
    window.welcome_page.new_project_requested.connect(
        lambda: request_transition(None, "New Project"))
    window.welcome_page.open_project_requested.connect(open_project)
    window.save_project_action.triggered.connect(lambda: current.save() if current else None)
    window.save_as_project_action.triggered.connect(
        lambda: current.save(save_as=True) if current else None)

    # Show the first project only after its asynchronous setup has finished.
    # Close Project still returns to Getting Started in the same window.
    smoke = (os.environ.get(CI_SMOKE_TEST_ENV) == "1"
             or os.environ.get("AUDIO_ANALYSIS_CI_SMOKE_TEST") == "1")
    if options.project is not None:
        QTimer.singleShot(0, lambda: activate_project(Path(options.project).expanduser().resolve()))
    elif options.new_project or not smoke:
        QTimer.singleShot(0, activate_project)
    else:
        show_window()
    if smoke:
        QTimer.singleShot(250, window.close)
    return app.exec()


if __name__ == "__main__":
    from src.ApplicationIdentity import CI_SMOKE_TEST_ENV

    if os.environ.get(CI_SMOKE_TEST_ENV) == "1" and os.environ.get("CARACAL_RELEASE_TEST") == "1":
        from src.ReleaseSmoke import check_release
        sys.exit(check_release(main))
    else:
        sys.exit(main())
