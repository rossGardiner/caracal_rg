"""Application-wide presentation style. No MVC or pipeline responsibilities.

The QSS file is kept separate so the visual system can evolve without
changing widget logic. Roboto is preferred when installed locally; no font
files or third-party theme package are bundled.
"""

from src.ResourcePaths import resource_path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication


_STYLESHEET = resource_path("src/styles/application.qss")
_FONT_FAMILIES = ("Roboto", "Inter", "Noto Sans", "Segoe UI", "Arial")


def apply_application_theme(app: QApplication) -> None:
    """Apply one consistent theme, including independently detached windows."""
    app.setStyle("Fusion")

    installed = set(QFontDatabase.families())
    for family in _FONT_FAMILIES:
        if family in installed:
            app.setFont(QFont(family, 10))
            break

    # Palette also covers rich-text links and items not fully governed by QSS.
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f3f6f9"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#203649"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f6f9fb"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#203649"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#203649"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#08766f"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Link, QColor("#066b67"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#6a7c8c"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#778898"))
    app.setPalette(palette)

    app.setStyleSheet(_STYLESHEET.read_text(encoding="utf-8"))
