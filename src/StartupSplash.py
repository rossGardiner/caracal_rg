"""Shared artwork for the build and the separate source-launch helper."""


def splash_image(app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from src.ApplicationIdentity import APP_NAME

    image = QImage(440, 176, QImage.Format.Format_RGB32)
    image.fill(QColor("#f5f8fb"))
    with QPainter(image) as painter:
        painter.fillRect(0, 0, image.width(), 4, QColor("#147884"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, height in enumerate((8, 20, 34, 16, 26, 12, 6)):
            painter.fillRect(200 + i * 6, 47 - height // 2, 4, height, QColor("#147884"))
        font = app.font()
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(26)
        painter.setFont(font)
        painter.setPen(QColor("#19344e"))
        painter.drawText(12, 71, 416, 40, Qt.AlignmentFlag.AlignCenter, APP_NAME)
        font.setWeight(QFont.Weight.Normal)
        font.setPixelSize(15)
        painter.setFont(font)
        painter.setPen(QColor("#48647b"))
        painter.drawText(12, 112, 416, 30, Qt.AlignmentFlag.AlignCenter, "Starting application…")
    return image


def main():
    import os
    import threading
    from PySide6.QtCore import QMetaObject, Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QSplashScreen

    app = QApplication([])
    splash = QSplashScreen(QPixmap.fromImage(splash_image(app)))

    def wait_for_parent():
        # EOF also covers a crash during native library initialisation.
        try:
            os.read(0, 1)
        finally:
            QMetaObject.invokeMethod(app, "quit", Qt.ConnectionType.QueuedConnection)

    splash.show()
    threading.Thread(target=wait_for_parent, daemon=True).start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
