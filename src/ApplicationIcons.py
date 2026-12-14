"""Small original line icons, embedded so the frozen app needs no asset paths."""
from functools import lru_cache

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


# Each entry is an SVG path in the same 24-unit coordinate system.
_PATHS = {
    'folder': 'M3 18V6Q3 4 5 4H10L12 7H19Q21 7 21 9V11 M3 18L6 11H22L19 20H5Q3 20 3 18Z',
    'file': 'M5 3H14L19 8V21H5Z M14 3V8H19 M9 13H15M9 17H13',
    'audio': 'M3 10V14M7.5 6V18M12 2V22M16.5 8V16M21 10V14',
    'layers': 'M2 7L12 2L22 7L12 12Z M2 12L12 17L22 12 M2 17L12 22L22 17',
    'training': 'M4 18V14M10 18V10M16 18V13 M3 10L10 4L16 8L22 2 M17 2H22V7',
    'scan': 'M3 8V4H8M16 4H21V8M21 16V20H16M8 20H3V16M5 12H9L11 8L14 16L16 12H19',
    'listen': 'M3 16V12A9 9 0 0 1 21 12V16 M3 13H7V20H5Q3 20 3 18Z M21 13H17V20H19Q21 20 21 18Z',
    'play': 'M6 3L20 12L6 21Z',
    'skip': 'M4 5L15 12L4 19Z M19 5V19',
    'stop': 'M5 5H19V19H5Z',
    'back': 'M20 12H4M11 5L4 12L11 19',
    'next': 'M4 12H20M13 5L20 12L13 19',
    'switch': 'M3 7H20L16 3M21 17H4L8 21',
    'plus': 'M5 12H19M12 5V19',
    'minus': 'M5 12H19',
    'close': 'M5 5L19 19M5 19L19 5',
    'check': 'M3 12L9 18L21 6',
    'uncertain': 'M7 8A5 5 0 1 1 15 12Q12 14 12 16M12 20V20.5',
    'verify': 'M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M8 12L11 15L16 9',
    'select': 'M4 4H20V20H4Z M8 12L11 15L17 9',
    'refresh': 'M20 10A8 8 0 0 0 5 8L4 10M4 5V10H9 M4 14A8 8 0 0 0 19 16L20 14M15 14H20V19',
    'import': 'M4 15V20H20V15M12 3V15M7 10L12 15L17 10',
    'export': 'M4 15V20H20V15M12 15V3M7 8L12 3L17 8',
    'save': 'M4 3H16L21 8V21H4Z M8 3V9H16V3M8 21V14H17V21',
    'database': 'M4 6C4 2 20 2 20 6C20 10 4 10 4 6V18C4 22 20 22 20 18V6 M4 12C4 16 20 16 20 12',
    'settings': 'M3 7H7M11 7H21M3 17H13M17 17H21 M11 7A2 2 0 1 1 7 7A2 2 0 1 1 11 7 M17 17A2 2 0 1 1 13 17A2 2 0 1 1 17 17',
    'search': 'M17 10A7 7 0 1 1 3 10A7 7 0 1 1 17 10M15 15L21 21',
    'trash': 'M3 6H21 M9 6V3H15V6 M6 6L7 21H17L18 6 M10 10V17M14 10V17',
    'edit': 'M4 16L17 3L21 7L8 20L3 21Z M14 6L18 10',
    'copy': 'M8 8H20V21H8Z M4 16V3H15',
    'merge': 'M5 20V17Q5 14 9 12L12 10V3 M19 20V17Q19 14 15 12L12 10 M7 8L12 3L17 8',
    'book': 'M12 6Q7 3 2 5V19Q7 17 12 20Q17 17 22 19V5Q17 3 12 6V20',
    'code': 'M8 6L2 12L8 18 M16 6L22 12L16 18 M14 3L10 21',
}


@lru_cache(maxsize=None)
def icon(name: str, *, light=False) -> QIcon:
    """Build both display densities once. Use a lighter stroke on solid action buttons."""
    result = QIcon()
    for mode, colour in ((QIcon.Mode.Normal, '#ffffff' if light else '#126e70'),
                         (QIcon.Mode.Disabled, '#8999a6')):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
               f'<path d="{_PATHS[name]}" stroke="{colour}" fill="none" stroke-width="1.9" '
               'stroke-linecap="round" stroke-linejoin="round"/></svg>')
        renderer = QSvgRenderer(svg.encode())
        for scale in (1, 2):
            image = QPixmap(QSize(16, 16) * scale)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            renderer.render(painter)
            painter.end()
            image.setDevicePixelRatio(scale)
            result.addPixmap(image, mode)
    return result
