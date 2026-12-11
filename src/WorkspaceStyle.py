"""Scoped project workspace styling, matching the existing application palette."""

WORKSPACE_STYLE = """
QWidget#guided_sidebar {
    background: #162534;
    border: 1px solid #2a4053;
    border-radius: 8px;
}
QPushButton[guidedStep="true"] {
    text-align: left;
    padding: 10px 12px;
    border: 1px solid transparent;
    border-radius: 5px;
    background: transparent;
}
QPushButton[guidedStep="true"]:hover:!disabled {
    background: #2a4053;
}
QPushButton[guidedStep="true"]:checked {
    background: #246c65;
    color: #ffffff;
    border-color: #6bdfcb;
}
QPushButton[guidedStep="true"]:disabled {
    color: #8395a4;
}
QPushButton#guided_next {
    background: #246c65;
    color: #ffffff;
    padding: 9px 16px;
    border: 1px solid #458e83;
    border-radius: 5px;
    font-weight: 600;
}
QPushButton#guided_next:hover:!disabled {
    background: #327f75;
}
QPushButton#guided_next:disabled {
    background: #263745;
    color: #8395a4;
    border-color: #344959;
}
"""
