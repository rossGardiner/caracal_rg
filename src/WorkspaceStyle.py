"""Visual hierarchy for the four workflow pages."""

WORKSPACE_STYLE = """
QWidget#guided_sidebar, QWidget#embedding_statistics {
    background: white;
    border: 1px solid #d7e1e8;
    border-radius: 8px;
}
QLabel#workflow_heading { font-size: 16px; font-weight: 600; padding-left: 7px; }
QLabel#workflow_progress { color: #597083; padding-left: 7px; }
QLabel#step_status { color: #07766e; font-weight: 600; }
QPushButton[guidedStep="true"] {
    text-align: left;
    padding: 9px 10px;
    font-weight: 500;
    border: 1px solid transparent;
    border-radius: 5px;
    background: transparent;
}
QPushButton[guidedStep="true"]:enabled:hover { background: #eff7f7; }
QPushButton[guidedStep="true"]:checked {
    background: #dcf3ef;
    color: #055e59;
}
QPushButton[guidedStep="true"]:focus { border-color: #07857e; }
QPushButton#guided_next { padding: 5px 18px; }
QLabel#page_heading { font-size: 21px; font-weight: 600; color: #173348; }
QLabel#guided_explanation, QLabel#stat_caption { color: #50677a; }
QLabel#stat_value { font-size: 17px; font-weight: 600; color: #106e6a; }
"""
