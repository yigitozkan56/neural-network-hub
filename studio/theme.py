"""Monochrome Brutalist QSS Theme matching index.html / style.css."""

BRUTALIST_QSS = """
* {
    border-radius: 0px;
    font-family: "JetBrains Mono", "Consolas", "Courier New", monospace;
    font-size: 11px;
}

QMainWindow, QWidget {
    background-color: #000000;
    color: #FFFFFF;
}

QFrame#TopBar, QFrame#BottomBar {
    background-color: #0A0A0A;
    border-bottom: 1px solid #2A2A2A;
}

QFrame#BottomBar {
    border-bottom: none;
    border-top: 1px solid #2A2A2A;
}

QFrame#LeftRail {
    background-color: #000000;
    border-right: 1px solid #2A2A2A;
}

QFrame#PanelBox {
    background-color: #0A0A0A;
    border: 1px solid #2A2A2A;
}

QLabel#MutedTag {
    color: #888888;
    font-size: 10px;
    letter-spacing: 1px;
}

QLabel#HeaderTitle {
    color: #FFFFFF;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1px;
}

QLabel#SectionTag {
    color: #FFFFFF;
    font-size: 10px;
    font-weight: bold;
    letter-spacing: 1px;
}

QPushButton {
    background-color: #000000;
    color: #FFFFFF;
    border: 1px solid #444444;
    padding: 5px 10px;
    font-weight: bold;
    letter-spacing: 0.5px;
}

QPushButton:hover {
    background-color: #FFFFFF;
    color: #000000;
    border: 1px solid #FFFFFF;
}

QPushButton:pressed {
    background-color: #EAEAEA;
    color: #000000;
}

QPushButton:checked {
    background-color: #FFFFFF;
    color: #000000;
    border: 1px solid #FFFFFF;
}

QPushButton:disabled {
    color: #555555;
    border: 1px solid #1E1E1E;
    background-color: #050505;
}

QPushButton#PrimaryBtn {
    border: 1px solid #FFFFFF;
    padding: 6px 12px;
}

QPushButton#ModelRailItem {
    text-align: left;
    padding: 7px 10px;
    border: none;
    border-bottom: 1px solid #1C1C1C;
    background-color: #000000;
    color: #CCCCCC;
    font-weight: normal;
}

QPushButton#ModelRailItem:hover {
    background-color: #111111;
    color: #FFFFFF;
}

QPushButton#ModelRailItem:checked {
    background-color: #FFFFFF;
    color: #000000;
    font-weight: bold;
}

QPushButton#TabBtn {
    border: none;
    border-right: 1px solid #2A2A2A;
    border-bottom: 1px solid #2A2A2A;
    padding: 8px 14px;
    background-color: #0A0A0A;
    color: #888888;
}

QPushButton#TabBtn:hover {
    background-color: #141414;
    color: #FFFFFF;
}

QPushButton#TabBtn:checked {
    background-color: #FFFFFF;
    color: #000000;
    font-weight: bold;
}

QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #000000;
    color: #FFFFFF;
    border: 1px solid #333333;
    padding: 4px 6px;
    selection-background-color: #FFFFFF;
    selection-color: #000000;
}

QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {
    border: 1px solid #FFFFFF;
}

QComboBox::drop-down {
    border-left: 1px solid #333333;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #000000;
    color: #FFFFFF;
    border: 1px solid #FFFFFF;
    selection-background-color: #FFFFFF;
    selection-color: #000000;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #222222;
    border: 1px solid #333333;
}

QSlider::handle:horizontal {
    background: #FFFFFF;
    width: 10px;
    height: 12px;
    margin: -5px 0;
}

QTableWidget {
    background-color: #000000;
    alternate-background-color: #080808;
    color: #FFFFFF;
    gridline-color: #222222;
    border: 1px solid #2A2A2A;
}

QHeaderView::section {
    background-color: #0F0F0F;
    color: #888888;
    border: none;
    border-right: 1px solid #222222;
    border-bottom: 1px solid #2A2A2A;
    padding: 4px 6px;
    font-weight: bold;
}

QScrollBar:vertical {
    background: #000000;
    width: 8px;
    border-left: 1px solid #222222;
}

QScrollBar::handle:vertical {
    background: #555555;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background: #FFFFFF;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
