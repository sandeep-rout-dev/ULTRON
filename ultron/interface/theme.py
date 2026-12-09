"""Colours and style: dark, with ULTRON's red."""
BG, PANEL, RAISED, LINE = "#0e0e11", "#16161a", "#1f1f25", "#2c2c34"
TEXT, MUTED, OFF = "#ececf0", "#a0a0ac", "#6b6b76"
RED, RED_DEEP = "#e5484d", "#b4232a"

STYLE = f"""
* {{ font-family: "Segoe UI"; font-size: 14px; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#page, QWidget#feed, QScrollArea {{ background: {BG}; border: none; }}
QWidget#side {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 20px; font-weight: 700; letter-spacing: 4px; color: {RED}; padding: 18px 16px 2px 14px; }}
QLabel#state {{ color: {MUTED}; font-size: 12px; padding: 0 16px 14px 16px; }}
QLabel#title {{ font-size: 22px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#warning {{ color: {RED}; font-weight: 600; }}
QLabel#value {{ font-size: 18px; font-weight: 600; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QLabel#me {{ background: {RED_DEEP}; border-radius: 12px; padding: 9px 13px; color: white; }}
QLabel#ultron {{ background: {RAISED}; border-radius: 12px; padding: 9px 13px; }}
QLabel#note {{ color: {MUTED}; font-size: 12px; padding: 0 4px; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:focus {{ border-color: {RED}; }}
QPushButton:disabled {{ color: {OFF}; }}
QPushButton#main {{ background: {RED_DEEP}; border-color: {RED_DEEP}; color: white; font-weight: 600; }}
QPushButton#main:hover {{ background: #c62f36; }}
QPushButton#main:disabled {{ background: {RAISED}; border-color: {LINE}; color: {OFF}; }}
QPushButton#nav {{ background: transparent; border: none; border-radius: 0; text-align: left; padding: 11px 16px; color: {MUTED}; }}
QPushButton#nav:hover, QPushButton#nav:focus {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#nav:checked {{ background: {RAISED}; color: {TEXT}; border-left: 3px solid {RED}; padding-left: 13px; }}
QPlainTextEdit, QLineEdit, QComboBox {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 8px 10px;
    selection-background-color: {RED_DEEP}; }}
QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus {{ border-color: {RED}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {LINE}; selection-background-color: {RED_DEEP}; }}
QListWidget, QTableWidget {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; gridline-color: {LINE}; outline: none; }}
QListWidget::item {{ padding: 10px; border-bottom: 1px solid {LINE}; }}
QListWidget::item:selected, QTableWidget::item:selected {{ background: #3a1719; color: {TEXT}; }}
QHeaderView::section {{ background: {RAISED}; color: {MUTED}; border: none; padding: 6px; }}
QProgressBar {{ background: {RAISED}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {RED}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {LINE}; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; }}
"""
