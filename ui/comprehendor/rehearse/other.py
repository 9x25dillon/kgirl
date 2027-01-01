import sys
from PySide6.QtWidgets import *
from PySide6.QtCore import QTimer
a=QApplication([]); w=QTextEdit(); w.showMaximized(); p=['']; 
def t():
    s=w.toPlainText()
    if s!=p[0]: p[0]=s; print('OTHER got:',repr(s),flush=True)
q=QTimer(); q.timeout.connect(t); q.start(100); a.focusWindowChanged.connect(lambda f: print('OTHER focus',bool(f),flush=True)); a.exec()
