import sys,os
from PySide6.QtWidgets import *
from PySide6.QtCore import QTimer
a=QApplication([]); a.setDesktopFileName('konsole' ); W=[]
for i in range(2):
    w=QTextEdit(); w.setWindowTitle(f'window {i} private title'); w.resize(700+300*i,500+250*i); W.append(w)
W[0].show()
def t():
    p='/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/say'
    if os.path.exists(p):
        s=open(p).read(); os.unlink(p)
        if s=='open': W[1].show()
        if s.startswith('title'): W[int(s[5])].setWindowTitle('a new private title')
q=QTimer(); q.timeout.connect(t); q.start(60)
for i,w in enumerate(W): w.selectionChanged.connect(lambda: None); w.viewport().installEventFilter(w)
class F(__import__('PySide6.QtCore').QtCore.QObject):
    def eventFilter(s,o,e):
        if e.type()==e.Type.MouseButtonPress: print('UNDER got a click',flush=True)
        return False
f=F(); [w.viewport().installEventFilter(f) for w in W]
a.exec()
