import sys,os,time,json,subprocess
from PySide6.QtCore import QTimer,QPointF,QObject
import PySide6.QtQuick
T='/home/kill/fLOTENSUATION/ui/comprehendor/rehearse'; OUT=T+'/'+os.environ['SCENE']
KEYS={**dict(zip('qwertyuiop',range(16,26))),**dict(zip('asdfghjkl',range(30,39))),**dict(zip('zxcvbnm',range(44,51))),**dict(zip('1234567890',range(2,12))),' ':57,'\n':28,'-':12,'=':13,',':51,'.':52,'/':53,"'":40,'\x1b':1}
SH={'_':12,'*':9,'+':13,'%':6,':':39,'?':53,'~':41}
def start(app,eng,pointer):
    b=eng.rootObjects()[0]; t0=time.time(); h=subprocess.Popen([T+'/hand'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True); print('hand:',h.stdout.readline().strip(),flush=True)
    def put(c,a,z): h.stdin.write(f'{c} {a} {z}\n'); h.stdin.flush()
    log=lambda *a: print(round(time.time()-t0,1),*a,flush=True)
    table=lambda: b.property('desk_')
    wins=lambda: app.topLevelWindows()
    def walk(i):
        yield i
        for c in i.childItems(): yield from walk(c)
    def find(name=None,text=None,nth=0):
        o=[(w,i) for w in wins() for i in walk(w.contentItem()) if i.isVisible() and i.width()>0 and i.opacity()>0 and ((name and i.objectName()==name) or (text and i.metaObject().className().startswith('Word') and i.property('text')==text))]
        if len(o)<=nth: return None
        w,i=o[nth]; g=i.mapToScene(QPointF(0,0)); s=app.screens()[w.property('index') or 0].geometry(); return (g.x()+s.x(),g.y()+s.y(),i.width(),i.height(),i)
    def bits():
        from PySide6.QtCore import QMetaObject,Q_RETURN_ARG
        return json.loads(QMetaObject.invokeMethod(table(),'dump',Q_RETURN_ARG('QVariant')))
    def shot(n):
        for k,w in enumerate(wins()): w.grabWindow().save(f'{OUT}/{n}-s{k}.png')
    def type_(s):
        for c in s:
            if c in SH: put('k',42,1);put('k',SH[c],1);put('k',SH[c],0);put('k',42,0)
            else: put('k',KEYS[c.lower()],1);put('k',KEYS[c.lower()],0)
            yield .025
    def click(f,dx=None,dy=None):
        if not f: log('!! NOT FOUND'); return
        put('m',f[0]+(dx if dx is not None else f[2]/2),f[1]+(dy if dy is not None else f[3]/2)); yield .1
        put('b',272,1); yield .06; put('b',272,0); yield .35
    def drag(pts,steps=14):
        put('m',*pts[0]); yield .1; put('b',272,1); yield .08
        for p,q in zip(pts,pts[1:]):
            for i in range(1,steps+1): put('m',p[0]+(q[0]-p[0])*i/steps,p[1]+(q[1]-p[1])*i/steps); yield .02
        put('b',272,0); yield .4
    def until(f,limit=40):
        z=time.time()
        while not f():
            if time.time()-z>limit: log('!! WAITED TOO LONG'); return
            yield .1
    env=dict(T=T,app_ptr=pointer,walk_=walk,eng_mind=eng.rootContext().contextProperty('mind'),app_ear=eng.rootContext().contextProperty('ear'),b=b,put=put,log=log,table=table,find=find,bits=bits,shot=shot,type_=type_,click=click,drag=drag,until=until,wins=wins,app=app)
    exec(open(f"{T}/{os.environ['SCENE']}.py").read(),env); g=env["scene"](); st=[g]
    def tick():
        while st:
            try: r=next(st[-1])
            except StopIteration: st.pop(); continue
            except Exception as e:
                import traceback; traceback.print_exc(); app.exit(3); return
            if isinstance(r,(int,float)): QTimer.singleShot(int(r*1000),tick); return
            st.append(r)
        h.stdin.close(); app.quit()
    QTimer.singleShot(300,tick)
