CODE="import random\ndef count(words):\n    total = 0\n    for w in words:\n        total += len(w)\n    return total\nnames = ['ada', 'grace', 'lin']\nwhile len(names) < 5:\n    names.append('new')\nif count(names) > 3:\n    print('letters', count(names))\nprint('done')"
def scene():
    yield 1.0; put('m',500,600); yield .5; put('m',560,620)
    yield until(lambda: b.property('mood')=='asking'); yield until(lambda: find('box')); yield .5
    yield click(find('box')); yield 1
    from PySide6.QtCore import QMetaObject,Q_ARG
    tb=table(); cam=eng_mind; cam.came.emit('99','code',CODE,True)
    for k in range(6): yield .5; shot(f'a{k}')
    yield 2.5; shot('b-lit'); log('verdict',tb.property('note'))
    import time; z=[0]; f=lambda:z.__setitem__(0,z[0]+1); b.tChanged.connect(f); t0=time.time()
    yield click(find(text='run it')); yield 1.5; log('frames/s while lit',round(z[0]/(time.time()-t0)))
    yield until(lambda: 'ran' in tb.property('note') or 'Line' in tb.property('note'),15); yield .35; shot('c-rising'); yield 2; log('note',tb.property('note')); shot('d-ran')
    yield click(find(text='scissors')); f=find('front'); k=find('blade'); y0=k[1]+8+15+ (f[3]-30-12*17.0) ; 
    tx=[i for i in walk_(f[4]) if i.metaObject().className().startswith('QQuickTextEdit') and CODE[:9] in (i.property('text') or '')][0]
    from PySide6.QtCore import QPointF
    g=tx.mapToScene(QPointF(0,0)); h=tx.property('implicitHeight')/12
    # draw a square round the first two lines inside the function's loop: lines 4 and 5
    y0,y1=g.y()+h*3+2,g.y()+h*5-2; x0,x1=g.x()-6,g.x()+330
    yield drag([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0+2)],8); 
    for k in range(5): shot(f'e{k}'); yield .5
    yield 3; log('after cutting the loop:',tb.property('note')); log(bits()[0]['txt']); 
    yield click(find(text='undo')); yield .6
    tx=[i for i in walk_(find('front')[4]) if i.metaObject().className().startswith('QQuickTextEdit') and CODE[:9] in (i.property('text') or '')][0]
    g=tx.mapToScene(QPointF(0,0)); y0,y1=g.y()+h*1+2,g.y()+h*6-2; log('undone',bits()[0]['txt']==CODE)
    yield drag([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0+2)],8)
    for k in range(5): yield .5; shot(f'f{k}')
    yield 2.5; log('after cutting the function:',tb.property('note'),'thread',tb.property('thread').toVariant() if tb.property('thread') else None); shot('g-grey')
    yield click(find(text='scissors')); gr=find('grip'); fr=find('front'); yield drag([(gr[0]+60,gr[1]+10),(fr[0]+90,fr[1]+30)],25); log('dropped back, same as before?',bits()[0]['txt']==CODE,len(bits())); yield 1; shot('h-whole')
