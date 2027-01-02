
P=lambda: [(x['pid'],x['kind'],x['txt'],x['torn']) for x in bits()]
def scene():
    import shutil; shutil.copy(T+'/page.txt','/tmp/second-page.txt')
    yield 1.0; put('m',500,600); yield .5; put('m',560,620)
    yield until(lambda: b.property('mood')=='asking'); yield 2.2
    yield click(find('box')); yield 1
    yield type_('write a short thank you note to sam\n'); yield until(lambda: bits() and not table().property('waiting')); yield .6
    log(P()); shot('1-note'); before=P()
    yield click(find(text='scissors')); f=find('front'); ry=f[1]+15
    # a hand-drawn square round some words on the second line
    x0,x1,y0,y1=f[0]+60,f[0]+230,ry+50,ry+74
    yield drag([(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0+2)],8)
    log('square ->',P(),'held',table().property('held')); shot('2-lifted')
    yield click(find('box')); yield type_('make this all capital letters\n'); yield until(lambda: not table().property('waiting')); yield .4
    log('told it ->',P()); shot('3-changed')
    yield type_('put it at the end\n'); yield .5; log('placed ->',P())
    for i in range(3): yield type_('undo\n'); yield .25
    log('three undos -> same as before?',P()==before)
    yield type_('/tmp/second-page.txt\n'); yield .7; log('page ->',P()[-1]); shot('4-page')
    if not table().property('scissors'): yield click(find(text='scissors'))
    f=find('front'); yield drag([(f[0]-5,f[1]+60),(f[0]+f[2]+5,f[1]+62)]); log('cut across ->',P()[-2:]); shot('5-halves')
    yield click(find(text='scissors')); t=find('tab',nth=0); yield drag([(t[0]+20,t[1]+10),(t[0]-300,t[1]+260)],25); log('tab torn ->',[(x['pid'],x['torn'],round(x['gx']),round(x['gy'])) for x in bits()]); shot('6-torn')
    yield type_('\x1b'); yield .2; yield type_('\x1b'); yield 1.2; log('mood',b.property('mood'))
