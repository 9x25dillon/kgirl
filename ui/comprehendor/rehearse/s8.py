import json
def scene():
    seen=[]; app_ptr.window.connect(lambda s: seen.append(s))
    yield 1.0; put('m',500,600); yield .5; put('m',560,620); yield until(lambda: find('box')); b.setProperty('since',40); yield 1.2; log('ignored it ->',b.property('mood'))
    r=lambda: (round(b.property('x')),round(b.property('y')),b.property('shapeKind'))
    yield 3; log('window it knows',seen[-1] if seen else None,'| it is at',r()); shot('1')
    first=seen[-1] if seen else 'none yet'; open('/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/say','w').write('open'); yield .6; log('switched',first,'->',seen[-1]); tr=[]
    for i in range(16): tr.append(r()[:2]); yield .4
    log('its path',tr); shot('2')
    n=len(seen); open('/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/say','w').write('title1'); yield 1.6; log('tab turned: told',seen[n:],'now at',r()); shot('3')
    log('anything private in what it was told?',any('private' in s for s in seen))
    q=r(); put('m',q[0],q[1]); yield .05; put('b',272,1); yield .05; put('b',272,0); yield .2; log('quick click on it ->',b.property('mood'))
    for i in range(12): q=r(); put('m',q[0],q[1]); yield .1
    put('b',272,1); yield .05; put('b',272,0); yield .8; log('rested on it, then clicked ->',b.property('mood')); yield 1
    yield type_('keep: hi\n'); yield 1.5
    mi=eng_mind; mi.came.emit('50','read','Shed notes\nThe shed key hangs behind the blue pot.\nThe tomatoes need water every second morning.',True); yield 1; sz=b.property('grownBig')
    f=find(text='feed it'); yield click(f); 
    for i in range(3): yield .35; shot(f'4-eat{i}')
    yield 3; log('fed',round(b.property('fed'),4),'size',round(sz,3),'->',round(b.property('grownBig'),3),'pieces',[x['kind'] for x in bits()],'note',table().property('note'))
    n=len(bits()); yield click(find('box')); yield type_('where is the shed key?\n'); yield until(lambda: len(bits())>n and not table().property('waiting'),30); log('asked ->',bits()[-1]['txt'])
    mi.came.emit('51','read','my password: hunter2hunter2',True); yield .8; yield click(find(text='feed it')); yield .5; log('secret ->',table().property('note'))
    # drag a tab onto its face
    mi.came.emit('52','read','Router notes\nThe spare router lives in the hall cupboard.',True); yield .8; n=len(bits()); t=find('tab',nth=n-1); yield drag([(t[0]+20,t[1]+10),(b.property('x')+30,b.property('y')-5)],22); yield .3; shot('5-dropped'); log('dropped on its face: pieces',n,'->',len(bits()))
    yield 2; put('m',1500,900); yield type_('\x1b\x1b\x1b'); yield 1; log('esc ->',b.property('mood')); yield 1
