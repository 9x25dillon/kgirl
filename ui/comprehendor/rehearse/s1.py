def scene():
    yield 1.0
    yield click((200,700,1,1)); yield type_('abc'); log('typed abc before it asks')
    put('m',500,600); yield .5; put('m',560,620)
    yield until(lambda: b.property('mood')=='asking'); yield 2.2
    yield type_('def'); yield .2; log('typed def while it asks; its window active?',[w.isActive() for w in wins()]); shot('1-asking')
    yield click(find('box')); log('after clicking the line: mood',b.property('mood'),'active',[w.isActive() for w in wins()])
    yield 1.2; shot('2-open'); yield type_('12*4 + 6'); yield .8; log('sees',b.property('now').toVariant() if hasattr(b.property('now'),'toVariant') else b.property('now')); shot('3-sum-typing'); yield type_('\n'); yield 1.2; log(bits()); shot('4-sum')
    yield click(find(text='scissors')); f=find('blade'); log('blade',f and f[:4])
    if f: yield drag([(f[0]+30+75,f[1]+2),(f[0]+30+77,f[1]+f[3]-3)])
    log('cut:',[(x['txt'],x['torn']) for x in bits()]); yield .5; shot('5-cut')
    g=find('grip'); fr=find('front')
    log('grip',g and g[:4],'front',fr and fr[:4],'being y',b.property('y'),b.property('x'),b.property('deskWide'))
    if g and fr: yield drag([(g[0]+60,g[1]+10),(fr[0]+90,fr[1]+30)],25)
    log('joined:',[(x['txt'],x['torn'],x['gx'],x['gy']) for x in bits()]); yield .4; shot('6-joined')
    yield click(find(text='scissors')); 
    yield click((200,850,1,1)); yield type_('ghi'); yield .3; log('typed ghi back in the other window')
    log('mic on?',b.property('hearing'))
    yield click(find('box')); yield type_('goodbye?'); yield .2; log('box has', find('line')[4].property('text'))
    yield type_('\x1b'); yield .5; log('esc ->',b.property('mood')); yield 1
