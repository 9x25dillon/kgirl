def scene():
    yield 1.0; put('m',500,600); yield .5; put('m',560,620)
    yield until(lambda: b.property('mood')=='asking'); yield until(lambda: find('box')); yield .5
    yield click(find('box')); yield 1; yield type_('12*4 + 6\n'); yield until(lambda: find(text='scissors')); yield .8
    yield click(find(text='scissors')); f=find('blade'); yield drag([(f[0]+105,f[1]+2),(f[0]+107,f[1]+f[3]-3)])
    g=find('grip'); fr=find('front'); yield drag([(g[0]+60,g[1]+10),(fr[0]+90,fr[1]+30)],25); log('REJOINED',[(x['txt'],x['torn']) for x in bits()])
    yield click(find(text='scissors')); yield click(find('box'))
    for q in ('hello there','what is the atlas in kgirl','when i say tidy, fix the spelling and keep my tone','tidy i wil sea you tomorow','keep: blue wire is ground','how do i back up a folder','write a python function that counts words'):
        n=len(bits()); yield type_(q); yield .7; log('typed',q,'| sees',b.property('now').toVariant()['label']); yield type_('\n'); yield until(lambda: len(bits())>n and not table().property('waiting'),30); yield .3
        x=bits()[-1]; log('  ->',x['kind'],repr(x['txt'][:260])); yield 1.1; shot('k-'+x['kind'])
    f=find('tab',nth=4)
    if f: yield drag([(f[0]+20,f[1]+10),(400,700)],25); 
    if len(app.screens())>1:
        g=find('grip'); yield drag([(g[0]+60,g[1]+10),(1910,500)],25); g=find('grip'); log('near the edge',g and g[:2])
    log('torn',[(x['kind'],round(x['gx']),round(x['gy']),x['scr']) for x in bits() if x['torn']])
    # speaking over the desk, to one held piece
    import wave,__main__; __main__.Ear.open=lambda s: s.wake(); ear=app_ear
    t=next(x for x in bits() if x['torn']); b.setProperty('mood','typing'); table().setProperty('held',t['pid']); yield .4
    yield click(find(text='say what to do with it')); log('mic on',b.property('hearing'))
    w=wave.open('/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/jfk.wav'); pcm=w.readframes(16000*4)+bytes(32000*2)
    for i in range(0,len(pcm),3200): ear.take(pcm[i:i+3200]); yield .05
    yield until(lambda: table().property('waiting'),12); yield until(lambda: not table().property('waiting'),20); yield .3
    log('spoken to the piece ->',[(x['kind'],x['txt'][:90]) for x in bits() if x['pid']==t['pid']], len(bits())); shot('z-spoken')
