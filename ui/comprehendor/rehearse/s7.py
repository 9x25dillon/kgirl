def scene():
    yield 1.0; put('m',500,600); yield .5; put('m',560,620)
    yield until(lambda: find('box')); yield .5; yield click(find('box')); yield 1
    yield type_('write one short sentence about rain\n'); yield until(lambda: bits() and not table().property('waiting')); yield .8
    t=find('tab'); yield drag([(t[0]+20,t[1]+10),(1900,620)],25); x=bits()[0]; log('dropped by the edge',round(x['gx']),x['scr'],repr(x['txt']))
    g=find('grip'); yield drag([(g[0]+60,g[1]+10),(2500,500)],25); yield .3; x=bits()[0]; log('carried to the other screen',round(x['gx']),x['scr'])
    table().heldChanged.connect(lambda: log('  held is now',table().property('held'))); log('held before',table().property('held')); shot('0')
    yield click((x['gx']+200,x['gy']+50,1,1)); log('held',table().property('held')); yield .3; f=find(text='say what to do with it')
    import wave,__main__; __main__.Ear.open=lambda s: s.wake(); ear=app_ear
    yield click(f); log('mic on',b.property('hearing')); shot('1')
    w=wave.open('/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/jfk.wav'); pcm=w.readframes(16000*4)+bytes(32000*2)
    ear.heard.connect(lambda w: log('heard',w))
    for i in range(0,len(pcm),3200): ear.take(pcm[i:i+3200]); yield .06
    yield until(lambda: table().property('waiting'),12); yield until(lambda: not table().property('waiting'),20); yield .3
    log('after',[(x['kind'],x['txt'][:120]) for x in bits()]); shot('2'); yield type_('\x1b\x1b'); yield 1
