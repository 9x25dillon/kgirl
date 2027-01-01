def scene():
    import subprocess,time,os
    r=lambda: (round(b.property('x')),round(b.property('y')))
    yield 1.0; put('m',500,600); yield .5; put('m',560,620); yield until(lambda: find('box')); b.setProperty('since',40); yield 3; log('mood',b.property('mood'),r())
    c=time.process_time(); z=time.time(); yield 6; log('processor while roaming: %.0f%% of one core'%(100*(time.process_time()-c)/(time.time()-z)))
    open('/home/kill/fLOTENSUATION/ui/comprehendor/rehearse/say','w').write('open'); yield .5
    put('m',2700,500); yield .1; tr=[]
    for i in range(14): put('m',2700+i%2,500); tr.append(r()); yield .5
    log('you went to the other screen; no window there. path',tr[::2]); shot('1')
    p=subprocess.Popen(['/home/kill/fLOTENSUATION/ui/comprehendor/second/second.py']); z=time.time()
    yield until(lambda: b.property('mood')=='typing',8); log('opened again ->',b.property('mood'),'second copy ended with',p.poll()); yield 1.5; log('second copy',p.poll(),'line there',bool(find('box')),r()); shot('2')
    d=os.environ['SECOND_DATA_DIR']; log([(f,oct(os.stat(d+'/'+f).st_mode)[-3:]) for f in sorted(os.listdir(d))])
