def scene():
    import time
    from PySide6.QtCore import QTimer
    gap=[0,time.time()]; q=QTimer(app)
    def tk(): n=time.time(); gap[0]=max(gap[0],n-gap[1]); gap[1]=n
    q.timeout.connect(tk); q.start(10)
    idle=lambda: not table().property('waiting')
    def say(s,lim=30):
        n=len(bits()); gap[0]=0; yield click(find('box')); yield type_(s+'\n'); yield until(lambda: len(bits())>n and idle(),lim); yield .3; log('YOU',s,'| longest freeze %.2fs'%gap[0],'\n      IT',bits()[-1]['kind'],repr(bits()[-1]['txt'][:600]))
    yield 1.0; put('m',500,600); yield .5; put('m',560,620); yield until(lambda: find('box')); b.setProperty('since',40); yield 3.5
    for i in range(12): put('m',round(b.property('x')),round(b.property('y')-6)); yield .08
    put('b',272,1); yield .05; put('b',272,0); yield 3; log('mood',b.property('mood')); shot('0')
    for s in ('why did you do that?','nexus status','be a star','yes','write a python function that doubles a number'): yield say(s,60)
    shot('1')
