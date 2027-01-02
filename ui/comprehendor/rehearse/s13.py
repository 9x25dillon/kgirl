def scene():
    me=lambda k: round(b.property('me').property(k),3)
    idle=lambda: not table().property('waiting')
    def say(s,lim=30):
        n=len(bits()); yield click(find('box')); yield type_(s+'\n'); yield until(lambda: len(bits())>n and idle(),lim); yield .3; log('YOU',s,'\n      IT',bits()[-1]['kind'],repr(bits()[-1]['txt'][:420]))
    yield 1.0; put('m',500,600); yield .5; put('m',560,620); yield until(lambda: find('box')); yield .4
    yield say('be a star'); yield say('yes'); yield 2; shot('3-star')
    for wish,k in (('sway like you are underwater','tilt'),('get bigger the more you have eaten','size')):
        yield say(wish); o=find(text='yes, become this'); log('offered',bool(o))
        if o:
            yield click(o); yield .5; z=[]
            for i in range(20): z.append(me(k)); yield .1
            log(k,'now moves between',min(z),max(z)); shot('4-'+k)
    yield say('what have you changed about yourself'); yield say('do you like me')
