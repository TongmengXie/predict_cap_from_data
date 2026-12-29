from time import perf_counter
import numpy as np
from .train import schedule, train, effects, reverse, utility
from .benchmark import audit


def validate(x,plan,path,evs,s,key):
    rng = np.random.default_rng(key)
    checks = []
    for t in range(4):
        for j,ev in enumerate(evs):
            shared = reverse(x,plan[1],path,ev,16*t,True)
            np.testing.assert_allclose(shared[0],s[:,:,j,t].sum(1),atol=1e-13)
            if s[:,t:,j,t].any():
                raise ValueError('future exposure')
    for w in range(3):
        for i in rng.choice(64,8,replace=False):
            for h in (.001,.0001):
                d = np.zeros((3,64))
                d[w,i] = h
                plus,minus = (train(x,plan,1+sign*d) for sign in (1,-1))
                for t in range(1,4):
                    for j,ev in enumerate(evs):
                        fd = (utility(ev,plus[t*16])-utility(ev,minus[t*16]))/(2*h)
                        ref = s[i,w,j,t]
                        checks.append([i,w,j,t,h,ref,fd,abs(ref-fd)<=1e-6+.001*abs(ref)])
    return checks


def collect(data,indices,seed):
    paths,orders,observations,derivatives,replays,checks = [],[],[],[],[],[]
    cost = np.zeros(3)
    evs = data['past'],data['neutral']
    for i,x in enumerate(data['histories']):
        for rep in range(3):
            key = [seed,0,i,rep]
            start = perf_counter()
            plan = schedule(x.shape[1]-1,key)
            path = train(x,plan)
            cost[0] += perf_counter()-start
            paths.append(path[::16])
            orders.append(plan[1])
            observations.append([audit(data,indices,p) for p in path[::16]])
            elapsed = []
            s,r = effects(x,plan,path,evs,elapsed)
            cost[1:] += elapsed
            derivatives.append(s)
            replays.append(r)
            if i<2 and rep==0 and seed<500000:
                checks.extend([[i,*v] for v in validate(x,plan,path,evs,s,key+[87])])
    checks = np.array(checks).reshape(-1,9)
    if len(checks) and checks[(checks[:,5]==.0001)&(checks[:,2]<checks[:,4]),-1].mean()<.99:
        raise ValueError('finite differences failed')
    return dict(S=np.array(derivatives),R=np.array(replays),audit=np.array(observations),
                checks=checks,cost=cost,orders=orders,
                structural_zero=np.arange(3)[:,None]>=np.arange(4),
                **{f'weights{k}':np.array([[v[k] for v in path] for path in paths]) for k in (0,1)})
