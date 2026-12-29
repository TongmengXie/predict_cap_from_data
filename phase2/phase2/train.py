from time import perf_counter
import numpy as np
from scipy.special import expit


def schedule(width, key):
    r = np.random.default_rng(key)
    def xavier(n, m):
        bound = np.sqrt(6/(n+m))
        return np.vstack((r.uniform(-bound, bound, (n,m)), np.zeros((1,m))))
    return (xavier(width,16), xavier(16,1)), np.array(
        [r.permutation(64) for _ in range(12)]).reshape(48,16)


def forward(data, params):
    a,b = params
    x = np.column_stack((data[:,:-1], np.ones(len(data))))
    h = np.tanh(x @ a)
    z = h @ b[:-1] + b[-1]
    return x,h,z,expit(z)-(data[:, -1:]+1)/2


def gradient(cache, b, weight=1):
    x,h,_,e = cache
    d = e * weight / len(x)
    return x.T @ ((1-h*h)*d*b[:-1].T), np.vstack((h.T@d,d.sum(0)))


def train(data, plan, weights=None):
    params, order = plan
    path = [params]
    for k, ids in enumerate(order):
        weight = 1 if weights is None else weights[k//16,ids,None]
        g = gradient(forward(data[ids],params),params[1],weight)
        params = tuple(v-.05*dv for v,dv in zip(params,g))
        path.append(params)
    return path


def utility(data, params):
    z = forward(data,params)[2][:,0]
    return (-np.logaddexp(0,-data[:,-1]*z)).mean()


def accuracy(data, params):
    return ((1+np.sign(data[:,-1]*forward(data,params)[2][:,0]))/2).mean()


def reverse(data, order, path, evaluation, stop, shared=False):
    """Reverse SGD using Hessian symmetry and the exact directional loss gradient."""
    a,b = path[stop]
    da,db = [-v for v in gradient(forward(evaluation,(a,b)),b)]
    result = np.zeros((1 if shared else 3,64))
    for k in reversed(range(stop)):
        ids = order[k]
        a,b = path[k]
        x,h,_,e = forward(data[ids],(a,b))
        slope = 1-h*h
        dh = slope*(x@da)
        dz = dh@b[:-1]+h@db[:-1]+db[-1]
        result[0 if shared else k//16,ids] -= .05*(e*dz)[:,0]/16
        prob = e+(data[ids,-1:]+1)/2
        de = prob*(1-prob)*dz
        hb = np.vstack((dh.T@e+h.T@de,de.sum(0)))
        ha = x.T@((slope*de-2*h*dh*e)*b[:-1].T+slope*e*db[:-1].T)
        da,db = da-.05*ha/16,db-.05*hb/16
    return result


def effects(data, plan, path, evaluations, elapsed):
    # Axes are row, exposure window, evaluation condition, checkpoint.
    start = perf_counter()
    s = np.zeros((64,3,2,4))
    r = np.zeros_like(s)
    for t in range(1,4):
        for j,ev in enumerate(evaluations):
            s[:,:,j,t] = reverse(data,plan[1],path,ev,t*16).T
    elapsed.append(perf_counter()-start)
    start = perf_counter()
    for w,i in np.ndindex(3,64):
        weights = np.ones((3,64))
        weights[w,i] = 0
        alt = train(data,plan,weights)
        for t in range(w+1,4):
            for j,ev in enumerate(evaluations):
                r[i,w,j,t] = utility(ev,path[16*t])-utility(ev,alt[16*t])
    elapsed.append(perf_counter()-start)
    return s,r
