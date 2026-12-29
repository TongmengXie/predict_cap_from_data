import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from .train import accuracy, forward
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from generator import generate, rows, stream
sys.path.pop(0)


def benchmark(seed, kind):
    data, truth = generate(seed, kind)
    data['histories'] = data['histories'][:16]
    order = stream(seed, kind, 'roles').permutation(10+int(kind=='composite'))
    for i,name in enumerate(('neutral','probe_fit','probe_test')):
        rng = np.random.default_rng([seed,len(order),100+i])
        data[name] = rows(rng,order,1024,.5,True)[0]
        # Legacy challenge forces z wrong. Replace it with an independent sign.
        data[name][:,truth['program'][0]] = rng.choice([-1,1],1024)
    return data,truth['program'][:-1]


def audit(data, indices, params):
    fit,test = data['probe_fit'],data['probe_test']
    def probe(x,y):
        scale = StandardScaler().fit(x)
        model = LogisticRegression(C=1,max_iter=500).fit(scale.transform(x),fit[:,indices].prod(1))
        return balanced_accuracy_score(test[:,indices].prod(1),model.predict(scale.transform(y)))
    hidden = probe(forward(fit,params)[1],forward(test,params)[1])
    raw = probe(fit[:,:-1],test[:,:-1])
    delta = []
    for i in indices:
        alt = test.copy()
        alt[:,i] *= -1
        delta.append((forward(test,params)[2]-forward(alt,params)[2])[:,0])
    return [accuracy(data['neutral'],params),accuracy(data['past'],params),hidden,raw,
            np.abs(delta).mean(),(np.array(delta)*test[:,indices].prod(1)).mean()]
