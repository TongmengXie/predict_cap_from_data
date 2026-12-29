"""Deployment requires only a fitted dictionary and signed labelled rows."""
from itertools import combinations
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeClassifier

MODES = ('resolved','summed','permuted','shuffled','mean','outcome','maxima')


def products(x,degree):
    tuples = [p for d in range(1,degree+1) for p in combinations(range(x.shape[-1]),d)]
    return np.stack([x[...,p].prod(-1) for p in tuples],axis=-1),tuples


def profiles(s,mode):
    rng = np.random.default_rng(87)
    if mode=='summed':
        return s.sum(2)
    if mode=='permuted':
        s = np.array([[row[rng.permutation(3)] for row in dataset] for dataset in s])
    if mode=='shuffled':
        s = np.array([rng.permutation(dataset) for dataset in s])
    return s.reshape(len(s),64,-1)


def cluster(p):
    flat = p.reshape(-1,p.shape[-1])
    scale = StandardScaler().fit(flat)
    model = KMeans(4,n_init=20,random_state=87).fit(scale.transform(flat))
    if len(set(model.labels_))!=4:
        raise ValueError('empty group')
    return scale,model


def summary(model,x):
    if 'tree' in model:
        z,_ = products(x,model['degree'])
        return model['tree'].predict_proba(z.reshape(-1,z.shape[-1])).reshape(len(x),64,4).mean(1)[:,:3]
    if 'tuple' in model:
        return x[...,model['tuple']].prod(-1).mean(1)[:,None]
    if model['mode']=='maxima':
        cols = []
        for d in range(1,model['degree']):
            matches = [(x[...,p].prod(-1)==x[...,-1]).mean(1)
                       for p in combinations(range(x.shape[-1]-1),d)]
            cols.append(np.max(matches,axis=0))
        return np.stack(cols,1)
    return np.zeros((len(x),1))


def fit(x,y,mode,degree,p=None,oracle=None,stability=False):
    m = dict(mode=mode,degree=degree)
    if p is not None:
        scale,k = cluster(p)
        z,_ = products(x,degree)
        tree = DecisionTreeClassifier(max_depth=4,min_samples_leaf=8,random_state=87)
        tree.fit(z.reshape(-1,z.shape[-1]),k.labels_)
        m.update(tree=tree,scale=scale,k=k,centroids=scale.inverse_transform(k.cluster_centers_),
                 counts=np.bincount(k.labels_,minlength=4))
        if stability:
            rng = np.random.default_rng(87)
            labels = []
            for _ in range(10):
                a,b = cluster(p[rng.integers(len(p),size=len(p))])
                labels.append(adjusted_rand_score(k.labels_,b.predict(a.transform(p.reshape(-1,p.shape[-1])))))
            m['stability'] = labels
    elif mode=='outcome':
        z,tuples = products(x,degree)
        v = z.mean(1)
        v -= v.mean(0)
        norm = np.linalg.norm(v,axis=0)*np.linalg.norm(y-y.mean())
        m['tuple'] = tuples[np.argmax(abs((y-y.mean())@v)/np.where(norm==0,1,norm))]
    elif mode=='oracle':
        m['tuple'] = tuple(oracle)
    z = summary(m,x)
    m['standard'] = StandardScaler().fit(z)
    m['ridge'] = Ridge(alpha=1).fit(m['standard'].transform(z),y)
    return m


def predict(m,x):
    return m['ridge'].predict(m['standard'].transform(summary(m,x))).clip(0,1)


def diagnostics(x,y,mode,degree,p):
    records = []
    for i in range(len(x)):
        keep = np.arange(len(x))!=i
        m = fit(x[keep],y[keep],mode,degree,None if p is None else p[keep])
        record = dict(dataset=i,forecast=float(predict(m,x[i:i+1])[0]),actual=float(y[i]))
        if p is not None:
            labels = m['k'].predict(m['scale'].transform(p[i]))
            pred = m['tree'].predict(products(x[i],degree)[0])
            represented = np.unique(labels)
            record.update(balanced_accuracy=float(np.mean([(pred[labels==c]==c).mean() for c in represented])),
                          majority_accuracy=float(int(m['counts'].argmax() in represented)/len(represented)),
                          absent=sorted(set(range(4))-set(labels)))
        records.append(record)
    return records
