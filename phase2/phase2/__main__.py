import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'

import argparse
import hashlib
import json
import pickle
import resource
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark import benchmark
from .train import train,schedule,accuracy
from .history import collect
from .discovery import MODES, profiles,fit,predict,diagnostics,summary

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT/'protocol.json').read_text())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def revision():
    files = [ROOT/'protocol.json',ROOT/'uv.lock',ROOT.parent/'generator.py',ROOT.parent/'protocol.json',
             ROOT/'metrics.json',*sorted((ROOT/'phase2').glob('*.py'))]
    return {str(p.relative_to(ROOT.parent)):sha(p.read_bytes()) for p in files}


def save(path,value):
    path.write_text(json.dumps(value,allow_nan=False,indent=2,default=lambda v:v.tolist()))


def check(seed):
    if not 400000<=seed<=400009:
        raise PermissionError('Only development worlds are authorized for Phase 2')


def historical(seed,kind,data,roles):
    check(seed)
    cache = Path('runs')/f'{seed}.npz'
    if kind=='composite' and cache.exists():
        with np.load(cache) as f:
            values = dict(f)
        # Reconstruct the training and evaluation inputs before accepting a profile run.
        for i,x in enumerate(data['histories']):
            for r in range(3):
                j = 3*i+r
                plan = schedule(11,[seed,0,i,r])
                np.testing.assert_array_equal(plan[1],values['orders'][j])
                for t,params in enumerate(train(x,plan)[::16]):
                    for k,v in enumerate(params):
                        np.testing.assert_array_equal(v,values[f'weights{k}'][j,t])
                    for b,name in enumerate(('neutral','past')):
                        if accuracy(data[name],params)!=values['audit'][j,t,b]:
                            raise ValueError('historical sample mismatch')
        return values
    return collect(data,roles,seed)


def manifest(data):
    return {name:[sha(x.tobytes()) for x in (v if v.ndim==3 else [v])] for name,v in data.items()}


def forecast(args):
    seed,kind,out = args.world,args.kind,args.output
    check(seed)
    data,roles = benchmark(seed,kind)
    values = historical(seed,kind,data,roles)
    out.mkdir(parents=True,mode=0o700)
    np.savez(out/'history.npz',**values)
    audit = values['audit']
    scores = audit[:,-1,1].reshape(16,3).mean(1)
    sensitivities = values['S'][...,-1].reshape(16,3,64,3,2).mean(1)
    targets = np.concatenate((data['iid'],data['shift']))
    records,models = [],[]
    for h in P['histories']:
        x,y = data['histories'][:h],scores[:h]
        for degree in P['degree']:
            modes = list(MODES)
            if args.aggregation!='all':
                modes = [args.aggregation]
            if degree==3 and args.aggregation=='all':
                modes.append('oracle')
            for mode in modes:
                start = perf_counter()
                p = profiles(sensitivities[:h],mode) if mode in P['aggregation'] else None
                folds = [] if mode=='oracle' else diagnostics(x,y,mode,degree,p)
                diagnostic_seconds = perf_counter()-start
                start = perf_counter()
                if mode=='oracle':
                    model = fit(x,y,mode,degree,oracle=roles+[x.shape[-1]-1])
                else:
                    model = fit(x,y,mode,degree,p,stability=True)
                calibration_seconds = perf_counter()-start
                start = perf_counter()
                predictions = predict(model,targets)
                inference_seconds = perf_counter()-start
                if not np.isfinite(predictions).all():
                    raise ValueError('nonfinite forecasts')
                records.append(dict(h=h,degree=degree,mode=mode,folds=folds,predictions=predictions,
                                    summaries=summary(model,targets),historical_summaries=summary(model,x),
                                    calibration_seconds=calibration_seconds,inference_seconds=inference_seconds,
                                    diagnostic_seconds=diagnostic_seconds,
                                    **{k:model[k] for k in ('tuple','centroids','counts','stability') if k in model}))
                models.append(model)
    save(out/'forecasts.json',records)
    (out/'models.pkl').write_bytes(pickle.dumps(models))
    save(out/'run.json',dict(seed=seed,kind=kind,revision=revision(),protocol=P,manifest=manifest(data),
                            command=sys.argv,python=sys.version,threads=1,peak_kib=resource.getrusage(0).ru_maxrss))
    (out/'uv.lock').write_bytes((ROOT/'uv.lock').read_bytes())
    (out/'freeze.sha256').write_text(''.join(f'{sha(f.read_bytes())}  {f.name}\n' for f in sorted(out.iterdir())))


def verify(out):
    files = (out/'freeze.sha256').read_text().splitlines()
    if {line.split()[1] for line in files}!={'history.npz','models.pkl','run.json','forecasts.json','uv.lock'}:
        raise ValueError('incomplete freeze')
    for line in files:
        digest,name = line.split()
        if sha((out/name).read_bytes())!=digest:
            raise ValueError('seal mismatch')
    info = json.loads((out/'run.json').read_text())
    check(info['seed'])
    if info['revision']!=revision():
        raise ValueError('revision mismatch')
    return info


def score(out):
    info = verify(out)
    seed = info['seed']
    data,_ = benchmark(seed,info['kind'])
    if manifest(data)!=info['manifest']:
        raise ValueError('data mismatch')
    start = perf_counter()
    actual,orders,initial = [],[],[]
    for split,name in enumerate(('iid','shift'),1):
        for i,x in enumerate(data[name]):
            scores = []
            for r in range(3):
                plan = schedule(x.shape[1]-1,[seed,split,i,r])
                initial.append(np.concatenate([v.ravel() for v in plan[0]]))
                orders.append(plan[1])
                scores.append(accuracy(data['test'],train(x,plan)[-1]))
            actual.append(scores)
    with (out/'scores.npz').open('xb') as f:
        np.savez(f,actual=actual,initial=initial,orders=orders,seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['validate','forecast','score','report'])
    parser.add_argument('--world',type=int,default=400000)
    parser.add_argument('--kind',choices=['original','composite'],default='composite')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--root',type=Path,default=Path('runs'))
    parser.add_argument('--split',choices=['development'],default='development')
    for key in ('learner','estimator','windows','checkpoints','discovery','calibration'):
        val = str(P[key]).replace(' ','')
        parser.add_argument('--'+key,choices=[val],default=val)
    parser.add_argument('--aggregation',choices=['all',*P['aggregation']],default='all')
    args = parser.parse_args()
    if args.action=='validate':
        check(args.world)
        data,roles = benchmark(args.world,args.kind)
        values = historical(args.world,args.kind,data,roles)
        print('finite difference pass fraction',values['checks'][:,-1].mean(),'seconds',values['cost'])
    elif args.action=='forecast' and args.output:
        forecast(args)
    elif args.action=='score' and args.run:
        score(args.run)
    elif args.action=='report':
        from .analysis import report
        report(args.root,verify,P)
    else:
        parser.error('specify --output for forecast or --run for score')


if __name__=='__main__':
    main()
