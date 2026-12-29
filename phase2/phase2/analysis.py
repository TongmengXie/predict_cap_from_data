import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

from .discovery import MODES

DICTIONARY = Path(__file__).resolve().parents[1]/'metrics.json'


def table(path,rows):
    fields = json.loads(DICTIONARY.read_text())['fields']
    header = list(rows[0])
    if set(header)-fields.keys() or any(set(row)!=set(header) for row in rows):
        raise ValueError(f'unknown or missing fields {path}')
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'null' if v is None else v for k,v in row.items()})


def interval(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError('incomplete paired measurement')
    means = np.random.default_rng(87).choice(x,(10000,len(x))).mean(1)
    return dict(estimate=x.mean(),lower=np.percentile(means,2.5),upper=np.percentile(means,97.5))


def figure(path,curves):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="570">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#163249">']
    for i,name in enumerate(('neutral_accuracy','challenge_accuracy','hidden_balanced_accuracy',
                              'raw_balanced_accuracy','absolute_flip','aligned_flip')):
        x,y = 40+450*(i%2),30+180*(i//2)
        rows = [r for r in curves if r['metric']==name]
        lo,hi = min(r['lower'] for r in rows),max(r['upper'] for r in rows)
        def height(v):
            return y+115-72*(v-lo)/max(1e-10,hi-lo)
        svg.append(f'<text x="{x}" y="{y}">{name}</text>')
        points = []
        for j,r in enumerate(rows):
            u,v = x+30+100*j,height(r['estimate'])
            points.append(f'{u},{v}')
            svg.extend([f'<path d="M{u} {height(r["lower"])} V{height(r["upper"])}" stroke="#dc7d39" stroke-width="4"/>',
                        f'<text x="{u-24}" y="{height(r["upper"])-7}">{r["estimate"]:.4f}</text>',
                        f'<text x="{u-25}" y="{y+140}">epoch {4*j}</text>'])
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#147672" stroke-width="2"/>')
    path.write_text(''.join(svg)+'</g></svg>')


def report(root,verify,p):
    paths = {}
    for file in root.glob('*/run.json'):
        info = verify(file.parent)
        if info['kind']!='composite':
            continue
        if info['seed'] in paths:
            raise ValueError('duplicate world')
        paths[info['seed']] = file.parent
    if sorted(paths)!=list(range(400000,400010)):
        raise ValueError('need all ten development worlds')
    metrics,costs,validation,agreement,assignment = [],[],[],[],[]
    audits,errors,flips = [],{},[]
    expected = {(h,d,m) for h in (6,16) for d in (2,3) for m in MODES}
    expected.update((h,3,'oracle') for h in (6,16))
    for seed,path in sorted(paths.items()):
        base = dict(version=p['version'],split='development',learner=p['learner'],world=seed)
        with np.load(path/'history.npz') as f:
            a = f['audit']
            audits.append(a.mean(0))
            flips.extend(a[:,-1,4])
            train,reverse,replay = f['cost']
            for row in f['checks']:
                i,j,w,b,t,h,s,fd,passed = row
                validation.append(dict(**base,dataset=int(i),row=int(j),window=int(w),condition=int(b),
                                       endpoint=int(4*t),step=h,derivative=s,finite_difference=fd,passed=int(passed)))
            for w in range(3):
                for t in range(w+1,4):
                    for b in range(2):
                        s,r = [f[k][:,:,w,b,t].ravel() for k in ('S','R')]
                        keep = (abs(s)>=1e-6)&(abs(r)>=1e-6)
                        agreement.append(dict(**base,window=w,endpoint=t*4,condition=b,
                                              spearman=spearmanr(s,r).statistic,
                                              median_discrepancy=np.median(abs(s-r)),excluded=int((~keep).sum()),
                                              sign_agreement=np.mean(np.sign(s[keep])==np.sign(r[keep])) if keep.any() else None))
            early,late = f['S'][:,:,0,0,-1],f['S'][:,:,2,0,-1]
            costs.append(dict(**base,training_seconds=train,attribution_seconds=reverse,replay_seconds=replay,
                              replay_count=48*192,peak_kib=json.loads((path/'run.json').read_text())['peak_kib'],
                              early_late_rank=np.mean([spearmanr(x,y).statistic for x,y in zip(early,late)]),
                              early_late_absolute=np.mean(abs(early-late))))
        with np.load(path/'scores.npz') as f:
            if f['actual'].shape!=(64,3):
                raise ValueError('incomplete targets')
            actual = f['actual'].mean(1)
            costs[-1]['target_seconds'] = float(f['seconds'])
        records = json.loads((path/'forecasts.json').read_text())
        if len(records)!=len(expected) or {(r['h'],r['degree'],r['mode']) for r in records}!=expected:
            raise ValueError('missing or duplicate forecast')
        for r in records:
            h,d,m = r['h'],r['degree'],r['mode']
            profile = m in p['aggregation']
            key = dict(**base,histories=h,degree=d,aggregation=m if profile else None,
                       intervention='loss_weight' if profile else None,estimator='reverse' if profile else None,
                       window='1-4,5-8,9-12' if profile else None,endpoint=12,
                       feature_construction='group_probabilities' if profile else m,
                       search_strategy='kmeans-tree' if profile else 'exhaustive' if m=='outcome' else 'fixed',
                       calibration='ridge1',budget=4 if profile else (298 if d==3 else 78) if m=='outcome' else None)
            if profile:
                assignment.append(dict(**key,**{k:np.mean([fold[k] for fold in r['folds']])
                                               for k in ('balanced_accuracy','majority_accuracy')},
                                       stability=np.mean(r['stability'])))
            delta = 100*(np.array(r['predictions'])-actual)
            if delta.shape!=(64,) or not np.isfinite(delta).all():
                raise ValueError('invalid forecasts')
            for regime,res in zip(('familiar','shifted'),np.split(delta,2)):
                value = np.mean(abs(res))
                errors.setdefault((h,d,regime,m),[]).append(value)
                metrics.append(dict(**key,regime=regime,mae_pp=value,bias_pp=res.mean(),
                                    **{k:r[k] for k in ('calibration_seconds','diagnostic_seconds','inference_seconds')}))
    out = root/'summary'
    out.mkdir(exist_ok=True)
    for name,rows in [('worlds',metrics),('costs',costs),('validation',validation),
                      ('agreement',agreement),('assignment',assignment)]:
        table(out/(name+'.csv'),rows)
    curves = []
    a = np.array(audits)
    for j,name in enumerate(('neutral_accuracy','challenge_accuracy','hidden_balanced_accuracy',
                              'raw_balanced_accuracy','absolute_flip','aligned_flip')):
        for t in range(4):
            curves.append(dict(metric=name,endpoint=4*t,**interval(a[:,t,j])))
    table(out/'checkpoints.csv',curves)
    figure(out/'checkpoints.svg',curves)
    gains = []
    for (h,d,regime,m),values in errors.items():
        ref = errors[h,d,regime,'resolved']
        gains.append(dict(histories=h,degree=d,regime=regime,comparator=m,mae_pp=np.mean(values),
                          **interval(np.subtract(values,ref))))
    table(out/'gains.csv',gains)
    neutral = 100*(a[:,-1,0]-a[:,0,0]).mean()
    flip = np.median(flips)
    gate = neutral>=5 and flip>=.05
    primary = {v['comparator']:v for v in gains if (v['histories'],v['degree'],v['regime'])==(16,3,'shifted')}
    q = primary['summed']
    decision = gate and q['estimate']>=1 and q['lower']>0 and primary['permuted']['estimate']>0
    lines = ['# Does retaining training windows improve forecasts?','',
             'Development only, ten composite worlds. Compare predicted epoch-12 challenge accuracy '
             'from labelled rows using separate versus summed historical loss-weight derivatives. '
             'Each world fits its own models. Transfer across worlds remains untested.','',
             f'Neutral gain {neutral:.3f} percentage points. Median absolute flip {flip:.4f} logits. '
             f'Benchmark gate passed = {gate}. Practical timing criterion met = {decision}.','',
             'Shifted targets, 16 histories, products up to degree three. Gain is comparator '
             'mean absolute error minus resolved error in percentage points. Intervals resample worlds.','',
             '| Comparator | Error | Gain | 95% interval |','|---|---:|---:|---:|']
    for name,v in primary.items():
        lines.append(f"| {name} | {v['mae_pp']:.3f} | {v['estimate']:.3f} | [{v['lower']:.3f}, {v['upper']:.3f}] |")
    lines.extend(['','![Checkpoint means with paired world bootstrap intervals](checkpoints.svg)',
                  '','Flipping a component can change multiple interactions. The curve cannot establish a mechanism.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')
