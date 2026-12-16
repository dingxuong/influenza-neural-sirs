"""Compare a matched refit with its recorded scores and, optionally, attributions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from refit import HERE, TYPES, inputs, sha


def read(name):
    return pd.read_csv(HERE/'results'/(name+'.csv'),float_precision='round_trip')


def reference(meta):
    design, length, seed, cell = [meta[k] for k in ('design','length','seed','cell')]
    if design == 'grid' and seed == 0:
        return read('grid').query('cell == @cell'), f'g{cell:02d}'
    if design == 'grid' and cell != 1:
        sub = read('repeats').query('cell == @cell and seed == @seed')
        if len(sub) != 1:
            raise ValueError('No archived repeat for this combination.')
        return pd.DataFrame([dict(strain=t,E=sub.iloc[0][t+'_E'],C=sub.iloc[0][t+'_C'])
                             for t in TYPES]), None
    if design == 'reset':
        return read('windows305').query('L == @length and seed == @seed'), f'L{length}_s{seed}_E'
    if design == 'aligned':
        return read('four_week').query("group == 'aligned' and seed == @seed"), f'keep{seed}'
    label = f'short{length}_{seed}' if length < 4 else (f'cpu{seed}' if seed else 'g01')
    return read('windows309').query('L == @length and seed == @seed'), label


def check(path, records, keys, fields, tol):
    current = pd.read_csv(path,float_precision='round_trip').set_index(keys).sort_index()
    expected = records.set_index(keys).sort_index()
    if not current.index.equals(expected.index) or not len(current):
        raise ValueError('Unmatched rows in '+path.name)
    for field in fields:
        diff = np.abs(current[field]-expected[field]).max()
        print(field, len(current), 'rows, max absolute difference', diff)
        np.testing.assert_allclose(current[field], expected[field], atol=tol, rtol=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('environmental',type=Path)
    p.add_argument('calendar',type=Path)
    p.add_argument('--explanation',type=Path)
    p.add_argument('--tolerance',type=float, default=1e-9)
    args = p.parse_args()
    pair = [json.loads((d/'run.json').read_text()) for d in (args.environmental,args.calendar)]
    a,b = pair
    if (a['arm'],b['arm']) != ('E','C') or any(a[k]!=b[k] for k in
            ('seed','cell','length','design','x','y','calendar','epochs')):
        raise ValueError('Expected matched environmental and calendar fits.')
    x,y,cal,dates = inputs(args.inputs,a['design'],a['length'])
    if [sha(v) for v in (x,y,cal)] != [a[k] for k in ('x','y','calendar')]:
        raise ValueError('These data do not match the fitted inputs.')
    ref, tag = reference(a)
    ref = ref.set_index('strain').loc[list(TYPES)]
    for arm,d in zip('EC',(args.environmental,args.calendar)):
        with np.load(d/'fit.npz') as f:
            np.testing.assert_array_equal(dates,f['dates'])
            r2 = 1 - np.sum((y-f['fitted'])**2, axis=0)/np.sum((y-y.mean(0))**2,axis=0)
        print(arm, 'H1 H3 B',r2,'max absolute difference',abs(r2-ref[arm]).max())
        np.testing.assert_allclose(r2,ref[arm],rtol=0,atol=args.tolerance)
    if args.explanation and tag:
        data = read('grouped_detail')
        check(args.explanation/'grouped.csv', data[data.run==tag],
              ['strain','variable'],['share','rank'],args.tolerance)
        data = read('ale')
        if tag in set(data.run):
            check(args.explanation/'individual.csv', data[data.run==tag],
                  ['strain','feature'],['delta'],args.tolerance)
    elif args.explanation:
        raise ValueError('Attributions are not archived for this repeat.')


if __name__ == '__main__':
    main()
