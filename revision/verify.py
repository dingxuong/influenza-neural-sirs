"""Numerical cross-checks from derived fit summaries. No training or network access."""
import csv
from pathlib import Path
from statistics import mean
from collections import Counter
from math import isclose
def rows(f):
 with (Path(__file__).resolve().parent/'results'/(f+'.csv')).open(encoding='utf-8-sig') as inp:
  return list(csv.DictReader(inp))
def gain(e,c):
 return 100*(e-c)/c
def pct(lst,e='E',c='C'):
 return gain(mean(float(z[e]) for z in lst),mean(float(z[c]) for z in lst))
types=['H1','H3','B']
for z in rows('table2'):
 e,c=[mean(float(z[a+str(n)]) for n in range(3)) for a in ['E','C']]
 assert isclose(gain(e,c),float(z['pct']))
 print('Table 2',z['strain'],'difference %.4f, relative %.1f%%'%(e-c,gain(e,c)))
g=rows('grid')
assert len(g)==len(set((z['strain'],z['d_days'],z['w_days'],z['rho']) for z in g))==189
for z in g:
 e,c=map(float,(z['E'],z['C']))
 assert e>c>0 and isclose(gain(e,c),float(z['pct'])) and isclose(e-c,float(z['gap']))
for metric in ['pct','gap']:
 cnt=Counter()
 for i in range(1,64):
  q=[z for z in g if int(z['cell'])==i]
  assert sorted(z['strain'] for z in q)==sorted(types)
  cnt[max(q,key=lambda z:float(z[metric]))['strain']]+=1
 print('Settings led by type',metric,dict(cnt))
for i in range(1,5):
 data=[z for z in rows('repeats') if int(z['cell'])==i]
 assert len(data)==3
 print('Table S21',data[0]['d_days'],data[0]['w_days'],data[0]['rho'],[(s,round(pct(data,s+'_E',s+'_C'),2)) for s in types])
for pop in ['windows305','windows309']:
 for s in types:
  data=[z for z in rows(pop) if z['strain']==s]
  print(pop,s,'positive pairs',sum(float(z['E'])>float(z['C']) for z in data),'of',len(data))
for group in ['original309','crop309','aligned','reset']:
 data=[z for z in rows('four_week') if z['group']==group and z['strain']=='B']
 assert len(data)==5
 print('Four weeks, B',group,'%.2f%%'%pct(data))
for s in types:
 data=[z for z in rows('grouped_detail') if z['strain']==s and z['variable']=='UV_Index' and z['run'].startswith('formal')]
 assert len(data)==3
 print(s,'UV mean share %.2f%%'%(100*mean(float(z['share']) for z in data)))
a=rows('original_pairs')
assert len(a)==126
print('H3: both ALE differences negative',sum(z['strain']=='H3' and float(z['ale1'])<0 and float(z['ale2'])<0 for z in a))
print('B: negative temperature, positive ozone',sum(z['strain']=='B' and float(z['ale1'])<0 and float(z['ale2'])>0 for z in a))

# Cross-check the grouped attribution table and the lag-specific direction counts.
from collections import defaultdict
from statistics import median

groups = defaultdict(dict)
for z in rows('grouped_detail'):
    groups[z['strain'], z['variable']][z['run']] = z
assert len(groups) == 21
for z in rows('grouped_summary'):
    fits = groups[z['strain'], z['variable']]
    ranks = [int(float(fits['formal'+str(i)]['rank'])) for i in range(3)]
    assert ranks == list(map(int, z['formal_ranks'].split('/')))
    for prefix, key, expected in [('g', 'grid_top3', 63), ('L', 'window_top3', 20),
                                  ('keep', 'keep_top3', 5), ('short', 'short_top3', 10)]:
        subset = [v for name, v in fits.items() if name.startswith(prefix)]
        assert len(subset) == expected
        assert sum(float(v['rank']) <= 3 for v in subset) == int(z[key])
for prefix in ('g', 'L'):
    counts = Counter()
    for name in groups['H1', 'UV_Index']:
        if name.startswith(prefix):
            winner = max(types, key=lambda s: float(groups[s, 'UV_Index'][name]['share']))
            counts[winner] += 1
    print('Largest UV share', 'grid' if prefix == 'g' else 'window', [counts[s] for s in types])

deltas = defaultdict(dict)
for z in rows('ale'):
    deltas[z['strain'], z['feature']][z['run']] = float(z['delta'])
for z in rows('single_direction'):
    fits = deltas[z['strain'], z['feature']]
    direction = 1 if median(fits['formal'+str(i)] for i in range(3)) > 0 else -1
    assert z['direction'] == ('+' if direction > 0 else '-')
    for prefix, key, n in [('formal', 'formal3', 3), ('g', 'grid63', 63),
                           ('L', 'reset', int(z['eligible'])), ('keep', 'aligned5', 5)]:
        subset = [v for name, v in fits.items() if name.startswith(prefix)]
        assert len(subset) == n
        assert sum(v*direction > 0 for v in subset) == int(z[key])
assert len(rows('single_direction')) == 84
assert {k for k in deltas if int(k[1].split('_L')[-1]) <= 4} == {(r['strain'], r['feature']) for r in rows('single_direction')}
print('Grouped ranks and counts checked for 21 type-variable combinations.')
print('ALE direction counts checked for 84 type-variable-lag combinations.')
