"""Reconstruct the full public development table from the three archived score files."""
from pathlib import Path
import csv
import statistics
import time
from collections import defaultdict

start = time.monotonic()
root = Path(__file__).resolve().parents[2] / 'results/exhaustive'
out = root / 'full-ablation.csv'
def log(*args):
    print(f'[{time.monotonic()-start:.1f}s]', *args, flush=True)

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        yield from csv.DictReader(fp)

sources = ('aesop', 'korean', 'speechocean')
metrics = ('total','spearman','qwk','mae','spearman_points','qwk_points','mae_points','mse','pearson')
key = lambda r: tuple(r[k] for k in ('mode','family','construct','blocks'))
gold = {key(r):r for r in rows(root/'all-leaders.csv')}
assert len(gold)==66
verified=set()
count=0
with out.with_suffix('.tmp').open('w',newline='') as fp:
    for mode in ('raw','calibrated','nested'):
        log('Reading',mode)
        groups=defaultdict(dict)
        for i,r in enumerate(rows(root/mode/'corpus-metrics.csv'),1):
            assert r['mode']==mode and r['corpus'] not in groups[key(r)]
            groups[key(r)][r['corpus']]=r
            if i%30000==0:log(mode,i,'/ 91728 source rows')
        assert len(groups)==30576
        ranks=defaultdict(list)
        for (m,f,c,b),g in groups.items():
            assert set(g)==set(sources)
            a=dict(mode=m,family=f,construct=c,blocks=b)
            for k in ('alpha','cv_mse','slope','intercept'):
                assert len({v[k] for v in g.values()})==1
                a[k]=g['aesop'][k]
            for k in metrics:
                a[k]=statistics.mean(float(v[k]) for v in g.values())
            for source in sources:
                a[source+'_total']=g[source]['total']
            ranks[f,c].append(a)
        assert len(ranks)==21
        for fc,group in sorted(ranks.items()):
            assert len(group)==1456
            group.sort(key=lambda a:(-a['total'],a['blocks']))
            for i,a in enumerate(group):
                a['rank']=group[i-1]['rank'] if i and group[i-1]['total']==a['total'] else i+1
                a['gap_to_first']=group[0]['total']-a['total']
                if a['rank']==1:
                    expected=gold[key(a)]
                    for k,v in expected.items():
                        if k not in ('mode','family','construct','blocks'):
                            assert abs(float(a[k])-float(v))<1e-9,(k,v,a[k])
                    verified.add(key(a))
                if not count:
                    w=csv.DictWriter(fp,fieldnames=list(a))
                    w.writeheader()
                w.writerow(a)
                count+=1
        log(mode,count,'/ 91728 scored configurations')
assert count==91728 and verified==set(gold)
out.with_suffix('.tmp').replace(out)
log('Verified all 66 first places for 63 heads.',out)
