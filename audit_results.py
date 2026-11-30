"""Independent replay audit. Does not import the evaluated policy code."""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).parent); a=ap.parse_args()
    with np.load(a.root/'rankings.npz') as archive:
        x={name:archive[name] for name in archive.files}
    totals=collections.defaultdict(list)
    qix={int(q):i for i,q in enumerate(x['query_ids'])}
    checks=0; rows=0; masks={}
    for name in ('bm25','dense','rrf'):
        for ranking in x[name]:
            assert sorted(ranking)==list(range(len(x['doc_ids'])))
            checks+=1
    with gzip.open(a.root/'per_query.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line); rows+=1; qi=qix[r['query_id']]
            key=(r['query_id'],r['seed'],r['p'],r['mask'])
            if key not in masks:
                vals=[int(hashlib.sha256(f"{r['seed']}:{r['query_id']}:{int(d)}".encode()).hexdigest()[:16],16)/2**64 for d in x['doc_ids']]
                allowed={i for i,v in enumerate(vals) if v<r['p']}
                relevant={i for i,g in enumerate(x['gold'][qi]) if g}
                if r['mask']=='preserve_one': allowed.add(min(relevant,key=lambda i:vals[i]))
                masks[key]=(allowed,relevant)
            allowed,relevant=masks[key]; eligible_relevant=allowed&relevant
            ranking=x[r['ranker']][qi].tolist()
            full=[i for i in ranking if i in allowed][:10]
            need=ranking.index(full[-1])+1 if len(full)==10 else len(ranking)
            wanted={'fixed10':10,'fixed50':50,'expected':math.ceil(10/(len(allowed)/len(ranking))),
                    'backfill200':min(200,need),'doubling200':next((b for b in [10,20,40,80,160,200] if b>=need),200),
                    'exhaustive':need}[r['policy']]
            assert wanted==r['inspected']; checks+=1
            selected=[i for i in ranking[:wanted] if i in allowed][:10]
            ids=[int(x['doc_ids'][i]) for i in selected]
            assert ids==r['returned_ids']; checks+=1
            assert all(i in allowed for i in selected); checks+=1
            hits=len(set(selected)&eligible_relevant)
            assert hits==r['hits']; checks+=1
            assert len(eligible_relevant)==r['eligible_gold']; checks+=1
            assert bool(eligible_relevant)==r['available']; checks+=1
            assert (len(selected)==10)==r['filled']; checks+=1
            if eligible_relevant:
                assert abs(hits/len(eligible_relevant)-r['recall'])<1e-12
                checks+=1
            if r['policy']=='exhaustive':
                assert selected==full; checks+=1
            totals[(r['mask'],r['p'],r['ranker'],r['policy'])].append(r)
    results=json.loads((a.root/'results.json').read_text())
    for g in results['aggregate']:
        rs=totals[(g['mask'],g['p'],g['ranker'],g['policy'])]
        valid=[r for r in rs if r['available']]
        assert g['n']==len(rs) and g['available']==len(valid); checks+=1
        for field,key,subset in [('recall_conditional','recall',valid),('fill_rate','filled',rs),('mean_inspected','inspected',rs)]:
            assert abs(g[field]-sum(r[key] for r in subset)/len(subset))<1e-10; checks+=1
    assert rows==135360 and len(masks)==7520
    out={'status':'passed','policy_rows':rows,'query_mask_settings':len(masks),
         'checks':checks,'independent_replay':True,
         'scope':'Input permutations; masks; candidate depth; output order/eligibility; gold intersection; aggregate recall/fill/cost. Same AI assistant authored both implementations; this is not independent human validation.'}
    (a.root/'audit.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__=='__main__': main()
