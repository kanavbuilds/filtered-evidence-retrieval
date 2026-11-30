"""Replay candidate-budget policies against fixed rankings and exact masks.

Only public IDs and existing SciFact evidence labels are inputs. Masks are
constructed interventions, not observed provenance or human eligibility labels.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

SELECTIVITIES = (.05, .10, .25, .50)
SEEDS = (11, 29, 47, 71, 101)
POLICIES = ('fixed10', 'fixed50', 'expected', 'backfill200', 'doubling200', 'exhaustive')
K = 10


def hash_values(qid, ids, seed):
    return np.array([int.from_bytes(hashlib.sha256(f'{seed}:{int(qid)}:{int(d)}'.encode()).digest()[:8], 'big')/2**64 for d in ids])


def make_mask(values, gold, p, mode):
    mask = values < p
    if mode == 'preserve_one':
        # A diagnostic intervention uses qrels to keep one witness available.
        # The retrieval policies never see qrels or which item was retained.
        candidates = np.flatnonzero(gold)
        mask[candidates[np.argmin(values[candidates])]] = True
    return mask


def select(ranking, mask, policy, p):
    n = len(ranking)
    eligible_positions = np.flatnonzero(mask[ranking])
    need = int(eligible_positions[K-1]+1) if len(eligible_positions) >= K else n
    if policy == 'fixed10':
        inspected = K
    elif policy == 'fixed50':
        inspected = 50
    elif policy == 'expected':
        # Exact actual selectivity is supplied, an advantageous baseline.
        inspected = min(n, math.ceil(K/(mask.sum()/n))) if mask.any() else n
    elif policy == 'backfill200':
        inspected = min(200, need)
    elif policy == 'doubling200':
        inspected = next((b for b in (10, 20, 40, 80, 160, 200) if b >= need), 200)
    elif policy == 'exhaustive':
        inspected = need
    else:
        raise ValueError(policy)
    selected = ranking[:inspected][mask[ranking[:inspected]]][:K]
    return selected, inspected


def row_metrics(selected, gold, mask, ranking):
    relevant = gold & mask
    denom = int(relevant.sum())
    hits = int(relevant[selected].sum())
    dcg = float((relevant[selected]/np.log2(np.arange(2, len(selected)+2))).sum())
    ideal = float((1/np.log2(np.arange(2, min(K, denom)+2))).sum())
    exact = ranking[mask[ranking]][:K]
    return {'available': denom > 0, 'eligible_gold': denom, 'hits': hits,
            'recall': hits/denom if denom else None,
            'ndcg': dcg/ideal if ideal else None,
            'filled': len(selected) == K, 'empty': len(selected) == 0,
            'no_hit_when_available': denom > 0 and hits == 0,
            'selected_count': len(selected),
            'exact_topk_recall': len(set(selected)&set(exact))/len(exact) if len(exact) else None}


def summarize(rows):
    valid = [r for r in rows if r['available']]
    mean = lambda field, rs: float(np.mean([r[field] for r in rs])) if rs else None
    return {'n': len(rows), 'available': len(valid),
            'availability_rate': len(valid)/len(rows),
            'recall_conditional': mean('recall', valid),
            'ndcg_conditional': mean('ndcg', valid),
            'fill_rate': mean('filled', rows), 'empty_rate': mean('empty', rows),
            'mean_inspected': mean('inspected', rows),
            'p95_inspected': float(np.quantile([r['inspected'] for r in rows], .95)),
            'no_hit_given_available': mean('no_hit_when_available', valid),
            'exact_topk_recall': mean('exact_topk_recall', rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rankings', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with np.load(a.rankings) as archive:
        x = {name: archive[name] for name in archive.files}
    groups = collections.defaultdict(list)
    rows = []
    for qi, qid in enumerate(x['query_ids']):
        gold = x['gold'][qi]
        for seed in SEEDS:
            values = hash_values(qid, x['doc_ids'], seed)
            for p in SELECTIVITIES:
                for mode in ('unforced', 'preserve_one'):
                    mask = make_mask(values, gold, p, mode)
                    for ranker in ('bm25', 'dense', 'rrf'):
                        ranking = x[ranker][qi]
                        for policy in POLICIES:
                            selected, inspected = select(ranking, mask, policy, p)
                            row = {'query_id': int(qid), 'seed': seed, 'p': p, 'mask': mode,
                                   'ranker': ranker, 'policy': policy, 'inspected': inspected,
                                   'returned_ids': x['doc_ids'][selected].tolist(),
                                   **row_metrics(selected, gold, mask, ranking)}
                            rows.append(row)
                            groups[(mode, p, ranker, policy)].append(row)
    with gzip.open(a.output/'per_query.jsonl.gz', 'wt') as f:
        for row in rows:
            f.write(json.dumps(row, separators=(',', ':'))+'\n')
    aggregate = [{'mask': key[0], 'p': key[1], 'ranker': key[2], 'policy': key[3], **summarize(rs)} for key, rs in groups.items()]
    # Bootstrap original claims; five masks per claim stay together.
    rng = np.random.default_rng(20261129)
    bootstrap = []
    for p in SELECTIVITIES:
        for ranker in ('bm25', 'dense', 'rrf'):
            base = groups[('preserve_one', p, ranker, 'fixed10')]
            other = groups[('preserve_one', p, ranker, 'backfill200')]
            a_by = collections.defaultdict(list)
            b_by = collections.defaultdict(list)
            for r in base:
                a_by[r['query_id']].append(r['recall'])
            for r in other:
                b_by[r['query_id']].append(r['recall'])
            delta = np.array([np.mean(b_by[q])-np.mean(a_by[q]) for q in sorted(a_by)])
            replicates = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(axis=1)
            bootstrap.append({'mask': 'preserve_one', 'p': p, 'ranker': ranker,
                              'contrast': 'backfill200 minus fixed10 conditional recall',
                              'mean': float(delta.mean()), 'ci95': np.quantile(replicates,[.025,.975]).tolist(),
                              'resampling_unit': 'original claim', 'replicates': 2000})
    unfiltered=[]
    for ranker in ('bm25','dense','rrf'):
        rs=[]
        for qi,qid in enumerate(x['query_ids']):
            ranking=x[ranker][qi]
            rs.append({'inspected':K,**row_metrics(ranking[:K],x['gold'][qi],np.ones(len(x['doc_ids']),bool),ranking)})
        unfiltered.append({'ranker':ranker,**summarize(rs)})
    results = {'schema_version': 1, 'queries': len(x['query_ids']), 'documents': len(x['doc_ids']),
               'evidence_pairs': int(x['gold'].sum()), 'k': K, 'mask_seeds': list(SEEDS),
               'rows': len(rows), 'distinct_query_mask_settings': len(x['query_ids'])*len(SEEDS)*len(SELECTIVITIES)*2,
               'rankings_sha256': hashlib.sha256(a.rankings.read_bytes()).hexdigest(),
               'unfiltered': unfiltered, 'aggregate': aggregate, 'bootstrap': bootstrap}
    (a.output/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'unfiltered':unfiltered},indent=2))


if __name__ == '__main__':
    main()
