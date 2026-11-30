"""Build exact, fixed-order lexical/dense/fused rankings for public SciFact.

No labels participate in ranking. The model/data are loaded locally; inference
blocks network access. The derived rank cache contains public IDs, not text.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import socket
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def block_network(*args, **kwargs):
    raise RuntimeError('Network disabled during evaluation')


socket.socket.connect = block_network


def tokens(s):
    return re.findall(r'\b\w+\b', s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261129)
    torch.set_num_threads(4)
    docs = sorted(map(json.loads, (a.data/'corpus.jsonl').read_text().splitlines()), key=lambda x: x['doc_id'])
    claims = sorted(map(json.loads, (a.data/'claims_dev.jsonl').read_text().splitlines()), key=lambda x: x['id'])
    # Empty-annotation claims do not supply a recall denominator.
    claims = [c for c in claims if c['evidence']]
    texts = [d['title']+' '+' '.join(d['abstract']) for d in docs]
    queries = [c['claim'] for c in claims]
    n = len(docs)
    start = time.perf_counter()
    bags = [collections.Counter(tokens(t)) for t in texts]
    lengths = np.array([sum(b.values()) for b in bags])
    avgdl = lengths.mean()
    posting = collections.defaultdict(list)
    for di, b in enumerate(bags):
        for term, tf in b.items():
            posting[term].append((di, tf))
    bm25 = np.zeros((len(claims), n), dtype=np.float64)
    for qi, q in enumerate(queries):
        for term in set(tokens(q)):
            ps = posting.get(term, [])
            if not ps:
                continue
            idx = np.array([i for i, _ in ps])
            tf = np.array([v for _, v in ps])
            idf = np.log(1+(n-len(ps)+.5)/(len(ps)+.5))
            bm25[qi, idx] += idf * tf * 2.2 / (tf + 1.2*(.25+.75*lengths[idx]/avgdl))
    bm25_seconds = time.perf_counter()-start
    model = AutoModel.from_pretrained(a.model, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model.eval()
    start = time.perf_counter()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts)+len(queries), 32):
            batch = (texts+queries)[i:i+32]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors='pt')
            output = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            vec = (output*mask).sum(1)/mask.sum(1).clamp(min=1)
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            vectors.append(vec.numpy())
            if i % 1024 == 0:
                print('embedded', i, flush=True)
    vectors = np.concatenate(vectors)
    dense = vectors[n:] @ vectors[:n].T
    dense_seconds = time.perf_counter()-start
    # Stable sorting breaks score ties by ascending public document ID.
    ranks = {name: np.argsort(-score, axis=1, kind='stable') for name, score in [('bm25', bm25), ('dense', dense)]}
    positions = {}
    for name, ranking in ranks.items():
        pos = np.empty_like(ranking)
        np.put_along_axis(pos, ranking, np.arange(1, n+1)[None, :], axis=1)
        positions[name] = pos
    rrf = 1/(60+positions['bm25']) + 1/(60+positions['dense'])
    ranks['rrf'] = np.argsort(-rrf, axis=1, kind='stable')
    id_to_index = {d['doc_id']: i for i, d in enumerate(docs)}
    gold = np.zeros((len(claims), n), dtype=bool)
    for qi, c in enumerate(claims):
        for did in c['evidence']:
            gold[qi, id_to_index[int(did)]] = True
    np.savez_compressed(a.output/'rankings.npz',
                        doc_ids=np.array([d['doc_id'] for d in docs]),
                        query_ids=np.array([c['id'] for c in claims]), gold=gold,
                        **{k: v.astype(np.int32) for k, v in ranks.items()})
    manifest = {'corpus_size': n, 'queries': len(claims), 'original_dev_queries': 300,
                'evidence_pairs': int(gold.sum()), 'labels_used_for_ranking': False,
                'bm25': {'k1': 1.2, 'b': .75, 'tokenization': 'Unicode word regex, lowercase, no stemming or stopwords, unique query terms'},
                'dense': {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'pooling': 'attention-masked mean then L2 norm', 'max_tokens': 256, 'batch_size': 32},
                'rrf_constant': 60, 'tie_break': 'ascending numeric document ID',
                'timing_diagnostic_seconds': {'bm25_construction_and_scoring': bm25_seconds, 'dense_encoding_and_scoring': dense_seconds},
                'input_hashes': {f: hashlib.sha256((a.data/f).read_bytes()).hexdigest() for f in ['corpus.jsonl', 'claims_dev.jsonl']},
                'dependencies': {'numpy': np.__version__, 'torch': torch.__version__}}
    (a.output/'ranking_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
