# Auditing candidate budgets in filtered evidence retrieval

A versioned, offline diagnostic resource accompanying the SIGIR manuscript.
It is a controlled public-data experiment, not an enterprise dataset or a new
search algorithm. Original human judgments come from SciFact. See NOTICE.md.

## Quick replay (no model or network required)

Use Python 3.11 with NumPy 2.4.6. The supplied complete ranking cache is 5.6 MiB.
From this directory:

```sh
python -m pip install numpy==2.4.6
python evaluate.py --rankings rankings.npz --output replay
python audit_results.py --root .
python render_tables.py
```

`evaluate.py` writes per-query JSONL (gzip), aggregates, the unfiltered baseline,
and claim-clustered bootstrap contrasts. The audit checks the supplied snapshot.
To audit a new replay, copy `rankings.npz` into `replay/` and pass `--root replay`.
The 135,360 policy records are repeated configurations of 188 original claims,
not 135,360 independent observations. Run time depends on hardware; no latency
comparison is part of this resource.

## Full rebuild

```sh
python -m pip install -r requirements.txt
python download_inputs.py --output inputs
python build_rankings.py --data inputs/data --model inputs/model --output rebuilt
python evaluate.py --rankings rebuilt/rankings.npz --output rebuilt
python audit_results.py --root rebuilt
```

The downloader is the only networked step. It retrieves the public SciFact
archive and approximately 90 MB of pinned MiniLM weights and tokenizer files,
then verifies SHA-256 hashes. If you already have the inputs, provide them in the
same layout. No credentials or model-serving API are needed. Neural inference
uses `local_files_only=True`, offline environment flags, and a socket-connect
network guard. The lexical model fits corpus term statistics; no development
relevance labels are used in ranking. Floating-point ordering can differ across
platforms; use the supplied ranking cache for exact replay of this snapshot.

## Exact protocol

- Source: official SciFact `corpus.jsonl` and `claims_dev.jsonl`. Of 300 development
  claims, the 188 with nonempty `evidence` contain 209 evidence-document pairs.
  SUPPORT and CONTRADICT both count as evidence-retrieval relevance. Claims with
  no evidence annotation are excluded from recall, not labeled unanswerable.
- Corpus: 5,183 documents, title + space + abstract sentences joined by spaces.
- Lexical ranking: BM25, k1=1.2, b=0.75, positive log(1+(N-df+.5)/(df+.5)) IDF,
  lowercase Unicode word tokens, unique query terms; no stemming or stopwords.
- Dense ranking: all-MiniLM-L6-v2, 256-word-piece maximum, attention-masked mean
  pooling, L2 normalization and exact cosine scores. The checkpoint revision is
  pinned in model_manifest.json. No model training occurs here.
- Fusion: reciprocal rank fusion over both complete rankings with constant 60.
  Score ties use ascending numeric document ID. Corpus statistics do not change
  after filtering.
- Hash value: first eight SHA-256 bytes of UTF-8 `seed:query_id:document_id`,
  interpreted as an unsigned big-endian integer and divided by 2^64.
- Seeds: 11, 29, 47, 71, 101. Nominal retention: .05, .10, .25, .50.
- Unforced masks retain hash values below nominal retention without using qrels.
- Preserve-one masks additionally retain the minimum-hash judged evidence item.
  This uses labels to construct a controlled condition, not as retriever input.
- Output cap: ten eligible documents. Policies: fixed 10/50 candidates; expected
  count `ceil(10/actual_selectivity)`; sequential backfill capped at 200;
  doubling prefixes 10,20,40,80,160,200; and uncapped sequential backfill.
- Costs: final unique candidate-prefix depth. Doubling assumes a stable ranking
  and continuation with no duplicate charges. These are not index operations,
  scoring operations, tokens, network requests, or milliseconds.
- Recall: macro average over instances with at least one eligible qrel. Empty
  qrel sets have null recall. Completion uses all instances. Availability must
  accompany conditional recall. nDCG uses binary eligible qrels. Exact-top-k
  recall uses the ranker's own filtered top ten, not human evidence as oracle.
- Uncertainty: 2,000 paired percentile bootstrap samples of original claims,
  holding the five masks for each claim together; fixed RNG seed 20261129.

## Files and validation

`rankings.npz` contains `doc_ids`, `query_ids`, binary `gold`, and the three
complete permutations `bm25`, `dense`, `rrf`. Its labels derive from SciFact,
with attribution and license preserved in NOTICE.md. It contains no source text.
`per_query.jsonl.gz` preserves returned document IDs, candidate depth, mask,
seed, ranker, policy, eligible-gold count, hits, recall, nDCG and fill status.
`results.json` holds 144 aggregated groups, unfiltered scores and bootstrap
contrasts. `audit.json` records the completed independent-code replay audit.
The audit does not import `evaluate.py`; it reconstructs predicates and output
sequences and checks all 135,360 rows plus group totals. Both implementations
were created with the same AI assistant; this is not independent human review.

To inspect a full-list failure, decompress the per-query file and select
`filled == true`, `available == true`, `hits == 0`. To inspect a partial-list
success, select `filled == false`, `recall == 1`. Original documents can be
looked up from their public identifiers after separately downloading the source.

The configuration was specified before inspecting the first results but was
not preregistered. This is a diagnostic use of a development set. The independent
hash masks do not establish real provenance failure rates. Real eligibility
metadata, correlated predicates, richer relevance judgments, approximate indexes,
and downstream generation require additional evaluation.

## Versioning and access

This package is schema version 1. Content hashes identify its exact snapshot;
changed model, data, mask or ranking settings should produce a new version and
new derived results. The code and documentation use MIT; inherited annotations,
source abstracts and weights retain their respective licenses in NOTICE.md.
Reviewer resource: https://github.com/kanavbuilds/filtered-evidence-retrieval
The v1.0.0 tag identifies this prepared snapshot. Code, public identifiers,
derived rankings, and results are provided for inspection and reproduction.
This release does not claim acceptance at SIGIR or independent human validation.
Author scientific review remains pending; report issues through the repository.
