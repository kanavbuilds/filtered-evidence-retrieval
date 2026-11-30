# Third-party attribution and evidence provenance

The public source is **SciFact**, introduced by David Wadden, Shanchuan Lin,
Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan, and Hannaneh Hajishirzi:
*Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020, pp. 7534–7550.
https://doi.org/10.18653/v1/2020.emnlp-main.609
https://github.com/allenai/scifact

SciFact claims and evidence annotations are licensed CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/
The boolean `gold` matrix in `rankings.npz` is derived from these annotations:
SUPPORT and CONTRADICT evidence abstracts both become relevant to evidence
retrieval. Original claim/document IDs are unchanged. No new semantic labels
were assigned. The 112 development claims without evidence annotations are
excluded from recall calculations. This is not the BEIR SciFact query split.

SciFact corpus abstracts originate in S2ORC and retain ODC-By 1.0:
https://opendatacommons.org/licenses/by/1-0/
Original text is downloaded separately and is not bundled here.
The source license is https://github.com/allenai/scifact/blob/master/LICENSE.md.

The separately downloaded `sentence-transformers/all-MiniLM-L6-v2` checkpoint
is Apache 2.0 licensed. Model card:
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
The exact commit and file hashes are in `model_manifest.json`.

The SciFact input bytes were already cached for a related supplied-citation
verification study. This artifact newly computes lexical, dense and fused
document rankings and budget-policy replays. It does not reuse that study's NLI
predictions or call its data acquisition a new collection. Conceptual overlap
with claim-scoped evidence-contract manuscripts is intentional; these are
related venue alternatives, not automatically independent publications.

OpenAI Codex assisted with protocol design, code, literature synthesis,
analysis and manuscript prose. The eligibility masks are deterministic
constructed interventions. Codex did not supply the original SciFact labels.
The separate audit implementation was also written with Codex assistance;
passing it is not independent human verification.
