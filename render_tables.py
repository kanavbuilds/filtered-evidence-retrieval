"""Rebuild the three LaTeX tables from results.json; no external dependencies."""
from pathlib import Path
import json
p=Path(__file__).parent
r=json.loads((p/'results.json').read_text())
g={(x['mask'],x['p'],x['ranker'],x['policy']):x for x in r['aggregate']}
def table(name,caption,label,columns,header,rows):
    text=['\\begin{table}[t]',f'\\caption{{{caption}}}',f'\\label{{{label}}}','\\centering',f'\\begin{{tabular}}{{{columns}}}','\\toprule',*header,'\\midrule',*rows,'\\bottomrule','\\end{tabular}','\\end{table}']
    (p/name).write_text('\n'.join(text)+'\n')
rows=[]
for policy,label in [('fixed10','Fixed 10'),('fixed50','Fixed 50'),('expected','Expected count'),('backfill200','Backfill 200'),('doubling200','Doubling 200'),('exhaustive','Uncapped backfill')]:
    a=g[('preserve_one',.1,'rrf',policy)]
    rows.append(f"{label} & {a['recall_conditional']:.3f} & {100*a['fill_rate']:.1f} & {a['mean_inspected']:.1f} \\\\")
table('policy_table.tex',r'RRF with preserve-one masks at nominal retention $p=0.10$. All 940 query--mask instances retain judged evidence. Cost counts ranked candidates, not runtime.','tab:policies','lrrr',[r'Policy & Evidence $R@10$ & Filled (\%) & Mean cost \\'],rows)
rows=[]
for pp in [.05,.1,.25,.5]:
    a=g[('unforced',pp,'rrf','fixed10')]; b=g[('unforced',pp,'rrf','backfill200')]
    rows.append(f"{pp:.2f} & {a['available']}/940 & {a['recall_conditional']:.3f} & {b['recall_conditional']:.3f} & {100*b['fill_rate']:.1f} \\\\")
table('opportunity_table.tex',r'Unforced masks with RRF. Availability counts instances retaining at least one judged evidence abstract, out of 940 at each $p$. Recall is conditional on that subset.','tab:opportunity','rrrrr',[r'$p$ & Available & Fixed 10 $R$ & Backfill $R$ & Filled (\%) \\'],rows)
rows=[]
for name,label in [('bm25','BM25'),('dense','MiniLM'),('rrf','RRF')]:
    a=next(x for x in r['unfiltered'] if x['ranker']==name); b=g[('preserve_one',.1,name,'fixed10')]; c=g[('preserve_one',.1,name,'backfill200')]
    rows.append(f"{label} & {a['recall_conditional']:.3f} & {a['ndcg_conditional']:.3f} & {b['recall_conditional']:.3f} & {c['recall_conditional']:.3f} \\\\")
table('ranker_table.tex',r'Ranker sensitivity. Unfiltered scores use 188 claims; filtered scores use preserve-one masks at $p=0.10$ (940 repeated instances). $R$ is judged evidence recall at ten.','tab:rankers','lrrrr',[r'& \multicolumn{2}{c}{Unfiltered} & \multicolumn{2}{c}{Filtered $R$} \\',r'Ranker & $R$ & nDCG & Fixed 10 & Backfill \\'],rows)
