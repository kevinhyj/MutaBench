"""Verify the dated manuscript source supplement without external dependencies."""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

def verify(root):
    manifest=json.loads((root/'manifest.json').read_text())
    for name,record in manifest['files'].items():
        content=(root/name).read_bytes()
        assert len(content)==record['bytes'],name
        assert hashlib.sha256(content).hexdigest()==record['sha256'],name
    def read(name):
        with (root/'data'/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    inventory=read('SupplementaryTable1_final_cohorts.csv')
    assert len(inventory)==206
    assert sum(r['system']=='protein' for r in inventory)==93
    categories=read('SupplementaryTable3_assay_categories.csv')
    assert len(categories)==206 and sum(r['system']=='protein' for r in categories)==93
    protein=read('SourceData_Fig1_protein_per_assay.csv')
    assert len(protein)==930
    model_cohorts=defaultdict(set)
    for row in protein:model_cohorts[row['model']].add(row['assay_id'])
    assert len(model_cohorts)==10 and len({frozenset(c) for c in model_cohorts.values()})==1
    assert all(len(c)==93 for c in model_cohorts.values())
    values={(r['model'],r['assay_id']):float(r['value']) for r in protein}
    count=0
    for row in read('SourceData_Fig1a.csv'):
        if row['system']!='protein':continue
        ids=row['assay_ids'].split(';')
        assert len(ids)==len(set(ids))==int(row['n_assays'])
        assert abs(statistics.mean(values[row['model'],a] for a in ids)-float(row['mean']))<1e-12
        count+=1
    assert count==70
    definitions=[('bc',['panel','domain','support_max_order','test_exact_order'],'rho'),('def',['figure_panel','domain','model','condition'],'rho'),('hij',['panel','domain','method','round','shown_as_trajectory'],'hit_rate_percent'),('k',['system','model','arm'],'signed_spearman'),('l',['system','arm','thinking'],'signed_spearman')]
    checked=0
    for name,keys,metric in definitions:
        stem='SourceData_Fig2/Fig2'+name
        rows=read(stem+('_per_episode.csv' if name=='bc' else '_per_assay.csv'))
        summary=read(stem+('_round_summary.csv' if name=='hij' else '_plot_summary.csv'))
        groups=defaultdict(list)
        for row in rows:groups[tuple(row[k] for k in keys)].append(float(row[metric]))
        assert len(groups)==len(summary)
        for row in summary:
            vs=groups.pop(tuple(row[k] for k in keys))
            assert len(vs)==int(row['n'])
            assert abs(statistics.mean(vs)-float(row['mean']))<1e-12
            if len(vs)>1:assert abs(statistics.stdev(vs)/math.sqrt(len(vs))-float(row['sem']))<1e-12
            else:assert row['sem']=='' or math.isnan(float(row['sem']))
        assert not groups
        checked+=len(summary)
    assert checked==476
    print('PASS: file hashes; 206-record inventory; 930 Protein points; 70 category means; 476 Fig. 2 mean/SEM/n groups.')

if __name__=='__main__':verify(Path(__file__).resolve().parent)
