"""Validated fixed inputs for the 30-job condition experiment (no model loading)."""
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from fetch_model_assets import sha
from prepare_condition_pilot import load_inputs

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def validate_plan(root, cfg, pairs, arrays, embeddings):
    root=Path(root)
    plan=json.loads((root/'experiment_config.json').read_text())
    path=root/'experiment_manifest.csv'
    if sha(path)!=plan['manifest_sha256']: raise ValueError('Manifest hash mismatch')
    expected={k:v for k,v in cfg.items() if k not in ('seed','expected_generated_images')}
    if plan['model_settings']!=expected: raise ValueError('Model settings changed')
    rows=list(csv.DictReader(path.read_text().splitlines()))
    if len(rows)!=30 or len({r['job_id'] for r in rows})!=30: raise ValueError('Expected 30 unique jobs')
    if plan['expected_generated_images']!=30 or plan['seeds']!=[1101,2202,3303]: raise ValueError('Unexpected experiment design')
    base={r['treated_SAMPLE_KEY']:r for r in pairs}
    groups=defaultdict(list)
    for row in rows:
        original=base.get(row['treated_SAMPLE_KEY'])
        if original is None or any(str(v)!=row.get(k) for k,v in original.items()): raise ValueError('Source pair changed')
        seed=int(row['seed']); control=row['control_SAMPLE_KEY']
        if seed not in plan['seeds'] or row['job_id']!=row['treated_SAMPLE_KEY']+f'_seed{seed}': raise ValueError('Invalid job ID/seed')
        if row['group_id']!=control+f'_seed{seed}': raise ValueError('Invalid group')
        if array_sha(arrays[control])!=row['control_uint8_sha256']: raise ValueError('Control image changed')
        if array_sha(np.asarray(embeddings[row['BROAD_SAMPLE']],dtype=np.float32))!=row['condition_sha256']: raise ValueError('Condition embedding changed')
        load_inputs(root,row)
        groups[(control,seed)].append(row)
    if len(groups)!=6 or len({k[0] for k in groups})!=2: raise ValueError('Expected two controls and six groups')
    for members in groups.values():
        if len(members)!=5 or len({r['BROAD_SAMPLE'] for r in members})!=5: raise ValueError('Expected five drugs per group')
        for name in ('control_model_input','gaussian_noise','initial_model_input'):
            if len({r[name+'_sha256'] for r in members})!=1: raise ValueError('Inputs differ within group')
    cfg=dict(cfg,expected_generated_images=30,prepared_plan=str(root.resolve()),prepared_manifest_sha256=sha(path),experiment='condition-v1',seeds=plan['seeds'])
    return cfg,rows

def prepare_tensors(cfg,pair,ctrl,device,prepared_plan=None):
    import torch
    if prepared_plan is not None:
        a=load_inputs(Path(prepared_plan),pair)
        return int(pair['seed']),torch.from_numpy(a['control_model_input']).to(device),torch.from_numpy(a['initial_model_input']).to(device)
    key=pair['treated_SAMPLE_KEY']
    seed=int(hashlib.sha256((str(cfg['seed'])+'|'+key).encode()).hexdigest()[:8],16)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    x=torch.from_numpy(ctrl).permute(2,0,1).float()
    x=((x+torch.rand_like(x))/255.0-0.5)/0.5
    x=x.unsqueeze(0).to(device)
    initial=x+torch.randn(x.shape,device=device,dtype=torch.float32)*cfg['noise_level']
    return seed,x,initial
