"""Prepare 30 conditional comparisons on CPU. Never loads a model or runs generation."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from prepare_runtime_pilot import ROOT,validate_inputs
from fetch_model_assets import sha
SEEDS=(1101,2202,3303)
OUT=ROOT/"pilot_runtime/condition_pilot"

def fixed_inputs(ctrl,control_key,seed):
    def rng(role):
        n=int(hashlib.sha256(f"cellflux-condition-v1|{control_key}|{seed}|{role}".encode()).hexdigest()[:16],16) % (2**63-1)
        return torch.Generator(device="cpu").manual_seed(n)
    c=torch.from_numpy(ctrl).permute(2,0,1).float().unsqueeze(0)
    jitter=torch.rand(c.shape,generator=rng("jitter"),dtype=torch.float32)
    x=((c+jitter)/255.0-0.5)/0.5
    noise=torch.randn(c.shape,generator=rng("gaussian"),dtype=torch.float32)
    return {"control_model_input":x.numpy(),"gaussian_noise":noise.numpy(),"initial_model_input":(x+noise).numpy()}

def load_inputs(root,row):
    values={}
    for name in ("control_model_input","gaussian_noise","initial_model_input"):
        path=(root/row[name+"_path"]).resolve()
        if not path.is_relative_to(root.resolve()): raise ValueError("Input path escapes plan")
        if sha(path)!=row[name+"_sha256"]: raise ValueError("Prepared input hash mismatch")
        a=np.load(path,allow_pickle=False)
        if a.shape!=(1,5,96,96) or a.dtype!=np.float32 or not np.isfinite(a).all(): raise ValueError("Invalid prepared tensor")
        values[name]=a
    if not np.array_equal(values["control_model_input"]+values["gaussian_noise"],values["initial_model_input"]): raise ValueError("Initial input arithmetic mismatch")
    return values

def prepare(image_root,out=OUT):
    if sys.version_info[:2]!=(3,10): raise RuntimeError("Use prepared Python 3.10 model environment")
    manifest,pairs,arrays,embeddings=validate_inputs(image_root)
    cfg=json.loads((ROOT/"pilot_runtime/pilot_config.json").read_text())
    assert cfg["noise_level"]==1.0 and cfg["use_initial"]==2
    if out.exists(): raise FileExistsError("Refusing to overwrite an existing experiment plan")
    controls={p["control_SAMPLE_KEY"] for p in pairs}; drugs={p["BROAD_SAMPLE"] for p in pairs}
    assert len(controls)==2 and len(drugs)==5 and len(pairs)==10
    out.mkdir(parents=True); (out/"inputs").mkdir()
    (out/".gitignore").write_text("inputs/"+chr(10)+"outputs/"+chr(10)+"*.log"+chr(10))
    groups={}; rows=[]
    for key in sorted(controls):
        for seed in SEEDS:
            group=f"{key}_seed{seed}"; values=fixed_inputs(arrays[key],key,seed)
            info={"group_id":group,"control_SAMPLE_KEY":key,"seed":seed}
            for name,a in values.items():
                path=out/"inputs"/(group+"_"+name+".npy");np.save(path,a)
                info[name+"_path"]=str(path.relative_to(out));info[name+"_sha256"]=sha(path)
            info["control_uint8_sha256"]=hashlib.sha256(arrays[key].tobytes()).hexdigest()
            groups[(key,seed)]=info
    for p in sorted(pairs,key=lambda p:(p["PLATE"],p["BROAD_SAMPLE"])):
        for seed in SEEDS:
            info=groups[(p["control_SAMPLE_KEY"],seed)]
            row=dict(p);row.update(info);row["job_id"]=p["treated_SAMPLE_KEY"]+f"_seed{seed}"
            v=np.ascontiguousarray(embeddings[p["BROAD_SAMPLE"]],dtype=np.float32)
            row["condition_sha256"]=hashlib.sha256(v.tobytes()).hexdigest();rows.append(row)
    assert len(rows)==30 and len({r["job_id"] for r in rows})==30
    with (out/"experiment_manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    checks=[]
    for group in groups.values():
        members=[r for r in rows if r["group_id"]==group["group_id"]]
        assert len(members)==5 and len({r["condition_sha256"] for r in members})==5
        assert len({r["initial_model_input_sha256"] for r in members})==1
        first=load_inputs(out,members[0])
        for row in members:
            loaded=load_inputs(out,row)
            assert all(np.array_equal(first[k],loaded[k]) for k in first)
        checks.append({"group_id":group["group_id"],"conditions":5,"all_three_tensors_identical":True})
    # Recompute in reverse traversal: catches dependence on global RNG and execution order.
    for (key,seed),info in reversed(list(groups.items())):
        fresh=fixed_inputs(arrays[key],key,seed); saved=load_inputs(out,info)
        assert all(np.array_equal(fresh[k],saved[k]) for k in fresh)
    for key in controls:
        assert len({groups[(key,s)]["initial_model_input_sha256"] for s in SEEDS})==3
    report={"passed":True,"jobs":30,"groups":6,"controls":2,"drug_conditions":5,"seeds":list(SEEDS),"group_checks":checks,"reverse_order_regeneration_identical":True,"distinct_seeds_produce_distinct_inputs":True,"generation_run":False,"device":"cpu","python":sys.version.split()[0],"torch":torch.__version__,"numpy":np.__version__}
    config={"experiment":"condition-v1","model_settings":{k:v for k,v in cfg.items() if k not in ("seed","expected_generated_images")},"expected_generated_images":30,"seeds":list(SEEDS),"rng_device":"cpu","prepared_tensor_layout":"NCHW","manifest_sha256":sha(out/"experiment_manifest.csv"),"generation_run":False,"instruction":"Consume prepared tensors with load_inputs; do not call old per-treated-image seed initialization. Use job_id for output folders. Do not regenerate noise on GPU."}
    (out/"experiment_config.json").write_text(json.dumps(config,indent=2)+chr(10));(out/"preparation_checks.json").write_text(json.dumps(report,indent=2)+chr(10))
    print("PREPARATION_PASS",len(rows),"jobs",len(groups),"identical-input groups; GPU generation NOT run")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--image-root",type=Path,required=True);p.add_argument("--out",type=Path,default=OUT);a=p.parse_args();prepare(a.image_root,a.out)
