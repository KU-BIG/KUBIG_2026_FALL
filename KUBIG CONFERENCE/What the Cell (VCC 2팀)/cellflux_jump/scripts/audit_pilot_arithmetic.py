from pathlib import Path
import json, numpy as np, subprocess
r=Path("cellflux_jump"); u=r/"upstream/CellFlux"
rev=subprocess.check_output(["git","-C",str(u),"rev-parse","HEAD"],text=True).strip(); assert rev=="041c4c071056896316338872145cef164b07a5fc"
p=r/"pilot_runtime/outputs/pilot12_first"; run=json.loads((p/"run.json").read_text()); checks=[]
for row in run["results"]:
 f=p/row["treated_SAMPLE_KEY"]; ctrl=np.load(f/"control_uint8.npy"); x=np.load(f/"control_model_input.npy"); initial=np.load(f/"initial_model_input.npy"); raw=np.load(f/"generated_raw_float32.npy"); gen=np.load(f/"generated_uint8.npy")
 jitter=(x*.5+.5)*255-ctrl; noise=initial-x
 assert jitter.min()>=-1e-4 and jitter.max()<=1.0001
 assert np.array_equal(np.floor(np.clip(raw*.5+.5,0,1)*255).astype(np.uint8),gen)
 checks.append(dict(sample_key=row["treated_SAMPLE_KEY"],jitter_min=float(jitter.min()),jitter_max=float(jitter.max()),initial_noise_mean=float(noise.mean()),initial_noise_std=float(noise.std()),output_conversion_exact=True))
report=dict(upstream_commit=rev,scope="Saved-input arithmetic and output conversion; not full model equivalence",checks=checks)
out=r/"pilot_runtime/preprocessing_audit.json";out.write_text(json.dumps(report,indent=2)+chr(10))
print("AUDIT_PASS",len(checks)); print("NOISE_STD_RANGE",min(x["initial_noise_std"] for x in checks),max(x["initial_noise_std"] for x in checks)); print("JITTER_RANGE",min(x["jitter_min"] for x in checks),max(x["jitter_max"] for x in checks))