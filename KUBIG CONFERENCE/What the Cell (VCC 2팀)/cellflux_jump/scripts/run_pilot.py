"""Evaluation-only pilot: default is preflight; generate requires explicit action and CUDA.
Uses pinned upstream U-Net/EMA/schedule and saves all five channels. No FID.
"""
import argparse,hashlib,json,subprocess,sys,time,types
from pathlib import Path
import numpy as np
from prepare_runtime_pilot import ROOT,OUT,validate_inputs
from fetch_model_assets import sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preflight','check-weights','generate'],nargs='?',default='preflight')
    ap.add_argument('--image-root',type=Path,required=True);ap.add_argument('--output',type=Path);args=ap.parse_args()
    cfg=json.loads((OUT/'pilot_config.json').read_text())
    assert cfg['batch_size']==1 and cfg['use_initial']==2 and cfg['use_ema'] is True and cfg['save_channels']==5 and cfg['compute_fid'] is False
    manifest,pairs,arrays,embeddings=validate_inputs(args.image_root)
    if args.action=='preflight':
        print('PASS: 12 images and 10 pairs; condition vectors matched by BROAD_SAMPLE; no torch/model execution');return
    if sys.version_info[:2]!=(3,10):raise SystemExit('Model runtime requires the prepared Python 3.10 environment. Current interpreter: '+sys.version.split()[0])
    run_model(args,cfg,manifest,pairs,arrays,embeddings)

def run_model(args,cfg,manifest,pairs,arrays,embeddings):
    import torch
    upstream=ROOT/'upstream/CellFlux'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()==cfg['upstream_revision']
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=upstream,text=True).strip()
    assert sha(ROOT/'checkpoints/checkpoint.pth')==cfg['checkpoint_sha256']
    sys.path.insert(0,str(upstream))
    from models.model_configs import instantiate_model
    model=instantiate_model('cpg0000',is_discrete=False,use_ema=True)
    with torch.serialization.safe_globals([types.SimpleNamespace]):
        checkpoint=torch.load(ROOT/'checkpoints/checkpoint.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model'],strict=True)
    epoch=checkpoint.get('epoch');del checkpoint
    if args.action=='check-weights':
        report=dict(passed=True,strict_state_dict_load=True,epoch=epoch,torch_version=torch.__version__,python_version=sys.version.split()[0],checkpoint_sha256=cfg['checkpoint_sha256'],model_forward_tested=False,generation_run=False)
        (OUT/'weights_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));return
    if not torch.cuda.is_available():raise SystemExit('CUDA GPU is required for generate; no CPU fallback')
    if args.output is None:raise SystemExit('Pass a new --output directory; existing directories are never overwritten')
    args.output.mkdir(parents=True,exist_ok=False)
    from flow_matching.utils import ModelWrapper
    from flow_matching.solver import ODESolver
    from training.edm_time_discretization import get_time_discretization
    device=torch.device('cuda');model.to(device);model.train(False)
    class Velocity(ModelWrapper):
        def __init__(self,m):super().__init__(m);self.calls=0
        def forward(self,x,t,cfg_scale,extra):
            self.calls+=1;t=torch.zeros(x.shape[0],device=x.device)+t
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                conditional=self.model(x,t,extra=extra)
                if cfg_scale:
                    unconditional=self.model(x,t,extra={})
                    result=(1+cfg_scale)*conditional-cfg_scale*unconditional
                else:result=conditional
            return result.float()
    velocity=Velocity(model);solver=ODESolver(velocity_model=velocity)
    grid=get_time_discretization(nfes=cfg['schedule_points']).to(device)
    state=dict(status='running',config=cfg,epoch=epoch,torch_version=torch.__version__,python_version=sys.version.split()[0],gpu=torch.cuda.get_device_name(),npy_channel_order='unresolved; original index order preserved',input_manifest_sha256=sha(OUT/'pilot12_manifest.csv'),pair_manifest_sha256=sha(OUT/'pilot10_pairs.csv'),results=[])
    def save():
        tmp=args.output/'run.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(args.output/'run.json')
    save();torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            for pair in pairs:
                key=pair['treated_SAMPLE_KEY'];control_key=pair['control_SAMPLE_KEY']
                seed=int(hashlib.sha256((str(cfg['seed'])+'|'+key).encode()).hexdigest()[:8],16)
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                ctrl=arrays[control_key];real=arrays[key]
                # Official scaling with dequantization noise, no geometric augmentation.
                x=torch.from_numpy(ctrl).permute(2,0,1).float()
                x=((x+torch.rand_like(x))/255.0-0.5)/0.5
                x=x.unsqueeze(0).to(device)
                initial=x+torch.randn(x.shape,device=device,dtype=torch.float32)*cfg['noise_level']
                condition=torch.from_numpy(embeddings[pair['BROAD_SAMPLE']]).unsqueeze(0).to(device)
                velocity.calls=0;torch.cuda.synchronize();start=time.perf_counter()
                raw=solver.sample(x_init=initial,step_size=None,method=cfg['ode_method'],time_grid=grid,cfg_scale=cfg['cfg_scale'],extra={'concat_conditioning':condition},return_intermediates=False)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                assert raw.shape==(1,5,96,96) and torch.isfinite(raw).all()
                raw_array=raw[0].permute(1,2,0).float().cpu().numpy()
                generated=np.floor(np.clip(raw_array*0.5+0.5,0,1)*255).astype(np.uint8)
                folder=args.output/key;folder.mkdir()
                outputs={'control_uint8.npy':ctrl,'real_uint8.npy':real,'generated_raw_float32.npy':raw_array,'generated_uint8.npy':generated,'control_model_input.npy':x[0].permute(1,2,0).cpu().numpy(),'initial_model_input.npy':initial[0].permute(1,2,0).cpu().numpy()}
                for name,array in outputs.items():np.save(folder/name,array,allow_pickle=False)
                state['results'].append(dict(pair,seed=seed,seconds=seconds,velocity_evaluations=velocity.calls,unet_evaluations=velocity.calls*(2 if cfg['cfg_scale'] else 1),output_sha256={n:sha(folder/n) for n in outputs}))
                save();print('GENERATED',key,flush=True)
        assert len(state['results'])==cfg['expected_generated_images']
        state.update(status='complete',max_allocated_vram_bytes=torch.cuda.max_memory_allocated(),max_reserved_vram_bytes=torch.cuda.max_memory_reserved());save()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise
if __name__=='__main__':main()
