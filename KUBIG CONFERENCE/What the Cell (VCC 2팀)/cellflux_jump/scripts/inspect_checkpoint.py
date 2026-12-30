"""Read tensor metadata only using a closed allowlist; never execute checkpoint code.
This does NOT load tensors into PyTorch or establish full model compatibility.
"""
import ast,io,json,pickle,types,zipfile
from collections import OrderedDict
from pathlib import Path
from fetch_model_assets import sha
ROOT=Path(__file__).resolve().parents[1]
EXPECTED='486b4491ede0c425b7a1f14ea221891c3b66dcbb9820bb2053e6af9b939d0eb1'
def tensor_metadata(storage,offset,size,stride,requires_grad,hooks,*rest):
    return dict(shape=list(size),stride=list(stride),storage=storage,offset=offset)
class MetadataReader(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('collections','OrderedDict'):OrderedDict,('torch._utils','_rebuild_tensor_v2'):tensor_metadata,('types','SimpleNamespace'):types.SimpleNamespace,('torch','FloatStorage'):'float32',('torch','LongStorage'):'int64'}
        if (module,name) not in allowed:raise pickle.UnpicklingError('Unsupported global: '+module+'.'+name)
        return allowed[module,name]
    def persistent_load(self,pid):
        if not isinstance(pid,tuple) or len(pid)!=5 or pid[0]!='storage':raise pickle.UnpicklingError('Unexpected storage descriptor')
        return dict(dtype=pid[1],key=pid[2],numel=pid[4])
def main():
    p=ROOT/'checkpoints/checkpoint.pth';assert sha(p)==EXPECTED
    with zipfile.ZipFile(p) as z:
        keys=[n for n in z.namelist() if n.endswith('/data.pkl')];assert len(keys)==1
        data=z.read(keys[0]);assert len(data)<10000000
    cp=MetadataReader(io.BytesIO(data)).load();state=cp['model']
    shapes={k:v['shape'] for k,v in state.items() if isinstance(v,dict) and 'shape' in v}
    key_shapes={k:shapes[k] for k in ['model.input_blocks.0.0.weight','model.mol_embed_transform.weight','model.out.2.weight']}
    cfg_file=ROOT/'upstream/CellFlux/models/model_configs.py'
    cfg=next(ast.literal_eval(n.value)['cpg0000'] for n in ast.parse(cfg_file.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MODEL_CONFIGS' for t in n.targets))
    assert key_shapes['model.input_blocks.0.0.weight'][1]==cfg['in_channels']==5
    assert key_shapes['model.out.2.weight'][0]==cfg['out_channels']==5
    assert key_shapes['model.mol_embed_transform.weight'][1]==cfg['condition_dim']==1224
    assert any(k.startswith('shadow_params.') for k in shapes)
    report=dict(checkpoint_sha256=EXPECTED,epoch=cp.get('epoch'),tensor_metadata_count=len(shapes),key_shapes=key_shapes,ema_shadow_tensor_count=sum(k.startswith('shadow_params.') for k in shapes),architecture_dimension_checks=True,inspection='closed-allowlist metadata only; storage payloads not loaded',torch_strict_load_tested=False,model_forward_tested=False,generation_run=False)
    (ROOT/'pilot_runtime/checkpoint_structure.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
