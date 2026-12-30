"""CPU integration tests against the actual runner input path; no neural generation."""
import copy, csv, hashlib, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_runtime_pilot import ROOT, validate_inputs
from condition_inputs import validate_plan,prepare_tensors
from prepare_condition_pilot import load_inputs

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=ROOT/'pilot_runtime/condition_pilot'
        cls.cfg=json.loads((ROOT/'pilot_runtime/pilot_config.json').read_text())
        _,cls.pairs,cls.arrays,cls.emb=validate_inputs(Path('/teamspace/studios/this_studio/cellflux-validation/images'))
        cls.config,cls.rows=validate_plan(cls.root,cls.cfg,cls.pairs,cls.arrays,cls.emb)
    def test_actual_input_path_never_samples(self):
        groups={}
        with patch('torch.rand_like',side_effect=AssertionError('resampling')),patch('torch.randn',side_effect=AssertionError('resampling')),patch('torch.manual_seed',side_effect=AssertionError('reseeding')):
            for row in reversed(self.rows):
                seed,x,initial=prepare_tensors(self.config,row,self.arrays[row['control_SAMPLE_KEY']],'cpu',self.root)
                expected=load_inputs(self.root,row)
                self.assertTrue(np.array_equal(initial.numpy(),expected['initial_model_input']))
                self.assertEqual(seed,int(row['seed']))
                previous=groups.setdefault(row['group_id'],(x,initial))
                self.assertTrue(torch.equal(previous[0],x));self.assertTrue(torch.equal(previous[1],initial))
        self.assertEqual(len(groups),6)
    def test_legacy_input_math_unchanged(self):
        row=self.pairs[0];ctrl=self.arrays[row['control_SAMPLE_KEY']]
        seed=int(hashlib.sha256((str(self.cfg['seed'])+'|'+row['treated_SAMPLE_KEY']).encode()).hexdigest()[:8],16)
        torch.manual_seed(seed)
        x=torch.from_numpy(ctrl).permute(2,0,1).float()
        x=((x+torch.rand_like(x))/255.0-0.5)/0.5
        x=x.unsqueeze(0)
        initial=x+torch.randn(x.shape,dtype=torch.float32)*self.cfg['noise_level']
        got,actual,actual_initial=prepare_tensors(self.cfg,row,ctrl,'cpu')
        self.assertEqual(seed,got);self.assertTrue(torch.equal(x,actual));self.assertTrue(torch.equal(initial,actual_initial))
    def test_changed_embedding_rejected(self):
        embeddings=dict(self.emb);key=self.rows[0]['BROAD_SAMPLE'];embeddings[key]=embeddings[key].copy()+1
        with self.assertRaisesRegex(ValueError,'embedding changed'):validate_plan(self.root,self.cfg,self.pairs,self.arrays,embeddings)
    def test_changed_settings_rejected(self):
        cfg=dict(self.cfg,cfg_scale=9)
        with self.assertRaisesRegex(ValueError,'settings changed'):validate_plan(self.root,cfg,self.pairs,self.arrays,self.emb)
    def test_corrupt_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'experiment_config.json').write_bytes((self.root/'experiment_config.json').read_bytes())
            (root/'experiment_manifest.csv').write_bytes((self.root/'experiment_manifest.csv').read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError,'Manifest hash'):validate_plan(root,self.cfg,self.pairs,self.arrays,self.emb)
if __name__=='__main__':unittest.main()
