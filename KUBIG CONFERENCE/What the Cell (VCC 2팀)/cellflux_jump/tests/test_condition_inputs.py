import csv,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_condition_pilot import OUT,fixed_inputs,load_inputs
class ConditionInputTests(unittest.TestCase):
    def test_shared_inputs_and_independent_conditions(self):
        rows=list(csv.DictReader((OUT/"experiment_manifest.csv").read_text().splitlines()))
        self.assertEqual(len(rows),30)
        for group in {r["group_id"] for r in rows}:
            members=[r for r in rows if r["group_id"]==group]
            self.assertEqual(len(members),5)
            self.assertEqual(len({r["condition_sha256"] for r in members}),5)
            base=load_inputs(OUT,members[0])
            for r in members[1:]:
                x=load_inputs(OUT,r)
                for name in base: np.testing.assert_array_equal(base[name],x[name])
    def test_rng_independence(self):
        import torch
        ctrl=np.arange(96*96*5,dtype=np.uint8).reshape(96,96,5)
        a=fixed_inputs(ctrl,"control-test",1101)
        torch.rand(10000)
        b=fixed_inputs(ctrl,"control-test",1101)
        c=fixed_inputs(ctrl,"control-test",2202)
        for name in a: np.testing.assert_array_equal(a[name],b[name])
        self.assertFalse(np.array_equal(a["initial_model_input"],c["initial_model_input"]))
    def test_corrupted_file_rejected(self):
        import shutil
        row=next(csv.DictReader((OUT/"experiment_manifest.csv").read_text().splitlines()))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("control_model_input","gaussian_noise","initial_model_input"):
                p=root/row[name+"_path"];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OUT/row[name+"_path"],p)
            p=root/row["gaussian_noise_path"]; data=bytearray(p.read_bytes());data[-1]^=1;p.write_bytes(data)
            with self.assertRaisesRegex(ValueError,"hash mismatch"): load_inputs(root,row)
    def test_path_escape_rejected(self):
        row=next(csv.DictReader((OUT/"experiment_manifest.csv").read_text().splitlines()))
        row["control_model_input_path"]="../outside.npy"
        with self.assertRaisesRegex(ValueError,"escapes"): load_inputs(OUT,row)
if __name__=="__main__": unittest.main()
