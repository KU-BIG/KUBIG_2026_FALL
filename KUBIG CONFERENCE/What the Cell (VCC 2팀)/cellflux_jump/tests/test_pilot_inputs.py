"""Integration guards against cross-plate pairing, corrupted inputs and wrong embeddings."""
import argparse,csv,io,pickle,shutil,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import prepare_runtime_pilot as pilot
from inspect_checkpoint import MetadataReader
ap=argparse.ArgumentParser();ap.add_argument('--image-root',type=Path,required=True);args,remaining=ap.parse_known_args()
ORIGINAL=pilot.OUT
class Inputs(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        pilot.OUT=self.root/'reports';pilot.OUT.mkdir()
        for name in ['pilot12_manifest.csv','pilot10_pairs.csv']:shutil.copy2(ORIGINAL/name,pilot.OUT/name)
        self.images=self.root/'images';shutil.copytree(args.image_root,self.images)
    def tearDown(self):pilot.OUT=ORIGINAL;self.temp.cleanup()
    def test_valid_inputs(self):
        rows,pairs,arrays,emb=pilot.validate_inputs(self.images)
        self.assertEqual((len(rows),len(pairs),len(arrays),len(emb)),(12,10,12,5))
    def test_cross_plate_control_rejected(self):
        pairs=pilot.read_csv(pilot.OUT/'pilot10_pairs.csv')
        wrong=next(p for p in pairs if p['PLATE']!=pairs[0]['PLATE'])
        pairs[0]['control_SAMPLE_KEY']=wrong['control_SAMPLE_KEY'];pairs[0]['control_path']=wrong['control_path']
        pilot.write_csv(pilot.OUT/'pilot10_pairs.csv',pairs)
        with self.assertRaises(AssertionError):pilot.validate_inputs(self.images)
    def test_corrupt_image_rejected(self):
        r=pilot.read_csv(pilot.OUT/'pilot12_manifest.csv')[0];p=self.images/r['relative_image_path']
        p.write_bytes(p.read_bytes()+b'corrupt')
        with self.assertRaises(AssertionError):pilot.validate_inputs(self.images)
    def test_missing_embedding_rejected(self):
        with self.assertRaises(AssertionError):pilot.load_embeddings({'NOT_A_REAL_BROAD_SAMPLE'})
    def test_checkpoint_unknown_global_rejected(self):
        with self.assertRaises(pickle.UnpicklingError):MetadataReader(io.BytesIO(pickle.dumps(eval))).load()
if __name__=='__main__':unittest.main(argv=[sys.argv[0]]+remaining)
