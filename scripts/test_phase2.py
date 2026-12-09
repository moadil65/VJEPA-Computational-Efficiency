"""Protocol, leakage, and resume checks. Synthetic probe scores are test-only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from phase2_prepare import ROOT, read, save, digest
from phase2_extract import valid_cached
from phase2_probes import fit_probe, predict, cross_validate
from vjepa_common import uniform_indices


class Phase2Tests(unittest.TestCase):
    def test_short_video_policy(self):
        self.assertEqual(uniform_indices(5, 8).tolist(), [0,0,1,1,2,2,3,4])
        self.assertEqual(uniform_indices(1, 64).tolist(), [0] * 64)
        for n in (1,5,63,64,100):
            for b in (8,16,32,64):
                indices = uniform_indices(n,b)
                self.assertEqual(len(indices),b)
                self.assertEqual(len(set(indices)),min(n,b))
                self.assertEqual(indices[0],0)
                self.assertEqual(indices[-1],n-1)
        with self.assertRaises(ValueError): uniform_indices(0,8)

    def test_frozen_official_split_and_fold_balance(self):
        manifest = read(ROOT / "phase2/subset.json")
        rows = manifest["videos"]
        self.assertEqual(len(rows),360)
        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "validation"]
        self.assertFalse({r["video_id"] for r in train} & {r["video_id"] for r in test})
        for c in range(6):
            self.assertEqual(sum(r["label"] == c for r in train),40)
            self.assertEqual(sum(r["label"] == c for r in test),20)
            for f in range(5):
                self.assertEqual(sum(r["label"] == c and r["inner_fold"] == f for r in train),8)
        self.assertTrue(all(r["inner_fold"] is None for r in test))
        self.assertEqual(manifest["protocol_sha256"],digest(ROOT / "phase2/config/protocol.json"))

    def test_resume_rejects_changed_or_corrupt_output(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            (output/"tasks").mkdir(); (output/"embeddings").mkdir()
            row = {"video_id":"1", "label":2, "video_sha256":"known-media-hash"}
            path = output / "embeddings/1_8.npy"
            np.save(path,np.ones(768,dtype=np.float32))
            meta = dict(row, signature="fixed-run",status="success",embedding_sha256=digest(path))
            save(output/"tasks/1_8.json",meta)
            self.assertIsNotNone(valid_cached(output,row,8,"fixed-run"))
            with self.assertRaises(ValueError):valid_cached(output,row,8,"changed-run")
            path.write_bytes(b"interrupted data")
            self.assertIsNone(valid_cached(output,row,8,"fixed-run"))

    def test_probe_and_train_only_normalization(self):
        import torch
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        labels = np.repeat(np.arange(6),40)
        features = np.eye(6)[labels] + rng.normal(0,.02,(240,6))
        folds = np.tile(np.arange(5),48)
        config = dict(read(ROOT / "phase2/config/protocol.json")["probe"])
        config.update(lambda_grid=[.01,.1],max_iter=100)
        regularization, results = cross_validate(features, labels, folds, config)
        probe = fit_probe(features,labels,regularization,config)
        np.testing.assert_allclose(probe["mean"],features.mean(axis=0),rtol=0,atol=1e-14)
        self.assertGreater((predict(probe,features)==labels).mean(),.99)
        before = probe["mean"].copy()
        predict(probe,np.ones((20,6))*1e6)
        np.testing.assert_array_equal(probe["mean"],before)
        self.assertEqual(len(results),2)
        self.assertTrue(all(len(r["fold_accuracy"])==5 for r in results))


if __name__ == "__main__":
    unittest.main(verbosity=2)
