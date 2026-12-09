"""Phase 2A software/data checks; synthetic scores never become research results."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase2a_common import BASE,ROOT,BUDGETS,cached,code_hashes,digest,pilot_inputs,read,save,verify_original_files
import numpy as np
from phase2a_prepare import selection
from phase2a_evaluate import select_regularization,prediction_metrics,draw_figures
from phase2_probes import fit_probe,predict
from vjepa_common import uniform_indices


class Phase2AChecks(unittest.TestCase):
    def test_nested_selection_is_reproducible_and_preserves_parent(self):
        parent=read(ROOT/"phase2/subset.json");original=copy.deepcopy(parent)
        self.assertEqual(selection(parent),selection(parent))
        self.assertEqual(selection(parent),read(BASE/"subset.json")["videos"])
        self.assertEqual(parent,original)
        selected=selection(parent);source={r["video_id"]:r for r in parent["videos"]}
        self.assertEqual(len({r["video_id"] for r in selected}),90)
        for row in selected:
            self.assertEqual(row["split"],source[row["video_id"]]["split"])
            self.assertEqual(row["label"],source[row["video_id"]]["label"])

    def test_reservations_and_smaller_cv(self):
        manifest,_=pilot_inputs();rows=manifest["videos"]
        reserved=read(BASE/"reserved_validation.json")["videos"]
        self.assertEqual(len(reserved),90)
        self.assertFalse({r["video_id"] for r in rows}&{r["video_id"] for r in reserved})
        for c in range(6):
            self.assertEqual(sum(r["label"]==c for r in reserved),15)
            self.assertEqual(sum(r["label"]==c and r["split"]=="train" for r in rows),10)
            self.assertEqual(sum(r["label"]==c and r["split"]=="validation" for r in rows),5)
            for f in range(5):self.assertEqual(sum(r["label"]==c and r["split"]=="train" and r["inner_fold"]==f for r in rows),2)
        self.assertTrue(all(r["inner_fold"] is None for r in rows if r["split"]=="validation"))

    def test_uniform_repetition_policy(self):
        self.assertEqual(uniform_indices(5,8).tolist(),[0,0,1,1,2,2,3,4])
        for n in (1,21,31,44,64,71):
            for b in BUDGETS:
                idx=uniform_indices(n,b)
                self.assertEqual((len(idx),len(set(idx))),(b,min(n,b)))
                self.assertEqual((idx[0],idx[-1]),(0,n-1))
        with self.assertRaises(ValueError):uniform_indices(0,64)

    def test_cache_validates_device_identity_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d);(output/"tasks").mkdir();(output/"embeddings").mkdir()
            row={"video_id":"fixture","label":0,"video_sha256":"fixture-sha","split":"train","inner_fold":1}
            path=output/"embeddings/fixture_8.npy";np.save(path,np.ones(768,dtype=np.float32))
            meta=dict(row,budget=8,device="mps",dtype="float32",evidence_kind="measured_mps",signature="fixture",status="success",monitor_errors=[],embedding_sha256=digest(path))
            # This mock metadata exists only in a temporary software fixture directory.
            save(output/"tasks/fixture_8.json",meta)
            self.assertIsNotNone(cached(output,row,8,"fixture"))
            for field,value in (("device","cpu"),("budget",16),("video_id","wrong"),("inner_fold",2),("split","validation")):
                save(output/"tasks/fixture_8.json",dict(meta,**{field:value}))
                with self.assertRaises(ValueError):cached(output,row,8,"fixture")
            save(output/"tasks/fixture_8.json",meta)
            with self.assertRaises(ValueError):cached(output,row,8,"changed-fingerprint")
            path.write_bytes(b"interrupted array")
            self.assertIsNone(cached(output,row,8,"fixture"))

    def test_unavailable_mps_stops_before_encoder_or_research_writes(self):
        import phase2a_extract as module
        with patch("torch.backends.mps.is_available",return_value=False),patch.object(module,"save"),patch.object(module,"load_encoder") as encoder:
            with self.assertRaisesRegex(RuntimeError,"No CPU fallback"):
                module.extract()
            encoder.assert_not_called()

    def test_train_only_cv_standardization_and_tie_policy(self):
        import torch
        torch.set_num_threads(2)
        labels=np.repeat(np.arange(6),10);folds=np.tile(np.arange(5),12)
        features=np.zeros((60,768));features[:,:6]=np.eye(6)[labels]+np.random.default_rng(42).normal(0,.005,(60,6))
        config=copy.deepcopy(read(BASE/"config/protocol.json")["probe"])
        config.update(lambda_grid=[.01,.1],max_iter=70)
        reg,cv=select_regularization(features,labels,folds,config)
        self.assertEqual(reg,.1)  # Both perfectly separated fixtures tie; prefer larger lambda.
        self.assertTrue(all(r["correct"]==60 and len(r["fold_accuracy"])==5 for r in cv))
        fit=folds!=0;head=fit_probe(features[fit],labels[fit],reg,config)
        np.testing.assert_allclose(head["mean"],features[fit].mean(axis=0),rtol=0,atol=1e-14)
        np.testing.assert_array_equal(head["scale"][6:],np.ones(762))
        original=head["mean"].copy();predict(head,np.ones((30,768))*1e6)
        np.testing.assert_array_equal(head["mean"],original)
        with self.assertRaises(ValueError):select_regularization(np.vstack([features,features[:30]]),np.r_[labels,labels[:30]],np.r_[folds,folds[:30]],config)

    def test_denominators_signed_differences_and_figure_labels(self):
        labels=np.repeat(np.arange(6),5)
        predictions={b:labels.copy() for b in BUDGETS}
        predictions[64][0]=1;predictions[32][1]=1;predictions[8]=(labels+1)%6
        metrics,comparisons=prediction_metrics(labels,predictions)
        self.assertEqual(metrics["64"]["total"],30)
        self.assertAlmostEqual(comparisons["16"]["accuracy_loss_pp"],-100/30)
        self.assertEqual(comparisons["64"]["paired_stratified_bootstrap_95_ci_pp"],[0.0,0.0])
        for b in BUDGETS:
            np.testing.assert_array_equal(np.sum(metrics[str(b)]["confusion_matrix"],axis=1),np.full(6,5))
            metrics[str(b)]["encoder_s"]={"median":b/1000}  # Synthetic coordinate, not a measurement.
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)
            draw_figures({"evidence_kind":"software_fixture","metrics":metrics},output,title_prefix="SOFTWARE TEST · SYNTHETIC DATA")
            from PIL import Image
            for name in ("accuracy_by_frames.png","accuracy_efficiency.png","per_class_accuracy.png","confusion_matrices.png"):
                with Image.open(output/name) as im:self.assertGreater(im.width,500);im.verify()
            svg=(output/"accuracy_by_frames.svg").read_text()
            self.assertIn("30 held-out",svg);self.assertIn("SYNTHETIC DATA",svg)

    def test_parent_files_are_preserved(self):
        self.assertTrue(verify_original_files()["unchanged"])

    def test_publication_scope_allows_only_declared_missing_artifacts(self):
        import phase2a_common as module
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);base=root/"phase2a";(root/"phase2/config").mkdir(parents=True)
            config=root/"phase2/config/protocol.json";config.write_text('{"frozen":true}\n')
            reference=base/"provenance/original_files.json"
            save(reference,{"files":{"phase2/config/protocol.json":digest(config),"legacy.md":"old-document-hash"}})
            scope=base/"provenance/publication_scope.json"
            save(scope,{"original_snapshot_sha256":digest(reference),"excluded_original_paths":["legacy.md"]})
            with patch.object(module,"ROOT",root),patch.object(module,"BASE",base):
                self.assertTrue(module.verify_original_files()["unchanged"])
                config.write_text("changed")
                with self.assertRaises(ValueError):module.verify_original_files()


if __name__ == "__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Phase2AChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(BASE/"validation/software_checks.json",{"status":"passed" if result.wasSuccessful() else "failed", "tests_run":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"research_results_produced":False,
        "synthetic_fixture_scores":"Temporary software checks only; not retained as pilot results",
        "test_code_sha256":digest(__file__),"implementation_sha256":code_hashes()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
