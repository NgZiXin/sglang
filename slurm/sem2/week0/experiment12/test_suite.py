import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import suite
from findings import read, transfer


class BatchTests(unittest.TestCase):
    def test_pairs(self):
        jobs = suite.cases(suite.HERE/"prompts.tsv")
        self.assertEqual(len(jobs),12)
        for seed in (42,123):
            self.assertIn(("harp",seed,"a person playing a harp"),jobs)
            self.assertEqual(len({p for _,s,p in jobs if s==seed}),6)

    def test_holdout(self):
        rng = np.random.default_rng(42)
        data = {(key,seed):(rng.random((46,4)),rng.random(46))
                for key in ("horse","harp","surf") for seed in (42,123)}
        a = transfer(data)
        data["harp",123][1][:] = 0.
        data["harp",123][0][:] = 0.
        b = transfer(data)
        self.assertEqual(a[2],b[2])
        self.assertNotEqual(a[0],b[0])

    def test_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"batch"
            root.mkdir()
            cur,ref = np.tril_indices(50,-1)
            rng = np.random.default_rng(42)
            sigma = np.linspace(1,0,50)
            calls = []
            def fake(folder,prompt,seed):
                calls.append((prompt,seed))
                np.savez(folder/"measurements.npz",version=1,step=cur+1,anchor=ref+1,
                         grid=[1,2,4],prompt=prompt,seed=seed,guidance=6,sigmas=sigma,
                         cfg_mae=rng.random((1225,8))*.25,f4_delta=rng.random((1225,8)),
                         f4_norm=rng.random((50,8)))
            fake(root.parent,"a horse galloping across an open field",42)
            calls.clear()
            with patch.object(suite,"launch",fake), patch.object(suite,"find_original",
                return_value=root.parent/"measurements.npz"), patch.object(suite,"validate",
                return_value=sigma), redirect_stdout(io.StringIO()):
                suite.run(root,generate=True)
            self.assertEqual(len(calls),11)
            self.assertEqual(len(read(root/"per_run.csv")),12)
            self.assertEqual(len(read(root/"heldout.csv")),12)
            self.assertEqual(len(read(root/"paired_seeds.csv")),6)
            self.assertEqual(len(read(root/"intervals.csv")),72)
            self.assertEqual(len(read(root/"interval_summary.csv")),6)
            self.assertEqual(len(read(root/"findings.csv")),7)
            self.assertEqual(read(root/"runs.csv")[0]["source"],"original")

    def test_wrong_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"measurements.npz"
            np.savez(f,prompt="harp",seed=42,guidance=6,grid=(21,30,52),
                     sigmas=np.linspace(1,0,50))
            self.assertRaises(ValueError,suite.validate,f,"harp",123)
            self.assertEqual(len(suite.validate(f,"harp",42)),50)

    def test_launch(self):
        with patch("suite.subprocess.run") as proc:
            suite.launch(Path("job"),"a person playing a harp",123)
            env = proc.call_args.kwargs["env"]
            self.assertEqual((env["PROMPT"],env["SEED"]),("a person playing a harp","123"))
            self.assertTrue(Path(proc.call_args.args[0][1]).exists())


if __name__=="__main__":
    unittest.main()
