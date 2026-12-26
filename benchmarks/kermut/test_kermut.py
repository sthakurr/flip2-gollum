"""Small CPU checks against the reproduce ExactGP on synthetic frozen features."""
import json
import tempfile
import unittest
from pathlib import Path

import gpytorch
import numpy as np
import torch
from botorch.acquisition.analytic import UpperConfidenceBound

from gollum.kermut.features import MODEL, EMBEDDING_DIM, CandidateIDs, assay_reference, digest, encode
from gollum.kermut.model import KermutGP


class TestKermut(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cache = Path(self.tmp.name)
        wt = "ACDE"
        pool = ["ACAE", "ACDF", "CCDE", "ACDE", "ACFE", "CCDF", "CDDF", "ACDE".replace("A", "F")]
        (cache / "manifest.json").write_text(json.dumps({
            "model": MODEL, "version": 2, "reference": wt, "fingerprint": "fixture", "pool_hash": digest(pool),
        }))
        rng = np.random.default_rng(701)
        for key, array in {
            "coords": rng.normal(size=(4, 3)),
            "probs": rng.dirichlet(np.ones(20), size=4),
            "embeddings": rng.normal(scale=.02, size=(8, EMBEDDING_DIM)),
            "scores": rng.normal(size=8),
        }.items():
            np.save(cache / f"{key}.npy", array.astype(np.float32))
        np.save(cache / "tokens.npy", encode(pool, wt))
        self.x = torch.from_numpy(CandidateIDs(str(cache)).featurize(pool))
        self.y = torch.tensor([0.2, 1.4, -0.5, 0.3])[:, None].double()
        self.cache = str(cache)

    def test_upstream(self):
        for name in ("full", "constant_mean", "structure_only", "sequence_only"):
            with self.subTest(name=name):
                model = KermutGP(self.x[:4], self.y, self.cache, "kermut_" + name,
                                 n_steps=2, chunk_size=2)
                model.fit()
                pool = self.x[4:]
                # Independent prediction path: upstream ExactGP with a small joint covariance.
                packed = model._pack(pool)
                with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
                    ref = model.gp(packed)
                    noisy = model.gp.likelihood(ref)
                    kernel = model.gp.forward(packed).covariance_matrix
                    torch.testing.assert_close(model._cross(packed, packed), kernel)
                    torch.testing.assert_close(model._cross(packed, packed, diag=True),
                                               kernel.diagonal(), atol=2e-5, rtol=2e-5)
                    for noise, expected in [(False, ref), (True, noisy)]:
                        mean, var = model.predict(pool, observation_noise=noise)
                        torch.testing.assert_close(mean[:, 0].float(),
                            expected.mean * model.scale + model.offset, atol=2e-5, rtol=2e-5)
                        torch.testing.assert_close(var[:, 0].float(),
                            expected.variance * model.scale**2, atol=2e-5, rtol=2e-5)
                    for beta in [0., 1., 2., 5.]:
                        ucb = UpperConfidenceBound(model, beta=beta)
                        scores = ucb(pool[:, None, :])
                        truth = model.offset + model.scale * (ref.mean + (beta * ref.variance).sqrt())
                        torch.testing.assert_close(scores.float(), truth, rtol=2e-5, atol=2e-5)

    def test_ired_reference(self):
        fasta = Path(__file__).parent / "references/ired.fasta"
        polymer = "".join(fasta.read_text().splitlines()[1:])
        self.assertEqual(len(polymer), 291)
        self.assertEqual(polymer[-2:], "SA")
        self.assertEqual(assay_reference(fasta, [polymer]), polymer)
        self.assertEqual(assay_reference(fasta, [polymer[:-1]]), polymer[:-1])
        with self.assertRaises(ValueError):
            encode([polymer[:-2]], assay_reference(fasta, [polymer[:-2]]))

    def test_reference_backbones(self):
        from Bio.PDB import PDBParser
        from Bio.SeqUtils import seq1
        from benchmarks.kermut.run import HERE, STRUCTURES
        from gollum.kermut.features import aligned_structure

        for enzyme, (entry, chain) in STRUCTURES.items():
            with self.subTest(entry=entry):
                pdb = Path("data/kermut/structures") / f"{entry}.pdb"
                if not pdb.exists():
                    self.skipTest(f"Download {entry} to test its residue mapping")
                fasta = HERE / "references" / f"{'amylase' if enzyme == 'aa' else enzyme}.fasta"
                polymer = "".join(fasta.read_text().splitlines()[1:])
                ref = polymer[:-1] if enzyme == "ired" else polymer
                first = {"aa": 4, "trpb": 2}.get(enzyme, 1)
                changed = np.arange(len(ref)) >= first - 1
                output = Path(self.tmp.name) / "wt.pdb"
                observed, mapping, ca = aligned_structure(pdb, chain, ref, changed, output)
                self.assertEqual(observed, ref[first - 1:])
                np.testing.assert_array_equal(mapping[changed], np.arange(len(observed)))
                parser = PDBParser(QUIET=True)
                original = parser.get_structure("original", pdb)[0][chain]
                saved = parser.get_structure("backbone", output)[0][chain]
                self.assertEqual("".join(seq1(r.resname) for r in saved), observed)
                for j, residue in enumerate(saved):
                    index = first + j
                    source = original[("H_C3Y", 166, " ")] if enzyme == "amie" and index == 166 else original[index]
                    np.testing.assert_array_equal(ca[j], source["CA"].coord)
                    for atom in ("N", "CA", "C", "O"):
                        np.testing.assert_array_equal(source[atom].coord, residue[atom].coord)

    def test_invalid_pool(self):
        with self.assertRaises(ValueError):
            CandidateIDs(self.cache).featurize(["AAAA"])
        with self.assertRaises(ValueError):
            encode(["ACC"], "ACDE")
