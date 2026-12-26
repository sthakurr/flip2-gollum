"""Offline covariates for fixed, substitution-only candidate pools; no fitness input."""
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
import sys

import numpy as np
import torch

from gollum.featurization.base import Featurizer

AA = "ACDEFGHIKLMNPQRSTVWY"
MODEL = "EvolutionaryScale/esmc-600m-2024-12"
EMBEDDING_DIM = 1152
MPNN_REV = "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"
IRED_5OCM_SHA256 = "aee0c1c5b683a97960f107e0594550e294f300f1bb0cf4ed8b3fd1cecd8d220a"


def assay_reference(fasta, sequences):
    lines = Path(fasta).read_text().strip().splitlines()
    if not lines or not lines[0].startswith(">") or any(s.startswith(">") for s in lines[1:]):
        raise ValueError("Supply one verified WT FASTA record")
    reference = "".join(lines[1:]).upper()
    # FLIP2 iRED and 5OCM chain B both end at Ser290. The deposited
    # polymer includes an additional Ala291 absent from the assay.
    if (hashlib.sha256(reference.encode()).hexdigest() == IRED_5OCM_SHA256
            and all(len(s) == 290 for s in sequences)):
        return reference[:290]
    return reference


def encode(sequences, reference):
    if not reference or set(reference) - set(AA):
        raise ValueError("Require an explicit canonical wild-type sequence")
    if any(len(s) != len(reference) for s in sequences):
        raise ValueError("Substitutions only: unequal lengths, indels or missing residues")
    lookup = np.full(256, 255, np.uint8)
    lookup[list(AA.encode())] = np.arange(20)
    ids = lookup[np.frombuffer("".join(sequences).encode("ascii"), np.uint8)]
    if (ids == 255).any():
        raise ValueError("Sequences must use the standard 20 amino acids")
    return ids.reshape(-1, len(reference))


def load_pool(files):
    sequences = []
    for path in files:
        with open(path) as f:
            sequences.extend(row["sequence"] for row in csv.DictReader(f))
    if not sequences or len(sequences) != len(set(sequences)):
        raise ValueError("Provide a nonempty, unique pool, including each split exactly once")
    return sequences


def digest(sequences):
    return hashlib.sha256("\n".join(sequences).encode()).hexdigest()


def read_manifest(directory):
    with open(Path(directory) / "manifest.json") as f:
        return json.load(f)


class CandidateIDs(Featurizer):
    """Preserve sequence ordering through the data module and any split."""
    def __init__(self, cache_dir: str):
        self.representation = "kermut_ids"
        self.cache_dir = cache_dir

    def featurize(self, data):
        sequences = list(data)
        if digest(sequences) != read_manifest(self.cache_dir)["pool_hash"]:
            raise ValueError("Kermut cache and candidate order differ. Rebuild for train plus test.")
        self._output_dim = 1
        return np.arange(len(sequences), dtype=np.float64)[:, None]


def aligned_structure(pdb, chain_id, reference, changed, output):
    """Require an unambiguous mapping of every substitution to a WT backbone."""
    from Bio import Align
    from Bio.PDB import PDBParser, PDBIO, Select
    from Bio.SeqUtils import seq1, seq3

    model = PDBParser(QUIET=True).get_structure("reference", pdb)[0]
    chain = model[chain_id]
    # Exclude resolved expression tags before alignment and PDB export.
    records = Path(pdb).read_text().splitlines()
    for line in records:
        if line.startswith("SEQADV") and "EXPRESSION TAG" in line:
            _, _, name, label, number = line.split()[:5]
            key = (" ", int(number), " ")
            if label == chain_id and key in chain and chain[key].resname == name:
                chain.detach_child(key)
    # The AMIE crystal contains a covalent adduct at Cys166. Use the
    # deposited parent identity only when the MODRES annotation confirms it.
    if ("H_C3Y", 166, " ") in chain and chain_id == "A":
        if any(line.split()[:6] == ["MODRES", "2UXY", "C3Y", "A", "166", "CYS"] for line in records):
            cysteine = chain[("H_C3Y", 166, " ")]
            cysteine.id = (" ", 166, " ")
            cysteine.resname = "CYS"
    residues = [r for r in chain if r.id[0] == " "]
    observed = "".join(seq1(r.resname) for r in residues)
    if not observed or set(observed) - set(AA):
        raise ValueError("Empty chain or unrecognized residues")
    aligner = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-3,
                                    open_gap_score=-6, extend_gap_score=-1)
    alignments = aligner.align(reference, observed)
    if len(alignments) != 1:
        raise ValueError("Ambiguous WT/chain mapping; supply an aligned WT structure")
    positions = alignments[0].indices
    mapping = np.full(len(reference), -1, dtype=int)
    mismatches = {}
    for i, j in positions.T:
        if j < 0:
            continue
        if i < 0:
            raise ValueError("Unmatched chain insertion; verify construct")
        if reference[i] != observed[j]:
            mismatches[i + 1] = observed[j] + reference[i]
        mapping[i] = j
    if mismatches:
        # 1UA7 is an engineered construct. Only accept the explicitly audited
        # template + assay pair and rethread its backbone for WT conditioning.
        known = {105: "FS", 126: "QP", 142: "LS", 163: "ED", 214: "AV", 254: "SV", 356: "QN"}
        if (chain_id != "A" or mismatches != known or
                hashlib.sha256(reference.encode()).hexdigest() !=
                "6f4349a85efa628251af65519800eb4f0c198e41158e71f37a271cc357ceccf8" or
                not np.array_equal(mapping[3:], np.arange(422)) or
                any(r.id[1] != i for i, r in enumerate(residues, 4)) or
                not Path(pdb).read_bytes().startswith(b"HEADER") or
                b"1UA7" not in Path(pdb).read_bytes().splitlines()[0]):
            raise ValueError(f"WT/chain substitutions require review: {sorted(mismatches)}")
        for pos in mismatches:
            residues[mapping[pos - 1]].resname = seq3(reference[pos - 1]).upper()
        observed = reference[3:]
    missing = np.flatnonzero((mapping < 0) & changed)
    if len(missing):
        raise ValueError(f"Missing structure at variable positions {(missing + 1).tolist()}")
    for r in residues:
        if any(atom not in r for atom in ("N", "CA", "C", "O")):
            raise ValueError(f"Incomplete backbone at {r.id}; supply a complete WT model")
    # ProteinMPNN otherwise inserts padding at gaps in PDB residue numbering.
    class ChainOnly(Select):
        def accept_residue(self, residue):
            return residue.id[0] == " "

        def accept_atom(self, atom):
            return atom.name in ("N", "CA", "C", "O") and atom.altloc in (" ", "A")

    for number, residue in enumerate(residues, 1):
        chain.detach_child(residue.id)
        residue.id = (" ", number, " ")
        chain.add(residue)
    writer = PDBIO()
    writer.set_structure(chain)
    writer.save(str(output), ChainOnly())
    return observed, mapping, np.array([r["CA"].coord for r in residues])


def process_mpnn(path, observed):
    with np.load(path) as raw:
        tokens = raw["S"].reshape(-1, len(observed))
        expected = np.array([AA.index(a) for a in observed])
        if not np.all(tokens == expected):
            raise ValueError("ProteinMPNN sequence and selected PDB chain disagree")
        log_p = raw["log_p"]
        if log_p.shape != (10, len(observed), 21):
            raise ValueError(f"Unexpected ProteinMPNN shape: {log_p.shape}")
        # Upstream averages log probabilities, drops X, and does not renormalize.
        return np.exp(log_p.mean(axis=0))[:, :20].astype(np.float32)


def structure_features(reference, changed, pdb, chain, mpnn, work):
    observed, mapping, ca = aligned_structure(pdb, chain, reference, changed, work / "wt.pdb")
    if mpnn.is_dir():
        rev = subprocess.check_output(["git", "-C", str(mpnn), "rev-parse", "HEAD"], text=True).strip()
        if rev != MPNN_REV:
            raise ValueError(f"Expected ProteinMPNN at {MPNN_REV}")
        subprocess.run([sys.executable, str(mpnn / "protein_mpnn_run.py"),
                        "--pdb_path", str(work / "wt.pdb"), "--out_folder", str(work),
                        "--model_name", "v_48_020", "--conditional_probs_only", "1",
                        "--num_seq_per_target", "10", "--batch_size", "1", "--seed", "37"],
                       check=True)
        mpnn = work / "conditional_probs_only/wt.npz"
    probs = process_mpnn(mpnn, observed)
    # Missing invariant positions never enter the sum. Store finite placeholders
    # and retain the explicit mapping. A changed site with a gap is rejected.
    valid = mapping >= 0
    coords = np.zeros((len(reference), 3), np.float32)
    p = np.full((len(reference), 20), 1 / 20, np.float32)
    coords[valid], p[valid] = ca[mapping[valid]], probs[mapping[valid]]
    if not np.isfinite(coords).all() or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Invalid coordinates or conditional probabilities")
    return coords, p, mapping


@torch.no_grad()
def esm_features(sequences, reference, tokens, wt, output, batch_size, device, reuse=None):
    """ESM-C 600M residue means and additive masked WT log odds."""
    from gollum.featurization.text import get_model_and_tokenizer, esmc_pool

    model, tokenizer = get_model_and_tokenizer(MODEL, device=device)
    model.eval().requires_grad_(False)
    device = model.device
    length = len(reference)
    shape = (len(sequences), EMBEDDING_DIM)
    if reuse:
        embeddings = np.load(reuse, mmap_mode="r")
        if embeddings.shape != shape:
            raise ValueError("Unexpected frozen ESM-C embedding shape")
    else:
        embeddings = np.lib.format.open_memmap(output / "embeddings.npy", mode="w+",
                                               dtype="float32", shape=shape)
    wt_ids = tokenizer([reference], return_tensors="pt")["input_ids"].to(device)
    aa_ids = torch.tensor(tokenizer.convert_tokens_to_ids(list(AA)), device=device)
    expected = aa_ids[torch.as_tensor(wt, device=device).long()]
    if wt_ids.shape != (1, length + 2) or not torch.equal(wt_ids[0, 1:-1], expected):
        raise ValueError("ESM-C tokens do not align with the reference")
    log_odds = np.zeros((length, 20), np.float32)
    # Only sites that occur in the pool contribute to the additive masked score.
    sites = np.flatnonzero((tokens != wt).any(0))
    for start in range(0, len(sites), batch_size):
        positions = torch.tensor(sites[start:start + batch_size], device=device)
        masked = wt_ids.to(device).repeat(len(positions), 1)
        rows = torch.arange(len(positions), device=device)
        masked[rows, positions + 1] = tokenizer.mask_token_id
        logits = model(sequence_tokens=masked).sequence_logits[rows, positions + 1].float()[:, aa_ids]
        log_odds[positions.cpu().numpy()] = (
            logits - logits[rows, torch.as_tensor(wt, device=device).long()[positions]][:, None]
        ).cpu().numpy()
    scores = np.zeros(len(sequences), np.float32)
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        if not reuse:
            ids = wt_ids.repeat(len(batch), 1)
            ids[:, 1:-1] = aa_ids[torch.as_tensor(tokens[start:start + len(batch)], device=device).long()]
            reps = model(sequence_tokens=ids).embeddings
            pooled = esmc_pool(reps.float(), ids != tokenizer.pad_token_id, "average")
            embeddings[start:start + len(batch)] = pooled.cpu().numpy()
        scores[start:start + len(batch)] = log_odds[
            np.arange(length), tokens[start:start + len(batch)]].sum(1)
    if not np.isfinite(scores).all() or not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite frozen features")
    np.save(output / "scores.npy", scores)
    np.save(output / "masked_log_odds.npy", log_odds)


def prepare(files, fasta, cache, pdb=None, chain=None, mpnn=None,
            batch_size=4, device="cpu", reuse=None, sequence_only=False):
    """Write one atomic feature directory for all seeds. Labels never enter the cache."""
    start = time.perf_counter()
    sequences = load_pool(files)
    reference = assay_reference(fasta, sequences)
    tokens = encode(sequences, reference)
    wt = encode([reference], reference)[0]
    key = {"pool_hash": digest(sequences), "reference": reference, "model": MODEL,
           "sequence_only": sequence_only, "chain": chain, "version": 2}
    if sequence_only and any((pdb, chain, mpnn)):
        raise ValueError("Choose sequence-only preprocessing or provide the complete reference inputs")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not sequence_only and not (pdb and chain and mpnn):
        raise ValueError("Structure arms require --pdb, --chain and --mpnn")
    for tag, path in [("pdb", pdb), ("mpnn", mpnn)]:
        if path:
            path = Path(path)
            if path.is_dir():
                path = path / "vanilla_model_weights/v_48_020.pt"
            with path.open("rb") as source:
                checksum = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    checksum.update(block)
                key[tag] = checksum.hexdigest()
    key["fingerprint"] = digest([json.dumps(key, sort_keys=True)])
    cache = Path(cache)
    if (cache / "manifest.json").exists():
        if read_manifest(cache)["fingerprint"] != key["fingerprint"]:
            raise ValueError("Incompatible existing feature directory; use a new cache path")
        return read_manifest(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        folder = Path(tmp)
        np.save(folder / "tokens.npy", tokens)
        if not sequence_only:
            coords, probs, mapping = structure_features(reference, (tokens != wt).any(0),
                                                       pdb, chain, Path(mpnn), folder)
            np.save(folder / "coords.npy", coords)
            np.save(folder / "probs.npy", probs)
            np.save(folder / "mapping.npy", mapping)
        if reuse:
            old = read_manifest(reuse)
            if any(old.get(k) != key.get(k) for k in ("pool_hash", "model", "version", "reference")):
                raise ValueError("Existing ESM cache is incompatible")
            os.link(Path(reuse) / "embeddings.npy", folder / "embeddings.npy")
        esm_features(sequences, reference, tokens, wt, folder, batch_size, device,
                     reuse and folder / "embeddings.npy")
        key["preprocess_seconds"] = time.perf_counter() - start
        (folder / "manifest.json").write_text(json.dumps(key, indent=2))
        folder.rename(cache)
    return key
