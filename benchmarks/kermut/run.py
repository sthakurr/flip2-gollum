"""Prepare frozen features or materialize one matched benchmark arm and call train.py."""
import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

from gollum.kermut.features import MODEL, prepare, read_manifest, load_pool, digest

HERE = Path(__file__).resolve().parent
LANDSCAPES = yaml.safe_load((HERE / "landscapes.yaml").read_text())
STRUCTURES = {"aa": ("1UA7", "A"), "ired": ("5OCM", "B"),
              "trpb": ("8VHH", "A"), "amie": ("2UXY", "A"),
              "bgl3": ("Q59976_STRSQ", "A"), "rgdaao": ("OXDA_RHOTO", "A")}
ARMS = ("kermut_full", "kermut_constant_mean", "kermut_structure_only", "kermut_sequence_only",
        "joint_esmc")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run"):
        sub = commands.add_parser(action)
        sub.add_argument("dataset", choices=LANDSCAPES)
        sub.add_argument("--file", type=Path, help="Override the phase-1 CSV")
        sub.add_argument("--cache", type=Path)
        if action == "prepare":
            sub.add_argument("--fasta", type=Path, help="Override the benchmark reference FASTA")
            sub.add_argument("--pdb", type=Path)
            sub.add_argument("--chain")
            sub.add_argument("--mpnn", type=Path, help="Pinned checkout or matching raw NPZ")
            sub.add_argument("--reuse", type=Path, help="Compatible frozen ESM-C cache")
            sub.add_argument("--batch-size", type=int, default=4)
            sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
            sub.add_argument("--sequence-only", action="store_true")
        else:
            sub.add_argument("--arm", choices=ARMS, required=True)
            sub.add_argument("--seed", type=int, choices=range(10), default=0)
            sub.add_argument("--beta", type=float, choices=[0., 1., 2., 5.], default=1.)
            sub.add_argument("--initial-log", type=Path, help="Original seed log with selected row IDs")
            sub.add_argument("--output", type=Path, default=Path("results/kermut"))
            sub.add_argument("--config-only", action="store_true")
    return p


def initial_points(data, model_name, seed, source=None):
    """Match the token baseline in the filtered pool, then recover original row IDs."""
    import re
    y = torch.tensor(data.target.to_numpy(), dtype=torch.double)
    eligible = torch.where(y <= y.median())[0]
    if source:
        with source.open() as f:
            line = next(line for line in f if line.startswith("Selected ") and ": [" in line)
        ids = ast.literal_eval(re.sub(r"np.int64\((\d+)\)", r"\1", line.split(":", 1)[1]))
        local = {v: i for i, v in enumerate(eligible.tolist())}
        points = [local[j] for j in ids]
    else:
        from gollum.initialization.initializers import SobolInitializer
        from gollum.featurization.text import get_tokens
        x = get_tokens(data.sequence.tolist(), model_name=model_name, device="cpu")
        points, _ = SobolInitializer(n_clusters=96, seed=seed).fit(
            torch.from_numpy(x).double()[eligible])
        ids = eligible[points].tolist()
    if len(ids) != 96 or len(set(ids)) != 96:
        raise ValueError("Expected 96 unique initial IDs")
    return list(map(int, points)), list(map(int, ids))


def configuration(args, path, cache, out):
    templates = Path("configs/flip2_arms/mutpool")
    cfg = yaml.safe_load(next(templates.glob("llmphi_esmc_mutpool.yaml")).read_text())
    model = cfg["data"]["init_args"]["featurizer"]["init_args"]["model_name"]
    if model != MODEL:
        raise ValueError(f"Expected the ESM-C control to use {MODEL}")
    data = cfg["data"]["init_args"]
    data.update(data_path=str(path), test_path=None)
    cfg.update(seed=args.seed, name=f"{args.dataset}_{args.arm}", phase1_iters=5,
               phase2_iters=0, results_dir=str(out))
    cfg["acquisition"]["init_args"]["beta"] = args.beta
    if args.arm.startswith("kermut_"):
        data["featurizer"] = {"class_path": "gollum.kermut.features.CandidateIDs",
                              "init_args": {"cache_dir": str(cache)}}
        cfg["surrogate_model"] = {"class_path": "gollum.kermut.model.KermutGP",
            "init_args": {"cache_dir": str(cache), "variant": args.arm}}
        cfg["bo"]["init_args"].pop("finetune_start_iter", None)
    # The historical initial design uses ESM-C token-space Sobol. Its row IDs
    # must be shared across representations; Sobol on a row ID would differ.
    inputs = pd.read_csv(path)
    pool = load_pool([path])
    if args.arm.startswith("kermut_"):
        meta = read_manifest(cache)
        if meta.get("model") != MODEL or meta.get("version") != 2:
            raise ValueError("Prepare a fresh Kermut cache with ESM-C 600M")
        if meta["pool_hash"] != digest(pool):
            raise ValueError("Feature order differs from input split")
    if args.dataset in ("bgl3_activity", "rgdaao_activity") and not args.initial_log:
        # Use the exact seed designs of the existing enzyme benchmark.
        manifest = Path("results/enzyme_initial_points") / f"{args.dataset}.json"
        design = json.loads(manifest.read_text())[str(args.seed)]
        points, ids = design["predefined_points"], design["original_indices"]
        eligible = torch.where(torch.as_tensor(inputs.target.values) <= torch.as_tensor(inputs.target.values).median())[0]
        if len(points) != 96 or len(set(ids)) != 96 or eligible[points].tolist() != ids:
            raise ValueError("Initial IDs differ from the matched enzyme pool")
    else:
        points, ids = initial_points(inputs, model, args.seed, args.initial_log)
    data["initializer"]["init_args"].update(method="predefined", predefined_points=points)
    plan = {"backbone": MODEL, "seed": args.seed, "initial": ids, "pool_hash": digest(pool),
            "train_rows": len(inputs)}
    return cfg, plan


def main():
    args = parser().parse_args()
    path = args.file or Path("data/flip2") / LANDSCAPES[args.dataset]
    cache = args.cache or Path("embeddings_cache/kermut") / args.dataset
    if args.action == "prepare":
        enzyme = args.dataset.split("_")[0]
        reference = "amylase" if enzyme == "aa" else enzyme
        if args.fasta is None:
            args.fasta = HERE / "references" / f"{reference}.fasta"
        if enzyme in STRUCTURES and not args.sequence_only and args.pdb is None:
            entry, chain = STRUCTURES[enzyme]
            args.pdb = Path("data/kermut/structures") / f"{entry}.pdb"
            args.chain = args.chain or chain
        manifest = prepare([path], args.fasta, cache, args.pdb, args.chain, args.mpnn,
                           args.batch_size, args.device, args.reuse,
                           args.sequence_only)
        print(cache, manifest["fingerprint"], manifest["preprocess_seconds"])
        return
    out = args.output / args.dataset / "bo" / f"beta_{args.beta:g}" / args.arm / f"seed_{args.seed}"
    cfg, initial = configuration(args, path, cache, out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.csv").exists():
        raise FileExistsError(f"Results already exist in {out}; use another --output")
    (out / "initial.json").write_text(json.dumps(initial, indent=2))
    config_file = out / "benchmark.yaml"
    config_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(config_file, flush=True)
    if not args.config_only:
        subprocess.run([sys.executable, "train.py", "--config", str(config_file)],
                       env={**os.environ, "WANDB_MODE": "disabled"}, check=True)


if __name__ == "__main__":
    main()
