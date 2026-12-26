# Kermut in Phase 1

All benchmark arms use EvolutionaryScale ESM-C 600M. Kermut freezes the
backbone. Joint MutPool trains LoRA adapters with the GP.

Run from the repository root with `PYTHONPATH=src:.`. The runner reads the
existing joint mutation-pooling YAMLs in `configs/flip2_arms/mutpool`.
Dataset names and pool paths are in [landscapes.yaml](landscapes.yaml).

## Reference inputs

The FASTAs are in `benchmarks/kermut/references`. Store unmodified reference structures
under `data/kermut/structures` (ignored by Git).

| Landscape | Default structure | Reference mapping |
| --- | --- | --- |
| iRED | [5OCM](https://www.rcsb.org/structure/5OCM) B | The full RCSB FASTA contains 291 residues. The assay and chain B cover 1–290. Only the verified 5OCM sequence permits omission of terminal Ala291 for 290-residue inputs. |
| Alpha-amylase | [1UA7](https://www.rcsb.org/structure/1UA7) A | Supplied assay FASTA. Positions 4–425 are resolved. Seven template identities are replaced on the original backbone for ProteinMPNN conditioning. |
| TrpB, both pools | [8VHH](https://www.rcsb.org/structure/8VHH) A | Chain A covers 2–389 exactly. Met1 is invariant and unresolved. Remove the resolved expression tag Leu390. All 4 and 20 variable sites respectively have coordinates. |
| AMIE | [2UXY](https://www.rcsb.org/structure/2UXY) A | All 341 positions are resolved. Map C3Y166 to its deposited MODRES parent Cys for backbone-only export. |
| Bgl3 activity | ProteinGym `Q59976_STRSQ.pdb` A | All 501 reference positions map exactly. |
| RgDAAO activity | ProteinGym `OXDA_RHOTO.pdb` A | All 364 reference positions map exactly. |

For iRED, the 290-residue reference matches all mutation annotations in
`ired/wholeset.csv`. The same residue range is used for ESM-C, masked scores
and the structural kernel. Chain B numbering maps directly to FLIP2.

For `bgl3_activity` and `rgdaao_activity`, use the corresponding PDBs from
[ProteinGym v1.3](https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip)
and the assay sequences from its [substitution metadata](https://github.com/OATML-Markslab/ProteinGym/blob/main/reference_files/DMS_substitutions.csv).
The runner uses the original ten seed designs in
`results/enzyme_initial_points/<dataset>.json`. Each seed must provide 96
`predefined_points` in the eligible pool and the matching `original_indices`.
The BO runs use the same ordered activity CSVs as the existing LoRA arms.

## Prepare once per pool

Use the same `esm` SDK and ESM-C 600M weights as joint MutPool. Use
ProteinMPNN at the revision specified by `MPNN_REV` in
`src/gollum/kermut/features.py`, with the vanilla weights available.

```bash
export PYTHONPATH=src:.
mkdir -p data/kermut/structures
for id in 1UA7 5OCM 8VHH 2UXY; do
    curl -fsSL "https://files.rcsb.org/download/${id}.pdb" -o "data/kermut/structures/${id}.pdb"
done
python benchmarks/kermut/run.py prepare ired_many --mpnn /path/to/ProteinMPNN
```

The default cache is `embeddings_cache/kermut/<dataset>`. Its manifest
records the input order, effective WT, chain, checksums and preprocessing time.
Use `--reuse DIR` for a matching ESM-C cache on the same filesystem.
Use `--sequence-only` with a separate cache for the sequence ablation when
structure inputs are unavailable.

## Matched runs

```bash
python -m unittest benchmarks.kermut.test_kermut
python benchmarks/kermut/run.py run ired_many --arm kermut_full --seed 0 --config-only
python benchmarks/kermut/run.py run ired_many --arm kermut_full --seed 0 --beta 1
```

The runner writes the configuration and original initial row IDs under
`results/kermut/<dataset>/bo/beta_<beta>/<arm>/seed_<seed>/`.
Omitting `--config-only` starts training. Use seeds 0–2 for the pilot before
expanding to 0–9. The five arms are `kermut_full`, `kermut_constant_mean`,
`kermut_structure_only`, `kermut_sequence_only`, `joint_esmc`.
The pilot compares Kermut-Full, Kermut-Constant-Mean and joint ESM-C across three seeds (nine live runs).
Use `--beta` values 0, 1, 2 and 5 for the UCB sweep. Zero ranks by mean.

Each model selects its own batches after the shared initial design. Calibration
uses predictions on each newly selected batch before its labels enter training.
The per-round `results.csv` uses noisy predictive variance for calibration and latent variance for UCB.

For example, with the TrpB four-site features prepared, this shell loop
runs the first three seeds sequentially. Use the same seeds and pool for
the joint ESM-C control. The output path encodes the arm, beta and seed.

```bash
for seed in 0 1 2; do
    for arm in kermut_full kermut_constant_mean joint_esmc; do
        python benchmarks/kermut/run.py run trpb_4site --arm "$arm" --seed "$seed" --beta 1
    done
done
```

## Reproduction details

The vendored kernel and ExactGP are pinned in `src/gollum/kermut/_upstream.py`
to the upstream reproduce branch. The adapter handles WT rows, injects the
kernel directly, and computes exact marginal posterior moments in blocks.
The CPU tests compare those moments and acquisition scores with the vendored
ExactGP on synthetic features. Real feature extraction requires the model weights.
The structure-only ablation uses a constant mean. Upstream `kermut_no_g`
retains the zero-shot mean. The sequence-only arm follows
`kermut_no_m_constant_mean`. ESM-C features are 1,152-dimensional final-layer residue means
excluding special tokens. The mean covariate sums masked WT log odds over
substitutions. The full GP learns the zero-shot slope and intercept. Kernel
parameters use softplus, with the initial raw mixture parameter 0.5 passed
through a sigmoid. Standard BoTorch UCB uses mean + sqrt(beta) times latent SD.
Each fit standardizes the observed labels, uses AdamW for 150 steps at 0.1
with a Half-Cauchy noise prior of scale 0.1, and transforms predictions back
to the pipeline's target scale.
