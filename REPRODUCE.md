# Reproducing the experiments

## Data and software

The experiments use a CUDA GPU with BF16 support. We used one 32 GB RTX 5090. The fitting stages retain large intermediate activations and need substantial host memory as well. Run each stage in a separate process. Use a new `PFA_DATA` directory whenever changing data, scores or model settings, since training and evaluation resume from existing output files.

Install one or both experiment extras in a Python environment with CUDA-enabled PyTorch. The two environments used for measurement are recorded in [environments](environments/). They share the same data layout. For the closest match, install the corresponding requirements file in each environment and use the same absolute `PFA_DATA` path. The core library needs only PyTorch and NumPy.

```bash
python -m pip install -e '.[language,vision,test]'
python -m pytest -q
export PFA_DATA="$PWD/data"
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

Model revisions and checkpoint locations are in [settings.py](platonic_fisher_atlas/settings.py). The download commands use the Hugging Face cache. Set `HF_HUB_CACHE` if it is outside the standard location. Model and dataset access is subject to the original providers' terms. We distribute dataset indices and aggregate measurements. The preparation scripts retrieve public data and reconstruct inputs locally.

## Language

```bash
set -e
for step in download prepare fit calibrate energy refine score direct fidelity; do
  python -m platonic_fisher_atlas language "$step"
done
python -m platonic_fisher_atlas language train --seeds 0 1 2
python -m platonic_fisher_atlas language evaluate --seeds 0
python -m platonic_fisher_atlas.directions
```

The manifest records row indices in the corpora formatted by [texts.py](platonic_fisher_atlas/texts.py), and article and paragraph indices in shard zero of the 20231101.en Wikipedia snapshot. You can pass `--wiki /path/to/train-00000-of-00041.parquet` to `prepare`. The Qwen3 tokenizer defines the original 128-token truncation. We decode each truncated sequence and re-encode it with the shared Qwen3.5 tokenizer. Each task contains 800 records. The following intervals are zero-based, with the upper endpoint excluded.

| Rows | Use |
|---|---|
| 0–63 and 64–127 | Two scored sets |
| 128–223 | Development evaluation |
| 224–319 | Reserved original diagnostics |
| 320–575 | Trainable gains and four disjoint comparison EFs |
| 576–671 | Confirmation evaluation |
| 672–735 and 736–799 | Confirmation fidelity only |

The training pool for MBPP also draws from the dataset's test split. We use the corpora for next-token modeling, with the answer included when present, and make no claim about results on their official benchmarks.

`fit` regresses each target feedforward input on the donor's neighboring hidden states. `calibrate` obtains the fixed coefficient for each gain from 512 generic passages and saves generic gradient targets for refinement. `energy` fits log energies on a subset of the map training passages. `refine` selects the map per layer using the within-layer distribution of squared gain gradients on a separate validation split. The directions diagnostic uses the initial ridge maps and both models' gradients in a separate process.

## Vision

```bash
set -e
for step in download prepare fit calibrate score direct fidelity; do
  python -m platonic_fisher_atlas vision "$step"
done
python -m platonic_fisher_atlas vision train --seeds 0 1 2
python -m platonic_fisher_atlas vision evaluate --seeds 0
```

`prepare` downloads CIFAR-100 and fits one 100-way linear head and one logit scale. `fit` regresses target states on donor states at aligned image positions. Both networks use 224-pixel inputs. The ten tasks are consecutive groups of ten class IDs. Development evaluation uses the official test split. The fresh samples come from unused training images. The split function excludes pixel-identical copies of any earlier example from both fresh pools.

## Confirmation

```bash
for modality in language vision; do
  for step in score direct fidelity evaluate; do
    python -m platonic_fisher_atlas "$modality" "$step" --fresh
  done
done
python summarize.py --run "$PFA_DATA"
python -m platonic_fisher_atlas.cost
```

To summarize just one run, use `python summarize.py --run "$PFA_DATA" --mode language --split development`, replacing the mode and split as needed. The development run requires training seed 0. Confirmation requires all three seeds. Without `--run` the script reads the included measurements.

`score` uses the donor and fixed target projections. `direct` computes the reference on the target separately and, in the development run, computes the factorization diagnostics. `fidelity` reports TV, relative L1 and mass ratio. Its `other_set` entry exchanges the two scored sets. The development table's EF on extra data uses four separate sets from the training pool, reported as `extra` in `factorization.json`. The order of samples in the saved score tensors is all ten tasks for the first split, then all ten for the second.

`evaluate --fresh` retains the initial scoring sets, masks and gain updates, and evaluates the resulting models on fresh examples. The new scored sets are used only for fidelity. The paired comparisons average over minibatch orders before resampling the ten tasks. Pruning is deterministic given the ranking. The merged gain vector uses the same ten dense updates across rules. For text we store changes to unit gains and for vision we store the multiplicative gains themselves.

The original measurements used several collection jobs with different BF16 batch compositions. Small numerical discrepancies can change membership near a ranking cutoff. The public implementation separates calibration from evaluation and computes the direct EF in a single evaluation stage. For validation we repeated vision fitting from the pretrained checkpoints. The classifier, transfer maps, calibration, PFA scores, direct EF and masks matched exactly on our machine. In language we verified the PFA scores and masks with the archived maps and calibration. A full language refit may differ slightly. The cost script estimates model FLOPs from the two pairs of checkpoint headers and input lengths.

## Cross-family donor

Set `PFA_DONOR=olmicro` and repeat the language stages through `fidelity`, then train and evaluate with `--seeds 0`. This uses a separate output directory. To summarize that run use `python summarize.py --run "$PFA_DATA" --mode olmicro`. The Olmicro checkpoint requires its model implementation from the pinned repository revision, which runs locally via `trust_remote_code=True`. Inspect that code before opting in. The Qwen runs do not require it. [aligned.py](platonic_fisher_atlas/aligned.py) aligns byte endpoints causally. Where no donor token has ended, the affine intercept supplies the prediction. Unset `PFA_DONOR` before the primary FLOP calculation.

The release covers the primary estimator, calibration, three interventions, transfer of directions, score decomposition, budget and sample-size curves, cross-family alignment, and model FLOPs. The earlier Qwen2.5 and Qwen3 pilot diagnostics and the alternative logit-margin and masked-token studies are separate experiments.
