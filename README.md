# Platonic Fisher Atlas

**Platonic Fisher Atlases Enable Novel Applications of the Platonic Representation Hypothesis**

Davide Wiest and Ahanaf Hasan Ariq

[Project page](https://axym.org/work/platonic-fisher-atlas/) · [Preprint](https://axym.org/work/platonic-fisher-atlas/platonic-fisher-atlas.pdf) · [Correspondence](mailto:dw@axym.org)

A Platonic Fisher Atlas (PFA) estimates the diagonal empirical Fisher of a target model's feedforward feature gains. For each new task, the donor supplies hidden states. An affine map predicts the target layer input, and fixed target projections recover feature activations. Each feature's mean activation energy is multiplied by a calibration coefficient fitted on generic examples. The target model supplies gradients during calibration. Scoring a new task requires neither a target model forward pass nor target gradients on the task examples.

The paper studies Qwen3.5 Base 0.8B to 4B, DINOv3 ViT-S/16 to ViT-L/16, and an alternative Olmicro-450M donor. We evaluate the same scores for pruning, sparse gain training and model merging. Similar errors in relative sensitivity can conceal substantial differences in accuracy after pruning.

## Read the results

Run `python summarize.py` with NumPy installed to recompute the comparisons from the per-task measurements in [results](results/). No models or datasets are needed. The development split corresponds to the main tables. The confirmation split uses separate examples and three minibatch permutations.

## Use the estimator

Install the core with `python -m pip install -e .`. The following CPU example starts with generic calibration statistics and transferred activation energies. Both tensors use axes example, target layer, target feature.

```python
import torch
from platonic_fisher_atlas import Atlas, select

# Illustrative statistics for one layer and three feature gains.
energies = torch.tensor([[[1.0, 4.0, 1.0]], [[3.0, 1.0, 2.0]]])
squared_gradients = torch.tensor([[[2.0, 2.0, 1.0]], [[6.0, 1.0, 2.0]]])
atlas = Atlas.fit(energies, squared_gradients)
transferred = torch.tensor([[[2.0, 1.0, 4.0]], [[3.0, 2.0, 1.0]]])
diagonal = atlas.estimate(transferred)
prune = select(diagonal, 1 / 3, largest=False)
print(diagonal, prune)
```

[core.py](platonic_fisher_atlas/core.py) implements the mean of per-example ratios, the energy floor and all three interventions' selection or weighting rules. The energy of a text is the sum of squared activations over valid input positions divided by the squared number of prediction targets. The squared gain gradient includes cross-position terms. `gain_statistics` expects derivatives of the summed loss, before averaging. Aggregating gradients across examples before squaring would change the target.

## Run the experiments

See [REPRODUCE.md](REPRODUCE.md) for environments, data sources, split definitions, compute requirements, end-to-end commands, and the optional cross-family experiment. Use `python -m pip install -e '.[test]'` and `python -m pytest -q` for the CPU tests.

## Citation

```bibtex
@misc{wiest2026platonic,
  author = {Wiest, Davide and Ariq, Ahanaf Hasan},
  title  = {{Platonic Fisher Atlases Enable Novel Applications
             of the Platonic Representation Hypothesis}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://axym.org/work/platonic-fisher-atlas/platonic-fisher-atlas.pdf}
}
```
