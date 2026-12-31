# Task-level results

The four methods are `pfa`, `direct` (direct EF), `generic` (generic EF) and `product` (generic activation energies times the fitted coefficients). The latter two induce identical uniform averaging in merging.

- `fidelity` gives ten rows of total variation, relative L1 and estimated-to-reference mass ratio, averaged over both reference sets. The `direct` row uses a separate 64-example set. The development comparison averages over four such sets, while confirmation exchanges the two new sets.
- `prune`, `sparse` and `merge` give next-token loss in nats for language and pairs of classification loss in nats and accuracy in percent for vision. Each task contributes equally.
- In the development files, each application contains ten task rows, after averaging the two pruning masks where relevant. In the confirmation files the outer dimension indexes the two pruning masks (one for a task-independent rule) or the three minibatch seeds, followed by task and metric.
- `baseline` gives the original model and the model trained on all gains. In confirmation, `dense` contains one set of task measurements for each seed.
- Language rows follow MBPP, TOFU, SST-2, MNLI, AG News, Alpaca, PubMedQA, XNLI-de, WMDP-bio and Wikipedia. Vision rows use consecutive groups of ten CIFAR-100 class IDs.

`python summarize.py` reports PFA improvements as positive values for lower language loss or higher image accuracy. The paired intervals resample task means 20,000 times and condition on the trained models and evaluated tasks. They do not measure transfer to unseen tasks or changes of model family.
