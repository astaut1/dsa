# Physics-informed GNN detection of false data injection attacks (IEEE 14-bus)

A graph neural network that detects false data injection attacks (FDIAs) on the IEEE 14-bus power system. Each bus gets a physics-derived feature, the AC power-flow residual, computed from the bus admittance matrix. The project also tests how much of the detector's performance comes from that feature rather than from the network.

Demo at:https://astaut1.github.io/fdia-detector/

## Summary of findings

| Finding | Result |
|---|---|
| 4-class detection (Normal, Random FDI, General FDI, Load Redistribution) | Macro-F1 about 0.99 on a 20% test split |
| Feature ablation (seen-attack recall) | Electrical features only: 39.2%. Residual only: 97.0%. Both: 96.7% |
| Held-out attack category (Load Redistribution never seen in training) | 413 of 413 detected, 0 of 2766 normal samples flagged |
| Calibration | A raw residual matches a z-scored residual, so no trusted baseline period is needed |
| Physics as a training loss | A gated loss collapsed the model to one class (reward hacking). Making the residual an input feature fixed it |

The main conclusion is that the residual feature carries almost all the signal. Under this threat model the residual at a bus equals the size of the injected perturbation exactly, so the held-out result follows from the feature and does not show that the network learned a general notion of attack.

## Threat model

- Attacks change only the **reported** active and reactive power. True voltage and angle, from the solved power flow, are never attacked.
- Three attack types, following the formulations in the PIGTN paper: Random FDI (1 to 4 buses), General FDI (one shared sign and magnitude draw per sample), and Load Redistribution (total load conserved, per-bus shift capped at 20%).
- Normal load variation is correlated across buses through a shared diurnal driver, after Boyaci et al.

An attacker who also falsifies voltage and angle consistently produces zero residual, and no residual-based check can see that. This is a structural limit of the approach.

## How the feature works

For each sample, the physics-implied injection is computed from true voltage and the admittance matrix:

```
S_calc = V * conj(Ybus @ V) * sn_mva
residual_i = | S_calc_i - (-reported_i) |   (P and Q parts summed)
```

Generator and external-grid injections are taken from the power-flow result. Node features are `[V, angle, P_reported, Q_reported, residual]`. A sanity check against a known-good power flow must print a maximum residual of about 0 before the feature is trusted.

## Repository layout

| File | Purpose |
|---|---|
| `main.py` | Data generation, GCN model, training with early stopping on macro-F1, evaluation |
| `residual_ablation.py` | Feature ablation: electrical only, residual only, both |

Additional experiment scripts (add them to the repo if you want them tracked): `held_out_attack_generalization.py`, `evaluate_on_new_data.py`, `stealth_magnitude_sweep.py`, `residual_only_baseline.py`, `current_feature_ablation.py`.

## Setup

```bash
pip install torch torch-geometric pandapower scikit-learn numpy
```

## Usage

Train and evaluate (the first run generates 20,000 samples, which takes several minutes, then caches them to `graph_dataset_cache.pt`):

```bash
python main.py
```

Delete `graph_dataset_cache.pt` whenever you change the data-generation logic. The script only checks that the file exists, so a stale cache is reused silently.

## Caveats

- Early stopping and checkpoint choice use the test split, so reported scores are slightly optimistic. A separate validation split is the fix.
- Normal samples have residual of exactly zero, because reported values equal true values. Real meters are noisy. A noise sweep is the most important missing experiment.
- Results come from one seed with no confidence intervals, on one small grid.
- Attack magnitudes such as `ALPHA_GENERAL = 2.0` are chosen here, not taken from the paper.
- The model sees snapshots only, with no temporal memory, so replay-style attacks are out of scope.

## References

1. Elnour et al., Joint Sensor Deployment and Physics-Informed Graph Transformer for Smart Grid Attack Detection, arXiv:2603.00085
2. Boyaci et al., Graph Neural Networks Based Detection of Stealth False Data Injection Attacks in Smart Grids, arXiv:2104.02012
3. Falas et al., Learning Without Adversarial Training: A Physics-Informed Neural Network for Secure Power System State Estimation under FDIA, arXiv:2604.22784
4. Ngo et al., Physics-Informed Graphical Neural Network for Power System State Estimation, arXiv:2312.17738

## License

No license has been chosen yet. Add one before sharing the code publicly.
