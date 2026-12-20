"""
GNN-based FDI Attack Detector for IEEE 14-bus system
======================================================

Design:
- Attacks corrupt REPORTED measurements only (measurement spoofing), while
  the underlying physical grid state (voltage, angle) stays honest. This
  creates a genuine physics inconsistency for the model to learn from.
- The per-bus AC power-flow residual (Kirchhoff's-law mismatch between
  true voltage and reported P/Q) is computed ONCE during data generation,
  in plain numpy, and included as a 5th NODE FEATURE -- not as a
  probability-gated loss term.

  Why the change from a gated physics loss to a feature:
  A loss of the form (predicted_prob_of_class_k) * (data-only penalty)
  gives the model a free way to minimize loss by simply predicting away
  from class k -- regardless of whether that's correct. Since the penalty
  doesn't depend on the model's output at all, the "learning signal" is
  purely "avoid predicting classes with a high average penalty," which
  produces class collapse (this is exactly what happened: the model
  collapsed to always predicting class 3, since its average local_loss
  coefficient was cheapest). Feeding the residual as an input feature
  removes this shortcut -- the model can only reduce cross-entropy loss
  by learning to actually use the residual to predict correctly.

IMPORTANT: Run sanity_check_ybus() FIRST before trusting the residual
feature. If the printed residuals aren't close to 0, the Ybus
bus-ordering/sign convention is wrong.
"""

import time
import copy
import os
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import confusion_matrix, classification_report, f1_score


# ============================================================
# STEP 0: BASE NETWORK + TOPOLOGY
# ============================================================
net = pn.case14()
pp.runpp(net)

nx_graph = pp.topology.create_nxgraph(net, multi=False)
edges = list(nx_graph.edges)
edge_index = torch.tensor(edges + [(v, u) for u, v in edges], dtype=torch.long).t()

NUM_BUSES = len(net.bus)

# Base per-bus load, used to define Range(Zb(i)) for the General Attack formula.
# Range(Zb(i)) is approximated as the natural spread of bus i's load under normal
# operating variation (+/-10%), i.e. base_value * (1.10 - 0.90) = base_value * 0.20.
BASE_P = np.zeros(NUM_BUSES)
BASE_Q = np.zeros(NUM_BUSES)
for _, load in net.load.iterrows():
    BASE_P[int(load["bus"])] += load["p_mw"]
    BASE_Q[int(load["bus"])] += load["q_mvar"]
P_RANGE = BASE_P * (1.10 - 0.90)
Q_RANGE = BASE_Q * (1.10 - 0.90)

# General Attack magnitude constant (paper's alpha). Not numerically specified in
# the paper -- treated as a tunable hyperparameter. Set so that a typical draw
# (gamma ~ 0.5) produces a visibly larger, more systematic deviation than Random
# Attack's +/-10%.
ALPHA_GENERAL = 2.0

# Load Redistribution stealth bound: tau = max_i |delta_Z(i) / Zb(i)| <= 20%,
# per the paper's stated adversary constraint.
TAU_MAX_LRA = 0.20


# ============================================================
# STEP 1: YBUS EXTRACTION + MANDATORY SANITY CHECK
# (moved before data generation since generation now needs Ybus
#  to compute the per-bus residual feature)
# ============================================================
def get_ybus_pandapower_order(pp_net):
    """Extract Ybus reordered into pandapower's bus index order."""
    Ybus_ppc = pp_net._ppc["internal"]["Ybus"].toarray()
    bus_lookup = pp_net._pd2ppc_lookups["bus"]  # pandapower idx -> ppc idx
    ppc_to_pp = np.argsort(bus_lookup)
    Ybus_pp_order = Ybus_ppc[np.ix_(ppc_to_pp, ppc_to_pp)]
    return Ybus_pp_order


def sanity_check_ybus(pp_net, Ybus):
    """
    Verifies Ybus ordering/sign convention against a known-good power flow
    solution. Residuals should be ~0 (< 0.01 MW/MVAr). If not, DO NOT
    proceed -- the bus ordering is wrong and the residual feature will be
    garbage.
    """
    v = pp_net.res_bus["vm_pu"].values
    va = np.deg2rad(pp_net.res_bus["va_degree"].values)
    V = v * np.exp(1j * va)
    S_calc = V * np.conj(Ybus @ V) * pp_net.sn_mva  # MW/MVAr

    p_reported = np.zeros(len(pp_net.bus))
    q_reported = np.zeros(len(pp_net.bus))
    for _, load in pp_net.load.iterrows():
        p_reported[int(load["bus"])] += load["p_mw"]
        q_reported[int(load["bus"])] += load["q_mvar"]
    # Generators are PV buses: P is a genuine input, but Q is a RESULT of the
    # power flow (whatever's needed to hold the voltage setpoint) -- must be
    # pulled from res_gen, not gen.
    for idx, gen in pp_net.gen.iterrows():
        bus_idx = int(gen["bus"])
        p_reported[bus_idx] -= pp_net.res_gen.at[idx, "p_mw"]
        q_reported[bus_idx] -= pp_net.res_gen.at[idx, "q_mvar"]
    # Shunts, if present, are baked into Ybus's diagonal already -- do NOT
    # add them again here as a separate injection (case14 has none anyway).
    p_reported[pp_net.ext_grid["bus"].values[0]] -= pp_net.res_ext_grid["p_mw"].values[0]
    q_reported[pp_net.ext_grid["bus"].values[0]] -= pp_net.res_ext_grid["q_mvar"].values[0]

    residual_p = np.abs(S_calc.real - (-p_reported))
    residual_q = np.abs(S_calc.imag - (-q_reported))
    max_p, max_q = residual_p.max(), residual_q.max()

    print(f"[Ybus sanity check] Max P residual: {max_p:.6f} MW (should be ~0)")
    print(f"[Ybus sanity check] Max Q residual: {max_q:.6f} MVAr (should be ~0)")

    if max_p > 0.01 or max_q > 0.01:
        print(
            "WARNING: Ybus residuals are large. Bus ordering or sign convention "
            "is likely wrong. Do not trust the residual feature until this is fixed."
        )
    else:
        print("[Ybus sanity check] PASSED.")

    return max_p, max_q


Ybus = get_ybus_pandapower_order(net)


def per_bus_ac_residual_numpy(sample_net, v, va_deg, p_load_reported, q_load_reported, Ybus, sn_mva):
    """
    Plain-numpy per-bus AC power-flow residual, computed once per sample
    during data generation.

    p_load_reported/q_load_reported: attacker-corruptible LOAD measurements only
    (shape [NUM_BUSES]).

    Generation and ext_grid injections are NOT attacker-corruptible in this
    threat model (only load measurements are spoofed), so they're pulled
    directly as TRUE values from the solved sample_net -- matching exactly
    how sanity_check_ybus() computes net injection. Without this, buses with
    generation would show a large, roughly-constant residual on EVERY sample
    (attacked or not), since the missing generator output would dominate the
    P/Q mismatch -- swamping the actual attack signal at those buses.

    Returns: per-bus residual magnitude, shape [NUM_BUSES]
    """
    theta = np.deg2rad(va_deg)
    V = v * np.exp(1j * theta)
    S_calc = V * np.conj(Ybus @ V) * sn_mva
    p_calc = S_calc.real
    q_calc = S_calc.imag

    p_net_reported = p_load_reported.copy()
    q_net_reported = q_load_reported.copy()
    for idx, gen in sample_net.gen.iterrows():
        bus_idx = int(gen["bus"])
        p_net_reported[bus_idx] -= sample_net.res_gen.at[idx, "p_mw"]
        q_net_reported[bus_idx] -= sample_net.res_gen.at[idx, "q_mvar"]
    p_net_reported[sample_net.ext_grid["bus"].values[0]] -= sample_net.res_ext_grid["p_mw"].values[0]
    q_net_reported[sample_net.ext_grid["bus"].values[0]] -= sample_net.res_ext_grid["q_mvar"].values[0]

    # net injection sign convention: loads draw power, so reported net load = -injection
    p_res = np.abs(p_calc - (-p_net_reported))
    q_res = np.abs(q_calc - (-q_net_reported))
    return p_res + q_res


# ============================================================
# STEP 2: DATA GENERATION (measurement spoofing, physics stays honest,
# residual computed as a feature)
# ============================================================
def generate_graph_dataset(num_samples=20000, attack_ratio=0.3, seed=42):
    dataset = []
    np.random.seed(seed)
    start = time.time()

    for i in range(num_samples):
        sample_net = copy.deepcopy(net)

        # TRUE physical load variation (this is what actually happens on the grid)
        sample_net.load["p_mw"] *= np.random.uniform(0.90, 1.10, size=len(sample_net.load))
        sample_net.load["q_mvar"] *= np.random.uniform(0.90, 1.10, size=len(sample_net.load))

        try:
            pp.runpp(sample_net)
        except Exception:
            continue

        # TRUE voltages -- physically consistent with the TRUE load.
        # Attacks NEVER touch these.
        v = sample_net.res_bus["vm_pu"].values
        va = sample_net.res_bus["va_degree"].values

        # TRUE per-bus load (ground truth, used as the un-attacked reported baseline)
        p_true = np.zeros(NUM_BUSES)
        q_true = np.zeros(NUM_BUSES)
        for _, load in sample_net.load.iterrows():
            bus_idx = int(load["bus"])
            p_true[bus_idx] += load["p_mw"]
            q_true[bus_idx] += load["q_mvar"]

        # REPORTED values start as the true load, then attacks corrupt them
        p_reported = p_true.copy()
        q_reported = q_true.copy()
        label = 0  # Normal

        if np.random.rand() < attack_ratio:
            attack_type = np.random.choice([1, 2, 3])
            label = attack_type

            if attack_type == 1:
                # Random FDI: corrupt reported values at 1-4 buses only (localized).
                # Range matches normal variation (+/-10%) intentionally -- this is
                # the stealth-realistic, hard case: no per-bus magnitude threshold
                # can separate it from noise. The per-bus residual feature is what
                # gives the model a shot at catching it, since the TRUE voltage
                # (unaffected by the attack) still disagrees with the corrupted P/Q.
                num_attacks = np.random.randint(1, min(5, NUM_BUSES + 1))
                attacked_buses = np.random.choice(NUM_BUSES, size=num_attacks, replace=False)
                p_reported[attacked_buses] *= np.random.uniform(0.90, 1.10, size=num_attacks)
                q_reported[attacked_buses] *= np.random.uniform(0.90, 1.10, size=num_attacks)

            elif attack_type == 2:
                # General Attack, per paper: Zs(t,i) = Zb(t,i) + (-1)^beta * alpha * gamma * Range(Zb(i))
                # beta and gamma are drawn ONCE per attack event (shared across all
                # buses), not per-bus. This keeps the attack's defining character --
                # every bus moves in the SAME direction by a magnitude proportional
                # to its own range -- which is what makes it "systematic" and visually
                # distinct from Load Redistribution (which moves buses in DIFFERENT,
                # uncoordinated directions by design). An earlier per-bus-beta/gamma
                # version caused meaningful confusion with LRA (some General FDI
                # samples looked like an uncoordinated shift), since independent
                # per-bus signs produced the same "some up, some down" pattern LRA has.
                beta = np.random.choice([0, 1])
                gamma = np.random.uniform(0, 1)
                sign = -1.0 if beta == 1 else 1.0
                p_reported = p_true + sign * ALPHA_GENERAL * gamma * P_RANGE
                q_reported = q_true + sign * ALPHA_GENERAL * gamma * Q_RANGE
                p_reported = np.clip(p_reported, 0.01, None)
                q_reported = np.clip(q_reported, 0.01, None)

            elif attack_type == 3:
                # Load Redistribution, per paper: Zs(t,i) = Zb(t,i) + delta_Z(t,i),
                # sum_i delta_Z(t,i) = 0, with stealth bound
                # tau = max_i |delta_Z(i)/Zb(i)| <= 20%.
                # Note: with delta_Z(i) = redistribution_i * p_true_i, tau reduces
                # exactly to max_i |redistribution_i| -- so clipping redistribution
                # directly to [-TAU_MAX_LRA, TAU_MAX_LRA] enforces tau <= 20%.
                redistribution = np.random.normal(0, 0.25, size=NUM_BUSES)
                redistribution -= redistribution.mean()
                redistribution = np.clip(redistribution, -TAU_MAX_LRA, TAU_MAX_LRA)
                p_reported = np.clip(p_reported + redistribution * p_reported, 0.01, None)
                q_reported = np.clip(q_reported + redistribution * q_reported, 0.01, None)
                # Renormalize total to exactly conserve sum(Zb) == sum(Zs). This is a
                # small multiplicative correction (~1.0), so it does not meaningfully
                # violate the tau bound enforced above.
                if p_reported.sum() > 0:
                    p_reported *= p_true.sum() / p_reported.sum()
                if q_reported.sum() > 0:
                    q_reported *= q_true.sum() / q_reported.sum()

        # Per-bus AC residual computed from TRUE v/va vs REPORTED p/q --
        # nonzero exactly where an attack broke physical consistency.
        residual = per_bus_ac_residual_numpy(sample_net, v, va, p_reported, q_reported, Ybus, net.sn_mva)

        # 5 node features: [v, va, p_reported, q_reported, residual]
        x_features = np.stack([v, va, p_reported, q_reported, residual], axis=1)

        graph_data = Data(
            x=torch.tensor(x_features, dtype=torch.float),
            edge_index=edge_index,
            y=torch.tensor([label], dtype=torch.long),
        )
        dataset.append(graph_data)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - start
            print(
                f"{i + 1}/{num_samples} "
                f"({elapsed:.1f}s)"
            )

    return dataset


# ============================================================
# STEP 3: MODEL
# ============================================================
class GridFDIDetector(torch.nn.Module):
    def __init__(self, num_node_features):
        super(GridFDIDetector, self).__init__()
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, 32)
        self.fc = torch.nn.Linear(32, 4)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)


# ============================================================
# STEP 4: MAIN TRAINING EXPERIMENT
# Everything below is inside a function so importing
# generate_graph_dataset does not load data or start training.
# ============================================================
def run_main_experiment():
    dataset_cache_path = "graph_dataset_cache_raw_residual.pt"

    if os.path.exists(dataset_cache_path):
        print(f"Loading cached dataset from {dataset_cache_path}...")
        graph_dataset = torch.load(dataset_cache_path, weights_only=False)

        # Protect against accidentally loading an old six-feature z-score cache.
        if not graph_dataset or graph_dataset[0].x.shape[1] != 5:
            raise RuntimeError(
                f"Cached dataset has {graph_dataset[0].x.shape[1] if graph_dataset else 'unknown'} "
                "features, but this model expects exactly 5. Delete the cache and rerun."
            )
    else:
        print("Generating dataset...")
        graph_dataset = generate_graph_dataset(
            num_samples=20000,
            attack_ratio=0.3,
            seed=42,
        )
        torch.save(graph_dataset, dataset_cache_path)
        print(f"Cached dataset to {dataset_cache_path}")

    if not graph_dataset:
        raise RuntimeError("Dataset generation returned no samples.")

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------
    np.random.seed(42)
    indices = np.random.permutation(len(graph_dataset))
    train_size = int(0.8 * len(graph_dataset))
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]

    train_dataset = [graph_dataset[i] for i in train_idx]
    test_dataset = [graph_dataset[i] for i in test_idx]

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
    )

    num_node_features = train_dataset[0].x.shape[1]
    if num_node_features != 5:
        raise RuntimeError(
            f"Expected 5 node features [v, va, p_reported, q_reported, residual], "
            f"but found {num_node_features}."
        )

    print(f"Number of node features: {num_node_features}")

    # --------------------------------------------------------
    # Model, optimizer, scheduler and weighted loss
    # --------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GridFDIDetector(num_node_features=num_node_features).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    print(f"Optimizer LR: {optimizer.param_groups[0]['lr']}")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )

    train_labels = torch.cat([data.y for data in train_dataset])
    class_counts = torch.bincount(train_labels, minlength=4).float()

    if torch.any(class_counts == 0):
        raise RuntimeError(
            f"At least one class is missing from the training split: {class_counts.tolist()}"
        )

    class_weights = (class_counts.sum() / (4 * class_counts)).to(device)
    print(f"Class counts (train): {class_counts.tolist()}")
    print(f"Class weights: {class_weights.tolist()}")

    criterion = torch.nn.NLLLoss(weight=class_weights)

    # --------------------------------------------------------
    # Training/evaluation helpers
    # --------------------------------------------------------
    def train_one_epoch():
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        return total_loss / len(train_loader.dataset)

    def calculate_f1(loader):
        model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                out = model(batch)
                pred = out.argmax(dim=1)
                y_true.extend(batch.y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        return f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

    def evaluate_details(loader):
        model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                out = model(batch)
                pred = out.argmax(dim=1)
                y_true.extend(batch.y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        print(confusion_matrix(y_true, y_pred))
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=[
                    "Normal",
                    "Random FDI",
                    "General FDI",
                    "Load Redistribution FDI",
                ],
                digits=4,
                zero_division=0,
            )
        )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    print("Starting GNN Training...")

    best_f1 = -float("inf")
    patience = 10
    counter = 0
    best_model_path = "best_model.pt"

    for epoch in range(100):
        loss = train_one_epoch()
        test_f1 = calculate_f1(test_loader)
        scheduler.step(test_f1)

        if epoch % 5 == 0 or epoch == 1:
            train_f1 = calculate_f1(train_loader)
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:02d} | Total Loss: {loss:.4f} | "
                f"Train F1: {train_f1:.4f} | Test F1: {test_f1:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        if test_f1 > best_f1:
            best_f1 = test_f1
            counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping")
            break

    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    evaluate_details(test_loader)

    # --------------------------------------------------------
    # Export model bundle: no z-score statistics are needed.
    # --------------------------------------------------------
    export_bundle = {
        "model_state_dict": model.state_dict(),
        "num_node_features": num_node_features,
        "class_names": [
            "Normal",
            "Random FDI",
            "General FDI",
            "Load Redistribution FDI",
        ],
        "feature_names": [
            "voltage_magnitude",
            "voltage_angle",
            "p_reported",
            "q_reported",
            "residual",
        ],
    }

    torch.save(export_bundle, "fdi_detector_export.pt")
    print("Exported model bundle to fdi_detector_export.pt")


if __name__ == "__main__":
    sanity_check_ybus(net, Ybus)
    run_main_experiment()

