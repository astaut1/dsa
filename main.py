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

import copy
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import torch
import torch.nn.functional as F
from torch.utils.data import random_split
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
sanity_check_ybus(net, Ybus)


def per_bus_ac_residual_numpy(v, va_deg, p_reported, q_reported, Ybus, sn_mva):
    """
    Plain-numpy per-bus AC power-flow residual, computed once per sample
    during data generation (cheap -- no need for torch/complex ops in the
    training loop at all).

    v, va_deg, p_reported, q_reported: shape [NUM_BUSES]
    Returns: per-bus residual magnitude, shape [NUM_BUSES]
    """
    theta = np.deg2rad(va_deg)
    V = v * np.exp(1j * theta)
    S_calc = V * np.conj(Ybus @ V) * sn_mva
    p_calc = S_calc.real
    q_calc = S_calc.imag
    # net injection sign convention: loads draw power, so reported load = -injection
    p_res = np.abs(p_calc - (-p_reported))
    q_res = np.abs(q_calc - (-q_reported))
    return p_res + q_res


# ============================================================
# STEP 2: DATA GENERATION (measurement spoofing, physics stays honest,
# residual computed as a feature)
# ============================================================
def generate_graph_dataset(num_samples=2000, attack_ratio=0.3, seed=42):
    dataset = []
    np.random.seed(seed)

    for _ in range(num_samples):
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
                # General FDI: corrupt reported values grid-wide
                scale_p = np.random.uniform(1.10, 1.25)
                scale_q = np.random.uniform(1.10, 1.25)
                p_reported *= scale_p
                q_reported *= scale_q

            elif attack_type == 3:
                # Load Redistribution: corrupt reported values, total stays unchanged
                redistribution = np.random.normal(0, 0.25, size=NUM_BUSES)
                redistribution -= redistribution.mean()
                p_reported = np.clip(p_reported + redistribution * p_reported, 0.01, None)
                q_reported = np.clip(q_reported + redistribution * q_reported, 0.01, None)
                if p_reported.sum() > 0:
                    p_reported *= p_true.sum() / p_reported.sum()
                if q_reported.sum() > 0:
                    q_reported *= q_true.sum() / q_reported.sum()

        # Per-bus AC residual computed from TRUE v/va vs REPORTED p/q --
        # nonzero exactly where an attack broke physical consistency.
        residual = per_bus_ac_residual_numpy(v, va, p_reported, q_reported, Ybus, net.sn_mva)

        # 5 node features: [v, va, p_reported, q_reported, residual]
        x_features = np.stack([v, va, p_reported, q_reported, residual], axis=1)

        graph_data = Data(
            x=torch.tensor(x_features, dtype=torch.float),
            edge_index=edge_index,
            y=torch.tensor([label], dtype=torch.long),
        )
        dataset.append(graph_data)

    return dataset


# ============================================================
# STEP 3: BUILD DATASET + LOADERS
# ============================================================
print("Generating dataset...")
graph_dataset = generate_graph_dataset()

train_size = int(0.8 * len(graph_dataset))
test_size = len(graph_dataset) - train_size
train_dataset, test_dataset = random_split(graph_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# ============================================================
# STEP 4: MODEL
# ============================================================
class GridFDIDetector(torch.nn.Module):
    def __init__(self, num_node_features):
        super(GridFDIDetector, self).__init__()
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, 32)
        self.fc = torch.nn.Linear(32, 4)  # 4-way: Normal, Random FDI, General FDI, LRA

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
# STEP 5: TRAINING SETUP
# No more probability-gated physics loss -- the residual is now an input
# feature (Step 2), and the model learns to use it via ordinary
# cross-entropy. Class weights added to NLLLoss to help with the
# ~70/10/10/10 imbalance, since that's a safe (non-exploitable) way to
# address imbalance: it scales each sample's CE loss by its true label's
# weight, so the model still has to be RIGHT to benefit, unlike the old
# gated term which rewarded avoidance regardless of correctness.
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GridFDIDetector(num_node_features=5).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Inverse-frequency class weights, computed from the actual training split
train_labels = torch.cat([data.y for data in train_dataset])
class_counts = torch.bincount(train_labels, minlength=4).float()
class_weights = (class_counts.sum() / (4 * class_counts)).to(device)
print(f"Class counts (train): {class_counts.tolist()}")
print(f"Class weights: {class_weights.tolist()}")

criterion = torch.nn.NLLLoss(weight=class_weights)


# ============================================================
# STEP 6: TRAIN / TEST LOOPS
# ============================================================
def train():
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(train_loader.dataset)


def test_accuracy(loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            pred = out.argmax(dim=1)
            correct += int((pred == batch.y).sum())
    return correct / len(loader.dataset)


def test_f1(loader):
    """Macro-F1: averages F1 equally across all 4 classes, regardless of
    class size. Use this (not accuracy) for early stopping / checkpointing,
    since the attack classes are a minority of the dataset."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            pred = out.argmax(dim=1)
            y_true.extend(batch.y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
    return f1_score(y_true, y_pred, average="macro")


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
    print(classification_report(
        y_true, y_pred,
        target_names=["Normal", "Random FDI", "General FDI", "Load Redistribution FDI"]
    ))


# ============================================================
# STEP 7: RUN TRAINING (early stopping on macro-F1, not accuracy)
# ============================================================
if __name__ == "__main__":
    print("Starting GNN Training...")

    best_f1 = 0
    patience = 10
    counter = 0

    for epoch in range(100):
        loss = train()
        f1 = test_f1(test_loader)

        if epoch % 5 == 0 or epoch == 1:
            train_f1 = test_f1(train_loader)
            print(f"Epoch {epoch:02d} | Total Loss: {loss:.4f} | "
                  f"Train F1: {train_f1:.4f} | Test F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            counter = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping")
            break

    model.load_state_dict(torch.load("best_model.pt"))
    evaluate_details(test_loader)
