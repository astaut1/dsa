"""
Residual feature ablation for fully isolated held-out attack detection
=====================================================================

Compares two otherwise identical binary GAT detectors:

1. Without residual:
   [voltage magnitude, voltage angle, reported P, reported Q]

2. With residual:
   [voltage magnitude, voltage angle, reported P, reported Q, residual]

Both experiments use the same independently generated/cached datasets.
LRA is excluded from training and validation and retained only in the final
isolated test set.

Usage:
    python residual_ablation.py
"""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

from main import net, Ybus, sanity_check_ybus, generate_graph_dataset


# ============================================================
# CONFIGURATION
# ============================================================
import os


TRAIN_SAMPLES = 10_000
VALIDATION_SAMPLES = 5_000
TEST_SAMPLES = 5_000
ATTACK_RATIO = 0.30

TRAIN_SEED = 42
VALIDATION_SEED = 123
TEST_SEED = 999
MODEL_SEED = 2026

BATCH_SIZE = 32
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
LEARNING_RATE = 0.005

CACHE_VERSION = "raw_residual_v1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

print(SCRIPT_DIR)

TRAIN_CACHE = os.path.join(
    SCRIPT_DIR,
    f"heldout_train_seed{TRAIN_SEED}_{TRAIN_SAMPLES}.pt",
)

VALIDATION_CACHE = os.path.join(
    SCRIPT_DIR,
    f"heldout_validation_seed{VALIDATION_SEED}_2000.pt",
)

TEST_CACHE = os.path.join(
    SCRIPT_DIR,
    f"heldout_test_seed{TEST_SEED}_{TEST_SAMPLES}.pt",
)


ORIGINAL_CLASS_NAMES = [
    "Normal",
    "Random FDI",
    "General FDI",
    "Load Redistribution",
]


if not os.path.exists(TRAIN_CACHE):
    raise FileNotFoundError(
        f"Training cache not found:\n{TRAIN_CACHE}\n"
        "Run heldout.py first."
    )

if not os.path.exists(VALIDATION_CACHE):
    raise FileNotFoundError(
        f"Validation cache not found:\n{VALIDATION_CACHE}\n"
        "Run heldout.py first."
    )

if not os.path.exists(TEST_CACHE):
    raise FileNotFoundError(
        f"Test cache not found:\n{TEST_CACHE}\n"
        "Run heldout.py first."
    )
# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# CACHE + DATASET HELPERS
# ============================================================

def cache_name(split, seed, samples):
    return (
        f"heldout_{split}_{CACHE_VERSION}_"
        f"seed{seed}_{samples}.pt"
    )


def load_or_generate_dataset(cache_path, num_samples, attack_ratio, seed):
    if os.path.exists(cache_path):
        print(f"Loading cached dataset from {cache_path}...")
        return torch.load(cache_path, weights_only=False)

    print(f"Generating dataset with seed {seed}...")
    dataset = generate_graph_dataset(
        num_samples=num_samples,
        attack_ratio=attack_ratio,
        seed=seed,
    )
    torch.save(dataset, cache_path)
    print(f"Cached dataset to {cache_path}")
    return dataset


def copy_graph_with_binary_label(data, binary_label):
    new_data = data.clone()
    new_data.y = torch.tensor([binary_label], dtype=torch.long)
    return new_data


def build_seen_attack_dataset(graph_dataset):
    binary_dataset = []
    excluded_lra = 0
    original_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for data in graph_dataset:
        original_label = int(data.y.item())
        original_counts[original_label] += 1

        if original_label == 3:
            excluded_lra += 1
            continue

        binary_label = 0 if original_label == 0 else 1
        binary_dataset.append(
            copy_graph_with_binary_label(data, binary_label)
        )

    return binary_dataset, excluded_lra, original_counts


def build_full_test_dataset(graph_dataset):
    binary_dataset = []
    original_labels = []

    for data in graph_dataset:
        original_label = int(data.y.item())
        binary_label = 0 if original_label == 0 else 1
        binary_dataset.append(
            copy_graph_with_binary_label(data, binary_label)
        )
        original_labels.append(original_label)

    return binary_dataset, np.asarray(original_labels, dtype=np.int64)


def select_node_features(dataset, use_residual):
    selected = []

    for data in dataset:
        new_data = data.clone()
        new_data.x = new_data.x[:, :5] if use_residual else new_data.x[:, :4]
        selected.append(new_data)

    return selected


def print_original_distribution(title, counts):
    print(f"\n{title}")
    total = sum(counts.values())

    for label, name in enumerate(ORIGINAL_CLASS_NAMES):
        count = counts.get(label, 0)
        percentage = count / total if total else 0.0
        print(f"  {name:<25}: {count:>6} ({percentage:>7.2%})")


# ============================================================
# MODEL
# ============================================================

class BinaryFDIDetector(torch.nn.Module):
    def __init__(self, node_feature_count):
        super().__init__()

        self.conv1 = GATConv(
            in_channels=node_feature_count,
            out_channels=16,
            heads=1,
        )
        self.conv2 = GATConv(
            in_channels=16,
            out_channels=32,
            heads=1,
        )
        self.classifier = torch.nn.Linear(32, 2)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        logits = self.classifier(x)
        return F.log_softmax(logits, dim=1)


# ============================================================
# SINGLE ABLATION RUN
# ============================================================

def run_ablation_experiment(
    experiment_name,
    base_train_dataset,
    base_validation_dataset,
    base_test_dataset,
    test_original_labels,
    use_residual,
    device,
):
    print("\n" + "=" * 72)
    print(f"ABLATION EXPERIMENT: {experiment_name}")
    print("=" * 72)

    set_global_seed(MODEL_SEED)

    train_dataset = select_node_features(base_train_dataset, use_residual)
    validation_dataset = select_node_features(
        base_validation_dataset,
        use_residual,
    )
    test_dataset = select_node_features(base_test_dataset, use_residual)

    num_node_features = train_dataset[0].x.shape[1]
    print(f"Node features used: {num_node_features}")

    if use_residual:
        print("Features: v, va, p_reported, q_reported, residual")
    else:
        print("Features: v, va, p_reported, q_reported")

    train_generator = torch.Generator()
    train_generator.manual_seed(MODEL_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = BinaryFDIDetector(num_node_features).to(device)

    train_labels = torch.cat([data.y for data in train_dataset])
    class_counts = torch.bincount(train_labels, minlength=2).float()

    if torch.any(class_counts == 0):
        raise RuntimeError("Training data is missing a binary class.")

    class_weights = (
        class_counts.sum() / (2.0 * class_counts)
    ).to(device)

    criterion = torch.nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )

    def train_one_epoch():
        model.train()
        total_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch.y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs

        return total_loss / total_graphs

    def evaluate(loader):
        model.eval()
        y_true = []
        y_pred = []
        attack_probabilities = []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                log_probabilities = model(batch)
                probabilities = log_probabilities.exp()
                predictions = probabilities.argmax(dim=1)

                y_true.extend(batch.y.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())
                attack_probabilities.extend(
                    probabilities[:, 1].cpu().numpy()
                )

        y_true = np.asarray(y_true, dtype=np.int64)
        y_pred = np.asarray(y_pred, dtype=np.int64)
        attack_probabilities = np.asarray(
            attack_probabilities,
            dtype=np.float32,
        )

        return {
            "y_true": y_true,
            "y_pred": y_pred,
            "attack_probabilities": attack_probabilities,
            "macro_f1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "attack_f1": f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            ),
        }

    best_validation_f1 = -float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    best_state_dict = None

    for epoch in range(MAX_EPOCHS):
        training_loss = train_one_epoch()
        validation_results = evaluate(validation_loader)
        validation_macro_f1 = validation_results["macro_f1"]
        scheduler.step(validation_macro_f1)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {training_loss:.4f} | "
                f"Validation macro F1: {validation_macro_f1:.4f} | "
                f"Validation attack F1: "
                f"{validation_results['attack_f1']:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f}"
            )

        if validation_macro_f1 > best_validation_f1:
            best_validation_f1 = validation_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state_dict is None:
        raise RuntimeError("No valid checkpoint was produced.")

    model.load_state_dict(best_state_dict)
    model.to(device)
    model.eval()

    final_results = evaluate(test_loader)
    y_pred = final_results["y_pred"]

    normal_mask = test_original_labels == 0
    random_mask = test_original_labels == 1
    general_mask = test_original_labels == 2
    lra_mask = test_original_labels == 3
    seen_attack_mask = np.isin(test_original_labels, [1, 2])

    result = {
        "experiment": experiment_name,
        "num_features": num_node_features,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "test_macro_f1": final_results["macro_f1"],
        "normal_false_positive_rate": float(
            (y_pred[normal_mask] == 1).mean()
        ),
        "random_fdi_recall": float(
            (y_pred[random_mask] == 1).mean()
        ),
        "general_fdi_recall": float(
            (y_pred[general_mask] == 1).mean()
        ),
        "seen_attack_recall": float(
            (y_pred[seen_attack_mask] == 1).mean()
        ),
        "held_out_lra_recall": float(
            (y_pred[lra_mask] == 1).mean()
        ),
    }

    print("\nFinal results:")
    for key, value in result.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 72)
    print("RESIDUAL FEATURE ABLATION TEST")
    print("=" * 72)

    print("\nYBUS SANITY CHECK")
    max_p_residual, max_q_residual = sanity_check_ybus(net, Ybus)

    if max_p_residual > 0.01 or max_q_residual > 0.01:
        raise RuntimeError(
            "Ybus sanity check failed. Residual features cannot be trusted."
        )

    raw_train_dataset = torch.load(
        TRAIN_CACHE,
        weights_only=False,
    )

    raw_validation_dataset = torch.load(
        VALIDATION_CACHE,
        weights_only=False,
    )

    raw_test_dataset = torch.load(
        TEST_CACHE,
        weights_only=False,
    )

    (
        train_dataset,
        train_lra_excluded,
        train_counts,
    ) = build_seen_attack_dataset(raw_train_dataset)

    (
        validation_dataset,
        validation_lra_excluded,
        validation_counts,
    ) = build_seen_attack_dataset(raw_validation_dataset)

    test_dataset, test_original_labels = build_full_test_dataset(
        raw_test_dataset
    )

    print_original_distribution("Raw training distribution:", train_counts)
    print(f"Excluded training LRA samples: {train_lra_excluded}")

    print_original_distribution(
        "Raw validation distribution:",
        validation_counts,
    )
    print(f"Excluded validation LRA samples: {validation_lra_excluded}")

    test_counts = {
        label: int((test_original_labels == label).sum())
        for label in range(4)
    }
    print_original_distribution("Final test distribution:", test_counts)

    assert 3 in test_original_labels

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")

    without_residual = run_ablation_experiment(
        "GAT without residual",
        train_dataset,
        validation_dataset,
        test_dataset,
        test_original_labels,
        use_residual=False,
        device=device,
    )

    with_residual = run_ablation_experiment(
        "GAT with residual",
        train_dataset,
        validation_dataset,
        test_dataset,
        test_original_labels,
        use_residual=True,
        device=device,
    )

    print("\n" + "=" * 90)
    print("RESIDUAL FEATURE ABLATION COMPARISON")
    print("=" * 90)
    print(
        f"{'Metric':<35}"
        f"{'Without residual':>20}"
        f"{'With residual':>20}"
        f"{'Difference':>15}"
    )
    print("-" * 90)

    comparison_metrics = [
        ("Validation macro F1", "best_validation_macro_f1"),
        ("Final test macro F1", "test_macro_f1"),
        ("Random FDI recall", "random_fdi_recall"),
        ("General FDI recall", "general_fdi_recall"),
        ("Seen attack recall", "seen_attack_recall"),
        ("Held-out LRA recall", "held_out_lra_recall"),
        ("Normal false-positive rate", "normal_false_positive_rate"),
    ]

    for display_name, result_key in comparison_metrics:
        without_value = without_residual[result_key]
        with_value = with_residual[result_key]
        difference = with_value - without_value

        print(
            f"{display_name:<35}"
            f"{without_value:>19.2%}"
            f"{with_value:>19.2%}"
            f"{difference:>+14.2%}"
        )


if __name__ == "__main__":
    main()
