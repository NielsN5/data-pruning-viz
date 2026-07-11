"""Builds the interaction tree: for a fixed test example, evaluates every subset of a small set
of candidate training indices by repeatedly retraining the model with that subset combined with a
random background of additional training points."""

from typing import List
import numpy as np
import torch
from dataclasses import dataclass
import itertools

from cnn_model import EnhancedFashionMNISTModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Node:
    """One tree node: accuracy/variance on a test point when a fixed set of train indices is active."""

    depth: int
    sample_accuracy: float
    sample_variance: float  # Neue Variable zur Speicherung der Varianz
    test_idx: int
    active_train_idcs: List[int]

    def __repr__(self):
        return (f"Node(train_samples: {self.active_train_idcs}, "
                f"test_sample: {self.test_idx}, "
                f"sample acc.: {self.sample_accuracy:.3f}, "
                f"variance: {self.sample_variance:.3f})")


def get_set_influence_on_test_sample(x_test, y_test, test_idx, x_train, y_train,
                                     inset_train_idcs: List[int], out_set_idcs,
                                     num_exp=10):
    """Retrains the model num_exp times on random subsets that always include inset_train_idcs
    and never include out_set_idcs, returning a Node with the resulting accuracy/variance on
    test_idx."""
    preds = []
    inset_train_idcs = list(inset_train_idcs)
    out_set_idcs = list(out_set_idcs)

    # Vorab: Erstelle für jedes Experiment ein zufälliges Subset.
    random_subsets = []
    for _ in range(num_exp):
        num_trainpoints = np.random.randint(50, 1000)
        subset = np.random.choice(x_train.shape[0], size=num_trainpoints, replace=False)
        random_subsets.append(subset)

    # Nun iteriere über die vorab generierten Subsets
    for subset in random_subsets:
        s = np.zeros(x_train.shape[0])
        s[subset] = 1
        s[inset_train_idcs] = 1  # feste Indices immer hinzufügen
        s[out_set_idcs] = 0      # entferne die anderen Indizes

        # Trainiere das Modell mit dem aktuellen Subset s
        model = EnhancedFashionMNISTModel().to(DEVICE)
        model.fit(x_train[s.astype(bool)], y_train[s.astype(bool)], x_test, y_test)
        preds.append(model(x_test).argmax(dim=1).cpu().numpy()[test_idx])

    preds_arr = np.array(preds)
    # Erzeuge ein Boolean-Array, das angibt, ob die Vorhersage korrekt war
    correct = preds_arr == y_test.cpu().numpy()[test_idx]
    sample_acc = np.mean(correct)
    sample_var = np.var(correct)

    n = Node(
        depth=len(inset_train_idcs),
        sample_accuracy=sample_acc,
        sample_variance=sample_var,
        test_idx=test_idx,
        active_train_idcs=inset_train_idcs
    )
    return n


def build_tree(x_test, y_test, test_idx,
               train_idcs: List[int], x_train, y_train, num_exp=5, depth=3):
    """Builds the interaction tree up to the given depth: one row per subset size, containing a
    Node for every combination of train_idcs of that size (the full powerset up to `depth`)."""
    tree = []
    train_idcs_set = set(train_idcs)

    for d in range(depth):
        subsets = itertools.combinations(train_idcs, d)
        row = []
        for s in subsets:
            print(s)
            row.append(get_set_influence_on_test_sample(
                x_test, y_test, test_idx,
                x_train, y_train,
                inset_train_idcs=s,
                out_set_idcs=train_idcs_set.difference(s),
                num_exp=num_exp))
        tree.append(row)

    return tree


def sanity_check_images(train_idcs, x_train, y_train, test_idx, x_test, y_test):
    """Plots the test image next to the candidate training images, to visually sanity-check
    that the intended examples/labels are being used before building the tree."""
    import matplotlib.pyplot as plt

    num_images = len(train_idcs) + 1  # Testbild + alle Trainingsbilder
    fig, axes = plt.subplots(1, num_images, figsize=(num_images * 3, 3))

    # Plot Testbild
    test_label = y_test[test_idx].detach().cpu().numpy() if hasattr(y_test[test_idx], 'detach') else y_test[test_idx]
    axes[0].imshow(x_test[test_idx].cpu().reshape(28, 28), cmap="gray")
    axes[0].set_title(f"Test IDX: {test_idx}\nLabel: {test_label}")
    axes[0].axis("off")

    # Plot Trainingsbilder
    for i, idx in enumerate(train_idcs, start=1):
        train_label = y_train[idx].detach().cpu().numpy() if hasattr(y_train[idx], 'detach') else y_train[idx]
        axes[i].imshow(x_train[idx].cpu().reshape(28, 28), cmap="gray")
        axes[i].set_title(f"Train IDX: {idx}\nLabel: {train_label}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from data_utils import DataUtility

    data_util = DataUtility(device=DEVICE)
    x_train, y_train, x_test, y_test, indices = data_util.load_reduced_dataset("data/reduced_dataset_10000.csv")
    test_idx = 3485
    train_indices = [115, 5255, 269]

    # --- Sanity Check: Vor dem Baumaufbau werden die Test- und Trainingsbilder angezeigt ---
    sanity_check_images(train_indices, x_train, y_train, test_idx, x_test, y_test)

    t = build_tree(
        x_test, y_test, test_idx,
        train_indices, x_train, y_train,
        num_exp=3, depth=3)

    print(t)
