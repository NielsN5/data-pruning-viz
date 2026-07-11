"""Earlier variant of Baumstruktur.py's interaction-tree builder, using a fixed background
subset size instead of a random range per experiment."""

from typing import List
import numpy as np
import torch
from dataclasses import dataclass
import itertools

from cnn_model import EnhancedFashionMNISTModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Node:
    """Class Representing one node in the tree."""
    depth: int
    sample_accuracy: float
    test_idx: int
    active_train_idcs: List[int]

    def __repr__(self):
        return (f"Node(train_samples: {self.active_train_idcs}, "
                f"test_sample: {self.test_idx}, "
                f"sample acc.: {self.sample_accuracy})")


def get_set_influence_on_test_sample(x_test, y_test, test_idx, x_train, y_train,
                                     inset_train_idcs: List[int], out_set_idcs,
                                    num_exp=10, size=500):
    """Retrains the model num_exp times on random subsets of fixed `size` that always include
    inset_train_idcs and never include out_set_idcs, returning a Node with the resulting
    accuracy on test_idx."""
    preds = []
    inset_train_idcs = list(inset_train_idcs)
    out_set_idcs = list(out_set_idcs)

    for _ in range(num_exp):
        i = np.random.choice(x_train.shape[0], size=size, replace=False)
        s = np.zeros(x_train.shape[0])
        s[i] = 1
        s[inset_train_idcs] = 1  # Add train_idcs for which influence shall be estimated
        s[out_set_idcs] = 0  # Remove 'other' indices that are not of interest here

        # Train model on s
        model = EnhancedFashionMNISTModel().to(DEVICE)
        model.fit(x_train[s.astype(bool)], y_train[s.astype(bool)], x_test, y_test)
        preds.append(model(x_test).argmax(dim=1).cpu().numpy()[test_idx])

    preds_arr = np.array(preds)
    sample_acc = np.mean(preds_arr == y_test.cpu().numpy()[test_idx])

    n = Node(depth=len(inset_train_idcs), sample_accuracy=sample_acc,
             test_idx=test_idx, active_train_idcs=inset_train_idcs)
    return n


def build_tree(x_test, y_test, test_idx,
               train_idcs: List[int], x_train, y_train, num_exp=5, size=300, depth=3):
    """Builds the interaction tree up to the given depth: one row per subset size, containing a
    Node for every combination of train_idcs of that size (the full powerset up to `depth`)."""
    tree = []
    train_idcs_set = set(train_idcs)

    for d in range(depth):
        subsets = itertools.combinations(train_idcs, d)
        row = []
        for s in subsets:
            print(s)
            row.append(get_set_influence_on_test_sample(x_test, y_test, test_idx,
                                                        inset_train_idcs=s, out_set_idcs=train_idcs_set.difference(s),
                                                        x_train=x_train, y_train=y_train, num_exp=num_exp, size=size))
        tree.append(row)

    return tree


if __name__=="__main__":
    from data_utils import DataUtility

    data_util = DataUtility(device=DEVICE)
    x_train, y_train, x_test, y_test, indices = data_util.load_reduced_dataset("data/reduced_dataset_10000.csv")
    idx = 3485

    t = build_tree(x_test, y_test, idx,
               [115, 5255, 269], x_train, y_train,
               num_exp=3, size=500, depth=3)

    print(t)
