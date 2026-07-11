from typing import List
import numpy as np
import torch
from dataclasses import dataclass
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from cnn_model import EnhancedFashionMNISTModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Node:
    depth: int
    predictions: List[int]
    sample_accuracies: List[float]
    overall_accuracy: float
    test_idcs: List[int]
    active_train_idcs: List[int]

    def __repr__(self):
        return (f"Node(train_samples: {self.active_train_idcs}, "
                f"test_samples: {self.test_idcs}, "
                f"sample acc.: {[f'{acc:.3f}' for acc in self.sample_accuracies]}, "
                f"overall acc.: {self.overall_accuracy:.3f})"
                )


def get_set_influence_on_test_sample(x_test, y_test, test_idcs, x_train, y_train,
                                     inset_train_idcs: List[int], out_set_idcs,
                                     num_exp=10):
    all_predictions = []
    inset_train_idcs = list(inset_train_idcs)
    out_set_idcs = list(out_set_idcs)

    if isinstance(test_idcs, int):
        test_idcs = [test_idcs]

    random_subsets = []
    for _ in range(num_exp):
        num_trainpoints = np.random.randint(50, 1000)
        subset = np.random.choice(x_train.shape[0], size=num_trainpoints, replace=False)
        random_subsets.append(subset)

    for subset in random_subsets:
        s = np.zeros(x_train.shape[0])
        s[subset] = 1
        s[inset_train_idcs] = 1
        s[out_set_idcs] = 0

        model = EnhancedFashionMNISTModel().to(DEVICE)
        model.fit(x_train[s.astype(bool)], y_train[s.astype(bool)], x_test, y_test)

        # Speichere alle Vorhersagen für den gesamten Testdatensatz
        full_predictions = model(x_test).argmax(dim=1).cpu().numpy()
        all_predictions.append(full_predictions)

    predictions_arr = np.array(all_predictions)

    sample_accuracies = []
    for idx in test_idcs:
        sample_preds = predictions_arr[:, idx]
        correct = sample_preds == y_test.cpu().numpy()[idx]
        sample_acc = np.mean(correct)
        sample_accuracies.append(sample_acc)

    # Berechne Gesamtgenauigkeit nur für die angegebenen Testindizes
    y_test_np = y_test.cpu().numpy()
    overall_accuracies = []
    for exp_idx in range(num_exp):
        correct_test_indices = np.array([predictions_arr[exp_idx][idx] == y_test_np[idx] for idx in test_idcs])
        overall_accuracies.append(np.mean(correct_test_indices))
    overall_accuracy = np.mean(overall_accuracies)

    return Node(
        depth=len(inset_train_idcs),
        predictions=predictions_arr.tolist(),  # Speichere alle Vorhersagen
        sample_accuracies=sample_accuracies,
        overall_accuracy=overall_accuracy,
        test_idcs=test_idcs,
        active_train_idcs=inset_train_idcs
    )


def get_set_influence_on_test_sample_duplicate(x_test, y_test, test_idcs, x_train, y_train,
                                               duplicate_idx: int, out_set_idcs,
                                               num_exp=10):

    all_predictions = []
    out_set_idcs = list(out_set_idcs)
    import torch

    if isinstance(test_idcs, int):
        test_idcs = [test_idcs]  # Konvertiere einzelnen Index zu Liste

    for _ in range(num_exp):
        num_trainpoints = np.random.randint(50, 1000)
        subset = np.random.choice(x_train.shape[0], size=num_trainpoints, replace=False)
        s = np.zeros(x_train.shape[0])
        s[subset] = 1
        s[duplicate_idx] = 1  # Bild sicher enthalten
        s[out_set_idcs] = 0

        selected_indices = np.where(s.astype(bool))[0]
        # Füge das Duplikat hinzu
        selected_indices = list(selected_indices) + [duplicate_idx]
        selected_indices = np.array(selected_indices)
        selected_indices = torch.tensor(selected_indices, dtype=torch.long)

        model = EnhancedFashionMNISTModel().to(DEVICE)
        model.fit(x_train[selected_indices], y_train[selected_indices], x_test, y_test)

        # Speichere alle Vorhersagen für den gesamten Testdatensatz
        full_predictions = model(x_test).argmax(dim=1).cpu().numpy()
        all_predictions.append(full_predictions)

    # Konvertiere Liste von Vorhersagen zu Array [num_exp, num_test_samples]
    predictions_arr = np.array(all_predictions)

    # Berechne Genauigkeit für spezifische Testindices
    sample_accuracies = []
    for idx in test_idcs:
        sample_preds = predictions_arr[:, idx]
        correct = sample_preds == y_test.cpu().numpy()[idx]
        sample_acc = np.mean(correct)
        sample_accuracies.append(sample_acc)

    # Berechne Gesamtgenauigkeit nur für die angegebenen Testindizes
    y_test_np = y_test.cpu().numpy()
    overall_accuracies = []
    for exp_idx in range(num_exp):
        correct_test_indices = np.array([predictions_arr[exp_idx][idx] == y_test_np[idx] for idx in test_idcs])
        overall_accuracies.append(np.mean(correct_test_indices))
    overall_accuracy = np.mean(overall_accuracies)

    return Node(
        depth=1,  # Markierung
        predictions=predictions_arr.tolist(),  # Speichere alle Vorhersagen
        sample_accuracies=sample_accuracies,
        overall_accuracy=overall_accuracy,
        test_idcs=test_idcs,
        active_train_idcs=[duplicate_idx, duplicate_idx]  # Kennzeichnet das Duplikat
    )


def build_tree(x_test, y_test, test_idcs,
               train_idcs: List[int], x_train, y_train, num_exp=5, depth=3):

    tree = []
    train_idcs_set = set(train_idcs)

    if isinstance(test_idcs, int):
        test_idcs = [test_idcs]

    for d in range(depth):
        subsets = itertools.combinations(train_idcs, d)
        row = []
        for s in subsets:
            print(f"Bearbeite Teilmenge {s} (Tiefe {d})")
            row.append(get_set_influence_on_test_sample(
                x_test, y_test, test_idcs,
                x_train, y_train,
                inset_train_idcs=s,
                out_set_idcs=train_idcs_set.difference(s),
                num_exp=num_exp))
        tree.append(row)

    return tree


def build_pairwise_matrix(x_test, y_test, test_idcs,
                          train_idcs: List[int],
                          x_train, y_train,
                          num_exp=10):

    if isinstance(test_idcs, int):
        test_idcs = [test_idcs]

    N = len(train_idcs)
    # Erstelle Matrix für jedes Testsample
    matrices = {idx: np.zeros((N, N)) for idx in test_idcs}
    # Matrix für Gesamtgenauigkeit
    overall_matrix = np.zeros((N, N))

    train_idcs_set = set(train_idcs)

    for i in range(N):
        for j in range(N):
            if i == j:
                node_diag = get_set_influence_on_test_sample_duplicate(
                    x_test, y_test, test_idcs,
                    x_train, y_train,
                    duplicate_idx=train_idcs[i],
                    out_set_idcs=train_idcs_set.difference({train_idcs[i]}),
                    num_exp=num_exp
                )
                # Speichere Accuracy für jedes Testsample
                for idx_pos, idx in enumerate(test_idcs):
                    matrices[idx][i, j] = node_diag.sample_accuracies[idx_pos]
                overall_matrix[i, j] = node_diag.overall_accuracy
            else:
                node_ij = get_set_influence_on_test_sample(
                    x_test, y_test, test_idcs,
                    x_train, y_train,
                    inset_train_idcs=[train_idcs[i], train_idcs[j]],
                    out_set_idcs=train_idcs_set.difference({train_idcs[i], train_idcs[j]}),
                    num_exp=num_exp
                )
                # Speichere Accuracy für jedes Testsample
                for idx_pos, idx in enumerate(test_idcs):
                    matrices[idx][i, j] = node_ij.sample_accuracies[idx_pos]
                overall_matrix[i, j] = node_ij.overall_accuracy

    return matrices, overall_matrix


def sanity_check_images(train_idcs, x_train, y_train, test_idcs, x_test, y_test):
    """
    Plottet für jeden Testindex in test_idcs eine Zeile, in der das Testbild (erste Spalte)
    und die zugehörigen Trainingsbilder (weitere Spalten) angezeigt werden.
    Zusätzlich werden die Test- und Train-Indizes samt zugehörigen Labels in der Konsole ausgegeben.
    """
    import matplotlib.pyplot as plt

    # Falls ein einzelner Testindex übergeben wurde, in eine Liste umwandeln
    if not isinstance(test_idcs, (list, tuple)):
        test_idcs = [test_idcs]

    n_rows = len(test_idcs)
    n_cols = len(train_idcs) + 1  # Erste Spalte: Testbild, danach Trainingsbilder

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))

    # Falls es nur eine Zeile gibt, axes in eine Liste umwandeln
    if n_rows == 1:
        axes = [axes]

    for row_idx, test_idx in enumerate(test_idcs):
        ax_row = axes[row_idx] if n_rows > 1 else axes

        test_label = y_test[test_idx].detach().cpu().numpy() if hasattr(y_test[test_idx], 'detach') else y_test[test_idx]
        ax_row[0].imshow(x_test[test_idx].cpu().reshape(28, 28), cmap="gray")
        ax_row[0].set_title(f"Test IDX: {test_idx}\nLabel: {test_label}")
        ax_row[0].axis("off")

        for col_idx, train_idx in enumerate(train_idcs, start=1):
            train_label = y_train[train_idx].detach().cpu().numpy() if hasattr(y_train[train_idx], 'detach') else y_train[train_idx]
            ax_row[col_idx].imshow(x_train[train_idx].cpu().reshape(28, 28), cmap="gray")
            ax_row[col_idx].set_title(f"Train IDX: {train_idx}\nLabel: {train_label}")
            ax_row[col_idx].axis("off")

    plt.tight_layout()
    plt.show()

    # Neue Ausgabe der Indices und Labels
    print("\nTrain Indices and Labels:")
    for train_idx in train_idcs:
        train_label = y_train[train_idx].detach().cpu().numpy() if hasattr(y_train[train_idx], 'detach') else y_train[train_idx]
        print(f"Train IDX: {train_idx}, Label: {train_label}")

    print("\nTest Indices and Labels:")
    for test_idx in test_idcs:
        test_label = y_test[test_idx].detach().cpu().numpy() if hasattr(y_test[test_idx], 'detach') else y_test[test_idx]
        print(f"Test IDX: {test_idx}, Label: {test_label}")


def plot_tree_with_networkx(tree, selected_test_idx=None, use_overall_accuracy=False, show_both=False, plot=True):
    """
    Plotten des Baumes mithilfe von NetworkX mit verbesserter Farbskalierung.

    Args:
        tree: Der Baum mit Knoten.
        selected_test_idx: Optional, zeigt die Accuracy für einen bestimmten Testindex.
        use_overall_accuracy: Wenn True, wird (nur) die Gesamtgenauigkeit zur Färbung verwendet.
        show_both: Wenn True, werden in den Knotenlabels sowohl die Sample- als auch die Gesamtaccuracy angezeigt.
    """
    import networkx as nx
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    G = nx.DiGraph()

    # Knoten hinzufügen und dabei beide Accuracy-Metriken speichern
    for level_nodes in tree:
        for node in level_nodes:
            subset_tuple = tuple(sorted(node.active_train_idcs))

            # Wähle die zu verwendende Accuracy basierend auf den Argumenten
            if selected_test_idx is not None and selected_test_idx in node.test_idcs:
                idx = node.test_idcs.index(selected_test_idx)
                color_accuracy = node.sample_accuracies[idx] if node.sample_accuracies else node.overall_accuracy
            else:
                color_accuracy = (node.overall_accuracy if use_overall_accuracy
                                  else node.sample_accuracies[0] if node.sample_accuracies else node.overall_accuracy)

            G.add_node(
                subset_tuple,
                depth=node.depth,
                sample_accuracies=node.sample_accuracies,
                overall_accuracy=node.overall_accuracy,
                test_idcs=node.test_idcs,
                color_accuracy=color_accuracy  # für das Farbschema
            )

    # Kanten hinzufügen: Von Ebene d zu d+1, falls sich die Mengen um ein Element unterscheiden
    for d in range(len(tree) - 1):
        current_level = tree[d]
        next_level = tree[d + 1]
        for node1 in current_level:
            set1 = set(node1.active_train_idcs)
            for node2 in next_level:
                set2 = set(node2.active_train_idcs)
                if len(set2 - set1) == 1 and set1.issubset(set2):
                    G.add_edge(tuple(sorted(set1)), tuple(sorted(set2)))

    # Layout: Knoten nach der "depth" anordnen
    for node_key, attrs in G.nodes(data=True):
        G.nodes[node_key]["subset"] = attrs["depth"]
    pos = nx.multipartite_layout(G, subset_key="subset", align="vertical", scale=5)

    # Knotenfarbe basierend auf der Accuracy
    accuracies = [attrs["color_accuracy"] for _, attrs in G.nodes(data=True)]

    # Verbesserte Farbskalierung mit intelligenter Normalisierung
    cmap = plt.cm.viridis  # Viridis geht von dunkel (niedrige Werte) zu hell (hohe Werte)
    norm = Normalize(vmin=min(accuracies), vmax=max(accuracies))
    node_colors = [cmap(norm(a)) for a in accuracies]

    fig, ax = plt.subplots(figsize=(15, 10))
    nx.draw_networkx_edges(G, pos, edge_color='gray', alpha=0.7, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=4500, alpha=0.9, ax=ax)

    # Labels erstellen: Hier zeigen wir beide Genauigkeitsmaße, falls show_both=True ist
    labels = {}
    for (node_key, attrs) in G.nodes(data=True):
        if len(node_key) == 0:
            if selected_test_idx is not None:
                subset_str = f"Test IDX: {selected_test_idx}"
            else:
                subset_str = f"Test IDXs: {attrs['test_idcs']}"
        elif len(node_key) <= 2:
            subset_str = ",".join(map(str, node_key))
        else:
            subset_str = "\n".join(map(str, node_key))

        # Bestimme die sample accuracy (für den Fall, dass ein spezifischer Testindex angegeben wurde)
        if selected_test_idx is not None and selected_test_idx in attrs['test_idcs']:
            idx = attrs['test_idcs'].index(selected_test_idx)
            sample_acc = attrs['sample_accuracies'][idx]
        else:
            sample_acc = attrs['sample_accuracies'][0] if attrs['sample_accuracies'] else 0.0

        overall_acc = attrs['overall_accuracy']

        if show_both:
            acc_str = f"sample: {sample_acc:.2f}\noverall: {overall_acc:.2f}"
        else:
            if use_overall_accuracy:
                acc_str = f"overall: {overall_acc:.2f}"
            else:
                acc_str = f"sample: {sample_acc:.2f}"

        labels[node_key] = f"{subset_str}\n{acc_str}"

    nx.draw_networkx_labels(G, pos, labels, font_color='white', font_size=8, ax=ax)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)

    # Präzisere Beschriftung der Colorbar
    if show_both or use_overall_accuracy:
        cbar.set_label("Gesamtgenauigkeit (für Färbung)")
    else:
        if selected_test_idx is not None:
            cbar.set_label(f"Sample Accuracy für Test-Index {selected_test_idx}")
        else:
            cbar.set_label("Sample Accuracy für erstes Testsample")

    title = "Baum Visualisierung"
    if show_both:
        title += " (Sample & Overall Accuracy)"
    elif use_overall_accuracy:
        if selected_test_idx is not None:
            title += f" (Gesamtgenauigkeit für Test-Index {selected_test_idx})"
        else:
            title += " (Gesamtgenauigkeit für Test-Indizes)"
    elif selected_test_idx is not None:
        title += f" (Test-Index {selected_test_idx})"

    ax.set_title(title)
    ax.axis('off')
    if plot:
        plt.show()
    else:
        return plt.gcf()

if __name__ == "__main__":
    from data_utils import DataUtility

    data_util = DataUtility(device=DEVICE)
    x_train, y_train, x_test, y_test, indices = data_util.load_reduced_dataset("data/reduced_dataset_10000.csv")

    # Mehrere Testindices definieren
    test_indices = [3485, 1029, 2500]
    train_indices = [115, 5255, 269]

    sanity_check_images(train_indices, x_train, y_train, test_indices, x_test, y_test)

    # Baum erzeugen mit allen Testindices
    t = build_tree(
        x_test, y_test, test_indices,
        train_indices, x_train, y_train,
        num_exp=3, depth=3
    )
    print("Erzeugter Baum (Text-Ausgabe):")
    for level in t:
        print("Level:")
        for node in level:
            print(node)

    # Paarweise Matrizen für alle Testindices
    matrices, overall_matrix = build_pairwise_matrix(
        x_test, y_test, test_indices,
        train_indices, x_train, y_train,
        num_exp=3
    )
    print("\nPairwise-Matrix (Accuracy) für ersten Testindex:")
    print(matrices[test_indices[0]])

    print("\nPairwise-Matrix (Gesamtgenauigkeit):")
    print(overall_matrix)

    # --- Baum plotten für verschiedene Testindices ---
    # Für ersten Testindex
    plot_tree_with_networkx(t, selected_test_idx=test_indices[0])
    # Für Gesamtgenauigkeit
    plot_tree_with_networkx(t, use_overall_accuracy=True)