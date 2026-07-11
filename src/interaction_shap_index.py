# interaction_shap_index.py
"""
Modul zur Berechnung des Faith-SHAP Interaction Index für Baumstrukturen.

Dieses Modul implementiert den Algorithmus aus dem Paper
'Faith-SHAP: The Faithful Shapley Interaction Index'.
"""

import numpy as np
import copy
from collections import defaultdict
from itertools import combinations, chain


def powerset(iterable, max_size=None):
    """
    Erzeugt das Powerset einer Menge mit optionaler Größenbeschränkung.
    """
    s = list(iterable)
    if max_size is None:
        max_size = len(s)
    return chain.from_iterable(combinations(s, r) for r in range(max_size + 1))


def safe_get_attr(obj, primary_attr, fallback_attrs=None, default=None):
    """
    Versucht, ein Attribut aus einem Objekt zu extrahieren, mit Fallbacks.
    """
    if hasattr(obj, primary_attr):
        return getattr(obj, primary_attr)

    if fallback_attrs:
        for attr in fallback_attrs:
            if hasattr(obj, attr):
                return getattr(obj, attr)

    return default


def extract_value_function(tree, selected_test_idx=None):
    """
    Extrahiert die Wertfunktion v(S) aus dem Baum.

    Die Wertfunktion bildet Mengen von Trainingsindizes auf ihre Accuracy ab.

    Parameters:
    -----------
    tree: list
        Die Baumstruktur
    selected_test_idx: int, optional
        Der ausgewählte Test-Index

    Returns:
    --------
    v: dict
        Die Wertfunktion, abgebildet als Dictionary {frozenset: float}
    """
    v = {}
    train_indices_set = set()

    # Sammle alle Trainingsindizes
    for level in tree:
        for node in level:
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])
            train_indices_set.update(train_ids)

    # Erstelle Wertfunktion für jede Menge von Trainingsindizes
    for level in tree:
        for node in level:
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])

            # Sample Accuracy für den ausgewählten Test-Index
            sample_acc = None
            if selected_test_idx is not None:
                sample_accs = safe_get_attr(node, 'sample_accs', ['sample_accuracies'], None)
                if sample_accs is not None and isinstance(sample_accs, dict):
                    if selected_test_idx in sample_accs:
                        sample_acc = sample_accs[selected_test_idx]

            # Fallback auf Overall Accuracy
            if sample_acc is None:
                sample_acc = safe_get_attr(node, 'overall_acc', ['overall_accuracy'], 0)

            # Leere Menge (Root-Knoten) hat Wert 0
            if not train_ids:
                v[frozenset()] = 0.0
            else:
                v[frozenset(train_ids)] = float(sample_acc) if sample_acc is not None else 0.0

    return v, train_indices_set


def compute_mobius_transform(v, train_indices_set, max_order=2):
    """
    Berechnet die Möbius-Transformation der Wertfunktion.

    Die Möbius-Transformation ist definiert als:
    a(v, S) = ∑_{T⊆S} (-1)^(|S|-|T|) v(T)

    Parameters:
    -----------
    v: dict
        Die Wertfunktion als Dictionary {frozenset: float}
    train_indices_set: set
        Menge aller Trainingsindizes
    max_order: int, optional
        Maximale Ordnung der Interaktionen

    Returns:
    --------
    a: dict
        Die Möbius-Transformation als Dictionary {frozenset: float}
    """
    a = {}

    # Für jede Teilmenge von Trainingsindizes bis zur max_order
    for S in powerset(train_indices_set, max_order):
        S_frozen = frozenset(S)
        a[S_frozen] = 0.0

        # Berechne a(v, S) nach der Formel
        for T in powerset(S):
            T_frozen = frozenset(T)
            # Wenn T nicht in v, setze v(T) = 0
            if T_frozen not in v:
                continue

            a[S_frozen] += ((-1) ** (len(S) - len(T))) * v[T_frozen]

    return a


def compute_discrete_derivative(v, S, T):
    """
    Berechnet die diskrete S-Ableitung von v an der Stelle T.

    Die diskrete S-Ableitung ist definiert als:
    ∆_S v(T) = ∑_{L⊆S} (-1)^(|S|-|L|) v(T∪L)

    Parameters:
    -----------
    v: dict
        Die Wertfunktion als Dictionary {frozenset: float}
    S: frozenset
        Die Menge für die Ableitung
    T: frozenset
        Der Punkt, an dem die Ableitung berechnet wird

    Returns:
    --------
    float: Die diskrete S-Ableitung von v an T
    """
    if S.issubset(T):
        return 0.0

    result = 0.0
    for L in powerset(S):
        L_frozen = frozenset(L)
        TL_frozen = frozenset(T.union(L_frozen))

        # Wenn T∪L nicht in v, setze v(T∪L) = 0
        v_TL = v.get(TL_frozen, 0.0)

        result += ((-1) ** (len(S) - len(L))) * v_TL

    return result


def calculate_faith_shap_detailed(tree, selected_test_idx=None, max_order=2):
    """
    Berechnet den Faith-SHAP Interaction Index nach dem Paper.

    Diese Implementierung folgt dem 'Faith-SHAP: The Faithful Shapley Interaction Index' Paper
    und berechnet eine genauere Version des Interaction SHAP Index.

    Parameters:
    -----------
    tree: list
        Die Baumstruktur
    selected_test_idx: int, optional
        Der ausgewählte Test-Index
    max_order: int, optional
        Die maximale Interaktionsordnung (standardmäßig 2)

    Returns:
    --------
    updated_tree: list
        Der aktualisierte Baum mit Faith-SHAP Interaction Index Werten
    """
    # Kopie des Baums erstellen
    updated_tree = copy.deepcopy(tree)

    # Wertfunktion extrahieren
    v, train_indices_set = extract_value_function(tree, selected_test_idx)

    # Möbius-Transformation berechnen
    a = compute_mobius_transform(v, train_indices_set, max_order)

    # Berechne Faith-SHAP Werte nach Formel (16) aus dem Paper
    faith_shap_values = {}

    for S in a.keys():
        if len(S) == 0:
            faith_shap_values[S] = a[S]  # EF-Shap_∅(v) = a(v, ∅)
            continue

        if len(S) > max_order:
            continue

        # EF-Shap_S(v) = a(v_S) + (-1)^|S| (|S|/(ℓ+|S|−|S|)) ∑_{T⊃S,T⊃ℓ} (|T|−1)/(|T|+ℓ−1−|S|) a(v_T)
        faith_shap = a[S]

        if len(S) == max_order:
            # Höchste Ordnung: Verwende Formel (17) für effizientere Berechnung
            # EF-Shap_S(v) = (2ℓ−1)! / ((ℓ−1)!)² × ∑_{T⊆[d]\S} ((ℓ+|T|−1)!(d−|T|−1)!) / ((d+ℓ−1)!) × ∆_S v(T)
            sum_term = 0.0
            for T_list in powerset(train_indices_set.difference(S)):
                T = frozenset(T_list)

                # Berechne Koeffizienten
                coef_num = factorial(max_order + len(T) - 1) * factorial(len(train_indices_set) - len(T) - 1)
                coef_denom = factorial(len(train_indices_set) + max_order - 1)
                coefficient = coef_num / coef_denom

                # Berechne ∆_S v(T)
                delta_S_v_T = compute_discrete_derivative(v, S, T)

                sum_term += coefficient * delta_S_v_T

            faith_shap = ((2 * max_order - 1) * factorial(max_order - 1)) / (factorial(max_order - 1) ** 2) * sum_term
        else:
            # Ordnung < max_order: Verwende Formel (16)
            sum_term = 0.0
            for T in a.keys():
                if not S.issubset(T) or len(T) <= len(S) or len(T) > max_order:
                    continue

                # Berechne Koeffizienten
                coef = (len(T) - 1) / (len(T) + max_order - 1 - len(S))

                sum_term += coef * a[T]

            faith_shap += ((-1) ** len(S)) * (len(S) / (max_order + len(S) - len(S))) * sum_term

        faith_shap_values[S] = faith_shap

    # Ordne die Faith-SHAP Werte den Knoten im Baum zu
    for level_idx, level in enumerate(updated_tree):
        for node_idx, node in enumerate(level):
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])

            if not train_ids:
                # Root-Knoten
                setattr(node, 'interaction_shap', 0.0)
                continue

            train_ids_frozen = frozenset(train_ids)

            # Finde den höchsten Faith-SHAP Wert bis zur max_order für diese Knotenmenge
            best_value = None
            for S in faith_shap_values.keys():
                if S.issubset(train_ids_frozen) and 1 < len(S) <= max_order:
                    if best_value is None or abs(faith_shap_values[S]) > abs(best_value):
                        best_value = faith_shap_values[S]

            # Wenn kein Wert gefunden wurde oder nur ein Trainingsindex vorhanden ist,
            # setze Interaction SHAP auf 0
            if best_value is None or len(train_ids) <= 1:
                interaction_shap = 0.0
            else:
                interaction_shap = best_value

            # Normalisierung: Werte zwischen -1 und 1
            interaction_shap = max(min(interaction_shap, 1.0), -1.0)

            # Dem Knoten hinzufügen
            setattr(node, 'interaction_shap', interaction_shap)

    return updated_tree


def factorial(n):
    """
    Berechnet die Fakultät einer Zahl.
    """
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def calculate_interaction_shap(tree, selected_test_idx=None):
    """
    Berechnet eine vereinfachte Version des Interaction SHAP Index für jeden Knoten im Baum.
    """
    # Kopie des Baums erstellen
    updated_tree = copy.deepcopy(tree)

    # Sammle alle einzigartigen Train-Indizes im Baum
    all_train_indices = set()
    for level in tree:
        for node in level:
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])
            all_train_indices.update(train_ids)

    # Berechne durchschnittliche Accuracy für jeden einzelnen Train-Index
    single_index_accs = {}
    for train_idx in all_train_indices:
        acc_sum = 0
        count = 0
        for level in tree:
            for node in level:
                train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'],
                                          [])
                if train_idx in train_ids and len(train_ids) == 1:
                    # Sample Accuracy für den ausgewählten Test-Index
                    sample_acc = None
                    if selected_test_idx is not None:
                        sample_accs = safe_get_attr(node, 'sample_accs', ['sample_accuracies'], None)
                        if sample_accs is not None and isinstance(sample_accs, dict):
                            if selected_test_idx in sample_accs:
                                sample_acc = sample_accs[selected_test_idx]

                    # Fallback auf Overall Accuracy
                    if sample_acc is None:
                        sample_acc = safe_get_attr(node, 'overall_acc', ['overall_accuracy'], 0)

                    if sample_acc is not None and isinstance(sample_acc, (int, float)):
                        acc_sum += float(sample_acc)
                        count += 1

        if count > 0:
            single_index_accs[train_idx] = acc_sum / count

    # Berechne Interaction SHAP für jeden Knoten
    for level_idx, level in enumerate(updated_tree):
        for node_idx, node in enumerate(level):
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])

            # Überspringen des Root-Knotens oder Knoten ohne Train-Indizes
            if not train_ids:
                setattr(node, 'interaction_shap', 0.0)
                continue

            # Für Knoten mit nur einem Train-Index ist der Interaction SHAP 0
            if len(train_ids) <= 1:
                setattr(node, 'interaction_shap', 0.0)
                continue

            # Sample Accuracy für den ausgewählten Test-Index
            sample_acc = None
            if selected_test_idx is not None:
                sample_accs = safe_get_attr(node, 'sample_accs', ['sample_accuracies'], None)
                if sample_accs is not None and isinstance(sample_accs, dict):
                    if selected_test_idx in sample_accs:
                        sample_acc = sample_accs[selected_test_idx]

            # Fallback auf Overall Accuracy
            if sample_acc is None:
                sample_acc = safe_get_attr(node, 'overall_acc', ['overall_accuracy'], 0)

            # Erwartete Accuracy basierend auf einzelnen Indizes
            if sample_acc is not None:
                expected_acc = sum(single_index_accs.get(idx, 0) for idx in train_ids) / len(train_ids)

                # Interaction SHAP ist die Differenz zwischen tatsächlicher und erwarteter Accuracy
                interaction_shap = float(sample_acc) - expected_acc

                # Normalisierung: Werte zwischen -1 und 1
                interaction_shap = max(min(interaction_shap, 1.0), -1.0)

                # Dem Knoten hinzufügen
                setattr(node, 'interaction_shap', interaction_shap)
            else:
                setattr(node, 'interaction_shap', 0.0)

    return updated_tree


def extract_interaction_shap(node):
    """
    Extrahiert den Interaction SHAP Index aus einem Knoten.
    """
    return safe_get_attr(node, 'interaction_shap', None)


def extract_accuracy_values_with_shap(node, selected_test_indices):
    """
    Extrahiert Accuracy-Werte und Interaction SHAP aus einem Knoten.
    """
    # Bestehende Logik für primary_acc
    primary_acc = None
    if selected_test_indices and len(selected_test_indices) > 0:
        selected_test_idx = selected_test_indices[0]
        sample_accs = safe_get_attr(node, 'sample_accs', ['sample_accuracies'], None)
        if sample_accs is not None and isinstance(sample_accs, dict):
            if selected_test_idx in sample_accs:
                primary_acc = sample_accs[selected_test_idx]

    # Bestehende Logik für overall_acc
    overall_acc = safe_get_attr(node, 'overall_acc', ['overall_accuracy'], None)

    # Bestehende Logik für secondary_acc
    secondary_acc = None
    if selected_test_indices and len(selected_test_indices) > 1:
        secondary_test_idx = selected_test_indices[1]
        sample_accs = safe_get_attr(node, 'sample_accs', ['sample_accuracies'], None)
        if sample_accs is not None and isinstance(sample_accs, dict):
            if secondary_test_idx in sample_accs:
                secondary_acc = sample_accs[secondary_test_idx]

    # Interaction SHAP Index extrahieren
    interaction_shap = extract_interaction_shap(node)

    return primary_acc, overall_acc, secondary_acc, interaction_shap


def add_interaction_shap_to_tree(tree, selected_test_idx=None, method='simple'):
    """
    Berechnet und fügt den Interaction SHAP Index zum Baum hinzu.

    Parameters:
    -----------
    tree: list
        Die Baumstruktur
    selected_test_idx: int, optional
        Der ausgewählte Test-Index
    method: str, optional
        Die Methode zur Berechnung des Interaction SHAP Index:
        - 'simple': Einfache Differenzberechnung
        - 'faith': Implementierung nach dem Faith-SHAP Paper

    Returns:
    --------
    updated_tree: list
        Der aktualisierte Baum mit Interaction SHAP-Werten
    """
    try:
        if method == 'faith':
            return calculate_faith_shap_detailed(tree, selected_test_idx)
        else:
            return calculate_interaction_shap(tree, selected_test_idx)
    except Exception as e:
        print(f"Fehler bei der Berechnung des Interaction SHAP Index: {str(e)}")
        # Fallback zur einfachen Methode
        return calculate_interaction_shap(tree, selected_test_idx)