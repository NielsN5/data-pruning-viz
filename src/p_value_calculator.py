"""
P-Wert Rechner
======================

Dieses Modul implementiert die Berechnung von p-Werten für die Baum-Visualisierung.
"""

import numpy as np
from scipy import stats


def calculate_p_values(tree, selected_test_idx=None):
    """
    Berechnet p-Werte für den Baum mit Binomialtest.

    Parameters:
    -----------
    tree: list
        Die Baumstruktur
    selected_test_idx: int, optional
        Der ausgewählte Test-Index, für den die p-Werte berechnet werden sollen

    Returns:
    --------
    dict
        Ein Dictionary mit Knoten-Trainingsindizes-Tuple als Schlüssel und p-Werten als Werte
    """
    import warnings

    # Hilfsfunktion für sichere Attributzugriffe
    def safe_get_attr(obj, attr, fallbacks=None, default=None):
        if hasattr(obj, attr) and getattr(obj, attr) is not None:
            return getattr(obj, attr)
        if fallbacks:
            for fallback in fallbacks:
                if hasattr(obj, fallback) and getattr(obj, fallback) is not None:
                    return getattr(obj, fallback)
        if isinstance(obj, dict):
            if attr in obj and obj[attr] is not None:
                return obj[attr]
            if fallbacks:
                for fallback in fallbacks:
                    if fallback in obj and obj[fallback] is not None:
                        return obj[fallback]
        return default

    # Hilfsfunktion für Binomialtest, die mit beiden SciPy-Versionen funktioniert
    def safe_binomial_test(successes, trials, p=0.5, alternative='two-sided'):
        """
        Führt einen Binomialtest durch und ist kompatibel mit älteren und neueren SciPy-Versionen.
        """
        try:
            # Versuche zuerst binomtest (neuere SciPy-Version)
            result = stats.binomtest(successes, trials, p=p, alternative=alternative)
            return result.pvalue
        except AttributeError:
            try:
                # Fallback auf binom_test (ältere SciPy-Version)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return stats.binom_test(successes, trials, p=p, alternative=alternative)
            except AttributeError:
                # Wenn beide nicht funktionieren, implementiere eine eigene Version
                if alternative == 'two-sided':
                    # Für zweiseitigen Test
                    p_one_side = stats.binom.cdf(min(successes, trials - successes), trials, p)
                    return min(1.0, 2.0 * p_one_side)
                elif alternative == 'less':
                    return stats.binom.cdf(successes, trials, p)
                else:  # 'greater'
                    return 1.0 - stats.binom.cdf(successes - 1, trials, p)

    # Berechne p-Werte für jeden Knoten im Baum
    p_values = {}

    # Root-Knoten finden
    root = None
    for n in tree[0]:
        root = n
        break

    if not root:
        return p_values

    # Extrahiere Root-Predictions für den ausgewählten Test-Index
    root_predictions = None
    if hasattr(root, 'predictions'):
        root_predictions = root.predictions
        if selected_test_idx is not None and hasattr(root, 'test_idcs'):
            if selected_test_idx in root.test_idcs:
                idx = root.test_idcs.index(selected_test_idx)
                if isinstance(root_predictions, list) and idx < len(root_predictions):
                    root_predictions = root_predictions[idx]

    # Labels finden für den ausgewählten Test-Index
    true_labels = None
    if hasattr(root, 'labels'):
        true_labels = root.labels
        if selected_test_idx is not None and hasattr(root, 'test_idcs'):
            if selected_test_idx in root.test_idcs:
                idx = root.test_idcs.index(selected_test_idx)
                if isinstance(true_labels, list) and idx < len(true_labels):
                    true_labels = true_labels[idx]

    # Wenn keine Labels gefunden, versuche andere Attribute
    if true_labels is None:
        fallbacks = ['y_true', 'y', 'target', 'true']
        for attr in fallbacks:
            if hasattr(root, attr):
                true_labels = getattr(root, attr)
                break

    # Wenn wir immer noch keine Labels haben, können wir keine p-Werte berechnen
    if true_labels is None or root_predictions is None:
        return p_values

    # Root-Accuracy berechnen als Baseline
    if isinstance(root_predictions, np.ndarray) and len(root_predictions.shape) > 1:
        # Für mehrere Klassen (z.B. Logits)
        root_preds = np.argmax(root_predictions, axis=1)
    else:
        # Für einzelne Klasse
        root_preds = root_predictions

    # Label-Format anpassen
    if isinstance(true_labels, np.ndarray):
        true_labels_array = true_labels
    else:
        true_labels_array = np.array(true_labels)

    # Korrekte Vorhersagen zählen
    root_correct = (root_preds == true_labels_array)
    root_accuracy = np.mean(root_correct)
    total_samples = len(true_labels_array)

    # p-Werte für alle anderen Knoten berechnen
    for level in tree:
        for node in level:
            # Train-IDs extrahieren
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])
            key = tuple(sorted(train_ids))

            # Root-Knoten überspringen
            if len(key) == 0:
                continue

            # Predictions für den aktuellen Knoten extrahieren
            predictions = None
            if hasattr(node, 'predictions'):
                predictions = node.predictions
                if selected_test_idx is not None and hasattr(node, 'test_idcs'):
                    if selected_test_idx in node.test_idcs:
                        idx = node.test_idcs.index(selected_test_idx)
                        if isinstance(predictions, list) and idx < len(predictions):
                            predictions = predictions[idx]

            # Wenn keine Predictions, können wir keinen p-Wert berechnen
            if predictions is None:
                continue

            # Predictions in gleiche Form wie Root bringen
            if isinstance(predictions, np.ndarray) and len(predictions.shape) > 1:
                node_preds = np.argmax(predictions, axis=1)
            else:
                node_preds = predictions

            # Korrekte Vorhersagen für diesen Knoten zählen
            node_correct = (node_preds == true_labels_array)
            node_accuracy = np.mean(node_correct)

            # Differenz zur Root-Accuracy
            count_root_correct = np.sum(root_correct)
            count_node_correct = np.sum(node_correct)

            # Binomialtest verwenden, um zu testen, ob die Differenz signifikant ist
            if count_root_correct != count_node_correct:
                # Verwende die sichere Binomialtest-Funktion
                p_value = safe_binomial_test(
                    count_node_correct,
                    total_samples,
                    p=root_accuracy,
                    alternative='two-sided'
                )
                p_values[key] = p_value

    return p_values