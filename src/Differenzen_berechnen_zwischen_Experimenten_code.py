import pandas as pd

def find_common_ids(reduced_datasets):
    """
    Findet die gemeinsamen IDs zwischen den reduzierten Datensätzen der Experimente.
    """
    datasets = {key: pd.read_csv(path)["ID"].astype(str) for key, path in reduced_datasets.items()}
    common_ids = set(datasets["2000"]).intersection(datasets["4000"]).intersection(datasets["7000"])
    return common_ids


def calculate_average_influences_for_overlap(common_ids, influence_matrices):
    """
    Berechnet die Durchschnittseinflüsse für die gemeinsamen IDs (Überschneidungen) zwischen den Experimenten.
    """
    averages = {}
    for exp, matrix_path in influence_matrices.items():
        # Einflussmatrix laden
        influence_matrix = pd.read_csv(matrix_path, index_col=0)

        # Filtere die Zeilen und Spalten der gemeinsamen IDs
        train_ids = [f"TrainIdx_{id}" for id in common_ids if f"TrainIdx_{id}" in influence_matrix.index]
        test_ids = [f"TestIdxPred_{id}" for id in common_ids if f"TestIdxPred_{id}" in influence_matrix.columns]

        filtered_matrix = influence_matrix.loc[train_ids, test_ids]

        # Durchschnitt berechnen
        avg_influence = filtered_matrix.mean().mean()
        averages[exp] = avg_influence

    return averages


def calculate_differences_for_overlap(average_influences):
    """
    Berechnet die Differenzen zwischen den Durchschnittseinflüssen der gemeinsamen IDs.
    """
    experiments = list(average_influences.keys())
    differences = {}

    for i in range(len(experiments)):
        for j in range(i + 1, len(experiments)):
            exp_a, exp_b = experiments[i], experiments[j]
            differences[f"{exp_a} vs {exp_b}"] = average_influences[exp_b] - average_influences[exp_a]

    return differences
