"""Computes per-(train, test) influence matrices from random-subset training-run experiments:
influence = mean accuracy on a test example when a training example was included minus when it
was excluded, aggregated over many experiment runs."""

import pandas as pd
import numpy as np
import os
from tqdm import tqdm  # Für Progressbar


class DataAttributionCalculator:
    """Turns experiment CSVs (one row per run, one column per train/test index) into influence matrices."""

    def __init__(self, experiment_files, output_dir="data_attribution_results"):
        self.experiment_files = experiment_files
        self.output_dir = output_dir
        self.influence_matrices = []
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def calculate_all_attribution_matrices(self):
        """Runs calculate_attribution_matrix for every experiment file that exists on disk."""
        for file_path in self.experiment_files:
            if os.path.exists(file_path):
                self.calculate_attribution_matrix(file_path)
            else:
                print(f"Datei nicht gefunden: {file_path}")

    def calculate_attribution_matrix(self, file_path):
            """Computes the influence matrix (train x test) for a single experiment CSV."""

            # CSV-Datei laden
            df = pd.read_csv(file_path)
            print(f"Datei geladen: {file_path}")

            # Spalten identifizieren
            train_columns = [col for col in df.columns if "TrainIdx_" in col]
            test_columns = [col for col in df.columns if "TestIdxPred_" in col]

            # Erstelle eine leere Einflussmatrix
            influence_matrix = np.zeros((len(train_columns), len(test_columns)))

            # Progressbar für die Berechnung (eine Zeile für Updates)
            for i, train_col in enumerate (tqdm (train_columns,desc="Trainingsspalten berechnen", unit="Spalte")):
                train_active = df[train_col].values
                for j, test_col in enumerate(test_columns):
                    col_array = df[test_col].values
                    correct_with_train = np.mean(col_array[train_active])
                    correct_without_train = np.mean(col_array[~train_active])
                    influence_matrix[i, j] = correct_with_train - correct_without_train

            self.influence_matrices.append(influence_matrix)
            return influence_matrix

    def safe_influence_matrices(self):
        """Writes every computed influence matrix to a CSV file in output_dir."""
        # Speichern der Einflussmatrix
        for i, file_path in enumerate(self.experiment_files):
            file_name = os.path.basename(file_path).replace(".csv", "_matrix.csv")
            output_path = os.path.join(self.output_dir, file_name)

            # Konvertiere das numpy-Array in einen pandas DataFrame
            train_columns = [f"TrainIdx_{i}" for i in range(self.influence_matrices[i].shape[0])]
            test_columns = [f"TestIdxPred_{j}" for j in range(self.influence_matrices[i].shape[1])]

            matrix_df = pd.DataFrame(self.influence_matrices[i], index=train_columns, columns=test_columns)

            # Speichern der Matrix
            matrix_df.to_csv(output_path, index=True)
            print(f"Einflussmatrix gespeichert: {output_path}")


