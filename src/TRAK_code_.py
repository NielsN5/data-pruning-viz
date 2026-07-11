# trak_plots.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from torchvision import datasets, transforms
import matplotlib.gridspec as gridspec


class DataAttributionPlotter:
    def __init__(self, experiment_csv, reduced_data_csv, attribution_csv,
                 dataset_train, dataset_test, swap_idx=False):
        """
        Initialisiert den Plotter:
         - experiment_csv: Pfad zur CSV-Datei mit den Experiment-Ergebnissen.
         - reduced_data_csv: Pfad zur CSV-Datei des reduzierten Trainingsdatensatzes.
         - attribution_csv: Pfad zur CSV-Datei mit der Influence-Matrix.
         - dataset_train: Trainingsdataset (z.B. FashionMNIST).
         - dataset_test: Testdataset (z.B. FashionMNIST).
         - swap_idx: Falls True, wird direkt mit den Indexen gearbeitet.
        """
        self.experiment_df = pd.read_csv(experiment_csv)
        self.reduced_data_idx = pd.read_csv(reduced_data_csv)
        self.attr_matrix = pd.read_csv(attribution_csv)
        self.dataset_train = dataset_train
        self.dataset_test = dataset_test
        self.SWAP_IDX = swap_idx
        # Berechnung der maximalen Einflusswerte wird hier für andere Zwecke verwendet
        self.test_influence_values = self.compute_test_influence_values()

    def compute_test_influence_values(self):
        """
        Extrahiert alle Testspalten aus der Influence-Matrix und berechnet für jede
        den höchsten Einflusswert.
        """
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        test_influence_values = {}
        for col in test_columns:
            parts = col.split("_")
            if len(parts) > 1:
                try:
                    test_id = int(parts[1])
                except ValueError:
                    continue
                test_influence_values[test_id] = self.attr_matrix[col].max()
        return test_influence_values

    def get_image_title(self, train_idx, test_idx):
        """
        Erzeugt einen Titel-String für ein Trainingsbild, basierend auf den
        Werten aus der Experiment-CSV.
        """
        train_col_name = "TrainIdx_" + str(train_idx)
        test_col_name = "TestIdxPred_" + str(test_idx)
        train_col = self.experiment_df[train_col_name]
        test_col = self.experiment_df[test_col_name]
        train_active = (train_col == 1)
        s = "\n"
        s += f"{np.sum(train_active)}/{len(train_active)} ({str(np.sum(train_active) / len(train_active))[:4]}) \n"
        s += f"{np.sum(test_col[train_active])}/{np.sum(train_active)} ({str(np.sum(test_col[train_active]) / np.sum(train_active))[:4]})\n"
        s += f"{np.sum(test_col[~train_active])}/{np.sum(~train_active)} ({str(np.sum(test_col[~train_active]) / np.sum(~train_active))[:4]})"
        return s

    def plot_top_influences(self, test_idx, group_label="", top=10, offset=0):
        """
        Plottet für die Testinstanz mit der angegebenen test_idx in einem einzigen Figure:
         - Obere Zeile: Trainingsbilder mit den höchsten Einflusswerten (Top 10).
         - Mittlere Zeile: Das Testbild.
         - Untere Zeile: Trainingsbilder mit den niedrigsten Einflusswerten (Bottom 10).

        Zusätzlich wird über die Figure eine Überschrift (suptitle) eingeblendet, die den
        Gruppen-Namen (group_label) und den Hinweis enthält, dass es sich um das Experiment
        mit 7000 Experimenten und 10000 Datenpunkten handelt.
        """
        col_name = "TestIdxPred_" + str(test_idx)
        col = self.attr_matrix[col_name]
        # Top 10: Trainingsbeispiele mit dem höchsten Einfluss (Maximum)
        col_sorted_top = col.argsort()[-top:][::-1]
        # Bottom 10: Trainingsbeispiele mit dem niedrigsten Einfluss (Minimum, also am negativsten)
        col_sorted_low = col.argsort()[:top]

        img, label = self.dataset_test[test_idx + offset]
        n_cols = top
        fig = plt.figure(figsize=(24, 18))
        gs = gridspec.GridSpec(3, n_cols, height_ratios=[1, 0.5, 1])
        gs.update(wspace=0.3, hspace=0.3)
        fig.subplots_adjust(top=0.92, bottom=0.08, left=0.05, right=0.95)
        fig.suptitle(f"{group_label} - Experiment: 7000 Experimente, 10000 Datenpunkte", fontsize=22)

        # Obere Zeile: Top 10 Einflüsse (höchste Werte)
        for i, idx in enumerate(col_sorted_top):
            ax = fig.add_subplot(gs[0, i])
            if not self.SWAP_IDX:
                train_idx = self.reduced_data_idx.iloc[idx]["ID"]
            else:
                train_idx = idx
            train_img, train_label = self.dataset_train[train_idx]
            title = self.get_image_title(idx, test_idx)
            ax.imshow(train_img[0].numpy(), cmap="gray")
            ax.set_title("\n Train IDX: " + str(train_idx) +
                         "\nLabel: " + str(train_label) +
                         "\n" + str(col[idx])[0:6] +
                         "\n" + title, fontsize=14)
            ax.axis("off")

        # Mittlere Zeile: Testbild
        ax_test = fig.add_subplot(gs[1, :])
        ax_test.imshow(img[0].numpy(), cmap="gray")
        ax_test.set_title("\n Test IDX: " + str(test_idx) + "\nLabel: " + str(label), fontsize=14)
        ax_test.axis("off")

        # Untere Zeile: Bottom 10 Einflüsse (niedrigste, also am negativsten)
        for i, idx in enumerate(col_sorted_low):
            ax = fig.add_subplot(gs[2, i])
            if not self.SWAP_IDX:
                train_idx = self.reduced_data_idx.iloc[idx]["ID"]
            else:
                train_idx = idx
            train_img, train_label = self.dataset_train[train_idx]
            title = self.get_image_title(idx, test_idx)
            ax.imshow(train_img[0].numpy(), cmap="gray")
            ax.set_title("\n Train IDX: " + str(train_idx) +
                         "\nLabel: " + str(train_label) +
                         "\n" + str(col[idx])[0:6] +
                         "\n" + title, fontsize=14)
            ax.axis("off")
        plt.show()

    def auto_select_tests(self, top_n=10, random_n=20):
        """
        Wählt automatisch Testinstanzen aus:
         - top_n Instanzen mit den höchsten Einflusswerten (basierend auf dem Maximum).
         - top_n Instanzen mit den niedrigsten Einflusswerten (basierend auf dem Minimum, also am negativsten).
         - random_n zufällige Testinstanzen.
        """
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]

        top_test_values = {}
        bottom_test_values = {}

        for col in test_columns:
            try:
                test_id = int(col.split("_")[1])
            except (IndexError, ValueError):
                continue
            values = self.attr_matrix[col]
            top_test_values[test_id] = values.max()
            bottom_test_values[test_id] = values.min()

        # Top-Tests: Sortierung nach maximalem Einflusswert (höchste Werte zuerst)
        sorted_top = sorted(top_test_values.items(), key=lambda x: x[1], reverse=True)
        top_tests = [test for test, val in sorted_top[:top_n]]

        # Bottom-Tests: Sortierung nach minimalem Einflusswert (am negativsten zuerst)
        sorted_bottom = sorted(bottom_test_values.items(), key=lambda x: x[1])
        bottom_tests = [test for test, val in sorted_bottom[:top_n]]

        # Zufällige Testfälle
        random_tests = random.sample(list(top_test_values.keys()), random_n)

        return top_tests, bottom_tests, random_tests

    def plot_manual_tests(self, test_indices, group_label="Manual", top=10, offset=0):
        """
        Plottet manuell die Testinstanzen, deren Indizes in test_indices enthalten sind.
        """
        for test_idx in test_indices:
            self.plot_top_influences(test_idx=test_idx, group_label=group_label, top=top, offset=offset)
            print("\n" * 3)

    def plot_influence_histogram(self, test_idx, bins=50):
        """
        Plottet ein Histogramm der Einflusswerte für die angegebene Testinstanz (test_idx).
        """
        col_name = "TestIdxPred_" + str(test_idx)
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        influence_values = self.attr_matrix[col_name]
        plt.figure(figsize=(10, 6))
        plt.hist(influence_values, bins=bins, color="skyblue", edgecolor="black", alpha=0.8)
        plt.title(f"Histogramm der Einflusswerte für TestIDX {test_idx}", fontsize=16)
        plt.xlabel("Einflusswert", fontsize=14)
        plt.ylabel("Anzahl", fontsize=14)
        plt.grid(True)
        plt.show()

    def select_high_variance_tests(self, top_n=10):
        """
        Wählt Testinstanzen aus, bei denen der Unterschied zwischen
        hohem und niedrigem Einflusswert (Spannweite) am größten ist.
        """
        test_variance = {}
        # Filtere alle Spalten, die mit "TestIdxPred_" beginnen.
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]

        for col in test_columns:
            try:
                # Extrahiere die Test-ID aus dem Spaltennamen
                test_id = int(col.split("_")[1])
            except (IndexError, ValueError):
                continue
            influence_values = self.attr_matrix[col]
            max_influence = influence_values.max()
            min_influence = influence_values.min()
            range_influence = max_influence - min_influence  # Spannweite der Einflüsse

            test_variance[test_id] = range_influence

        # Sortiere nach Spannweite (absteigend) und wähle die Top-N aus
        sorted_tests = sorted(test_variance.items(), key=lambda x: x[1], reverse=True)
        high_variance_tests = [test for test, _ in sorted_tests[:top_n]]

        return high_variance_tests
