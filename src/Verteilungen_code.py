"""Matplotlib/Seaborn plots for exploring per-example data attribution (influence) values."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec


class DataAttributionDistributions:
    def __init__(self, reduced_data_csv, attribution_csv, dataset_test=None):
        """
        Initialisiert die Verteilungsanalysen:
         - reduced_data_csv: Pfad zur CSV-Datei des reduzierten Trainingsdatensatzes.
         - attribution_csv: Pfad zur CSV-Datei mit der Influence-Matrix.
         - dataset_test: (Optional) Testdataset, falls Funktionen wie plot_influence_histogram
           einen Zugriff auf die Testbilder benötigen.
        """
        self.reduced_data_idx = pd.read_csv(reduced_data_csv)
        self.attr_matrix = pd.read_csv(attribution_csv)
        self.dataset_test = dataset_test

    def plot_all_influences_histogram(self, bins=50):
        """Histogram of all influence values pooled across every test instance."""
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        if not test_columns:
            print("Keine Testspalten in der Influence-Matrix gefunden.")
            return
        all_influence_values = self.attr_matrix[test_columns].values.flatten()
        all_influence_values = all_influence_values[~np.isnan(all_influence_values)]
        plt.figure(figsize=(10, 6))
        plt.hist(all_influence_values, bins=bins, color="lightgreen", edgecolor="black", alpha=0.8)
        plt.title("Histogramm der Einflusswerte (alle Testinstanzen)", fontsize=16)
        plt.xlabel("Einflusswert", fontsize=14)
        plt.ylabel("Anzahl", fontsize=14)
        plt.grid(True)
        plt.show()

    def plot_label_distribution(self, bins=None):
        """Histogram of class label frequencies in the reduced training dataset."""
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return
        labels = self.reduced_data_idx["Label"]
        if bins is None:
            bins = labels.nunique()
        plt.figure(figsize=(10, 6))
        plt.hist(labels, bins=bins, color="violet", edgecolor="black", alpha=0.8)
        plt.title("Histogramm der Labelverteilung", fontsize=16)
        plt.xlabel("Label", fontsize=14)
        plt.ylabel("Anzahl", fontsize=14)
        plt.xticks(sorted(labels.unique()))
        plt.grid(True)
        plt.show()

    def plot_label_influence_distribution(self, bins=50):
        """Grid of histograms showing the aggregated influence distribution per label."""
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        if not test_columns:
            print("Keine Testspalten in der Influence-Matrix gefunden.")
            return
        total_influence = self.attr_matrix[test_columns].sum(axis=1)
        labels = self.reduced_data_idx["Label"]
        df = pd.DataFrame({"Label": labels, "TotalInfluence": total_influence})
        unique_labels = sorted(df["Label"].unique())
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)
        for i, lab in enumerate(unique_labels):
            ax = axs[i // cols, i % cols]
            subset = df[df["Label"] == lab]["TotalInfluence"]
            ax.hist(subset, bins=bins, color="orange", edgecolor="black", alpha=0.8)
            ax.set_title("Label " + str(lab), fontsize=14)
            ax.set_xlabel("Gesamteinfluss", fontsize=12)
            ax.set_ylabel("Anzahl", fontsize=12)
        for j in range(i + 1, rows * cols):
            axs[j // cols, j % cols].axis("off")
        plt.suptitle("Verteilung der aggregierten Einflusswerte pro Label", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

    def plot_average_influence_per_test(self, bins=50):
        """Histogram of the mean influence value computed per test instance."""
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        if not test_columns:
            print("Keine Testspalten in der Influence-Matrix gefunden.")
            return
        average_influences = []
        for col in test_columns:
            values = self.attr_matrix[col].dropna().values
            if len(values) > 0:
                average_influences.append(np.mean(values))
        plt.figure(figsize=(10, 6))
        plt.hist(average_influences, bins=bins, color="coral", edgecolor="black", alpha=0.8)
        plt.title("Histogramm der durchschnittlichen Einflusswerte pro Testdatensatz", fontsize=16)
        plt.xlabel("Durchschnittlicher Einflusswert", fontsize=14)
        plt.ylabel("Anzahl Testdatensätze", fontsize=14)
        plt.grid(True)
        plt.show()

    def plot_average_influence_per_train(self, bins=50):
        """Histogram of the mean influence value computed per training example."""
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        if not test_columns:
            print("Keine Testspalten in der Influence-Matrix gefunden.")
            return
        avg_influence_per_train = self.attr_matrix[test_columns].mean(axis=1)
        plt.figure(figsize=(10, 6))
        plt.hist(avg_influence_per_train, bins=bins, color="mediumblue", edgecolor="black", alpha=0.8)
        plt.title("Histogramm des durchschnittlichen Einflusswerts pro Trainingsdatensatz", fontsize=16)
        plt.xlabel("Durchschnittlicher Einflusswert", fontsize=14)
        plt.ylabel("Anzahl Trainingsdatensätze", fontsize=14)
        plt.grid(True)
        plt.show()

    def plot_influence_histogram(self, test_idx, bins=50):
        """Histogram of influence values of all training examples for a single test index."""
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

    def plot_influence_by_label_for_test(self, test_idx, bins=50):
        """Grid of per-label histograms of influence values for a single test index."""
        col_name = "TestIdxPred_" + str(test_idx)
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return
        influence_values = self.attr_matrix[col_name]
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_values
        })
        df = df.dropna(subset=["Influence"])
        unique_labels = sorted(df["Label"].unique())
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)
        for i, lab in enumerate(unique_labels):
            ax = axs[i // cols, i % cols]
            subset = df[df["Label"] == lab]["Influence"]
            ax.hist(subset, bins=bins, color="lightcoral", edgecolor="black", alpha=0.8)
            ax.set_title(f"Label {lab}", fontsize=14)
            ax.set_xlabel("Einflusswert", fontsize=12)
            ax.set_ylabel("Anzahl", fontsize=12)
        for j in range(i + 1, rows * cols):
            axs[j // cols, j % cols].axis("off")
        plt.suptitle(f"Einflussverteilung pro Label für TestIDX {test_idx}", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

    def plot_influence_histogram_density(self, test_idx, bins=50):
        """Grid of per-label density (normalized) histograms of influence values for a test index."""
        col_name = f"TestIdxPred_{test_idx}"
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": self.attr_matrix[col_name]
        })
        df = df.dropna(subset=["Influence"])
        unique_labels = sorted(df["Label"].unique())
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)
        plt.suptitle(f"Relative Einflussverteilung (Dichte) pro Label für TestIDX {test_idx}", fontsize=16)
        for i, lab in enumerate(unique_labels):
            ax = axs[i // cols, i % cols]
            subset = df[df["Label"] == lab]["Influence"]
            ax.hist(subset, bins=bins, density=True, color="skyblue", edgecolor="black", alpha=0.8)
            ax.set_title(f"Label {lab}", fontsize=14)
            ax.set_xlabel("Einflusswert", fontsize=12)
            ax.set_ylabel("Dichte", fontsize=12)
        for j in range(i + 1, rows * cols):
            axs[j // cols, j % cols].axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

    def plot_average_influence_per_label(self, test_idx):
        """Bar chart of the mean influence value per label for a single test index."""
        col_name = f"TestIdxPred_{test_idx}"
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": self.attr_matrix[col_name]
        })
        df = df.dropna(subset=["Influence"])
        mean_influence = df.groupby("Label")["Influence"].mean().sort_index()
        plt.figure(figsize=(10, 6))
        plt.bar(mean_influence.index.astype(str), mean_influence.values,
                color="lightgreen", edgecolor="black", alpha=0.8)
        plt.title(f"Durchschnittlicher Einfluss pro Label (TestIDX {test_idx})", fontsize=16)
        plt.xlabel("Label", fontsize=14)
        plt.ylabel("Durchschnittlicher Einflusswert", fontsize=14)
        plt.grid(True, axis="y", alpha=0.5)
        plt.show()

    def plot_influence_boxplot_by_label(self, test_idx):
        """Boxplot of influence values grouped by label for a single test index."""
        col_name = f"TestIdxPred_{test_idx}"
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return
        label_mapping = {
            0: "T-shirt/top",
            1: "Trouser",
            2: "Pullover",
            3: "Dress",
            4: "Coat",
            5: "Sandal",
            6: "Shirt",
            7: "Sneaker",
            8: "Bag",
            9: "Ankle boot"
        }
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": self.attr_matrix[col_name]
        })
        df = df.dropna(subset=["Influence"])
        df["Label_desc"] = df["Label"].map(lambda x: f"{x}: {label_mapping.get(x, 'Unknown')}")
        order = [f"{i}: {label_mapping.get(i, 'Unknown')}" for i in range(10)]
        plt.figure(figsize=(12, 6))
        ax = sns.boxplot(x="Label_desc", y="Influence", hue="Label_desc",
                         data=df, order=order, palette="Set3", dodge=False)
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        plt.title(f"Boxplot der Einflusswerte pro Label für TestIDX {test_idx}", fontsize=16)
        plt.xlabel("Label", fontsize=14)
        plt.ylabel("Einflusswert", fontsize=14)
        plt.grid(True, axis="y", alpha=0.5)
        plt.show()

    def plot_overall_influence_boxplot(self):
        """
        Plottet einen Boxplot der durchschnittlichen Einflusswerte (über alle Test-Indizes)
        pro Label für den gesamten Datensatz.
        Die durchschnittlichen Einflusswerte werden als Mittelwert über alle Test-Indizes berechnet.
        """
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        if not test_columns:
            print("Keine Testspalten in der Influence-Matrix gefunden.")
            return
        avg_influence = self.attr_matrix[test_columns].mean(axis=1)
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "AvgInfluence": avg_influence
        })
        df = df.dropna(subset=["AvgInfluence"])
        label_mapping = {
            0: "T-shirt/top",
            1: "Trouser",
            2: "Pullover",
            3: "Dress",
            4: "Coat",
            5: "Sandal",
            6: "Shirt",
            7: "Sneaker",
            8: "Bag",
            9: "Ankle boot"
        }
        df["Label_desc"] = df["Label"].map(lambda x: f"{x}: {label_mapping.get(x, 'Unknown')}")
        order = [f"{i}: {label_mapping.get(i, 'Unknown')}" for i in range(10)]
        plt.figure(figsize=(12, 6))
        ax = sns.boxplot(x="Label_desc", y="AvgInfluence", hue="Label_desc",
                         data=df, order=order, palette="Set3", dodge=False)
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        plt.title("Boxplot der durchschnittlichen Einflusswerte pro Label", fontsize=16)
        plt.xlabel("Label", fontsize=14)
        plt.ylabel("Durchschnittlicher Einflusswert", fontsize=14)
        plt.grid(True, axis="y", alpha=0.5)
        plt.show()

    def plot_avg_influence_with_std(self, test_idx):
        """
        Berechnet und plottet den durchschnittlichen Einfluss pro Label (für einen gegebenen Test-Index)
        zusammen mit Fehlerbalken, die die Standardabweichung der Einflusswerte darstellen.
        Die Labels werden inklusive ihrer Beschreibung (z. B. "0: T-shirt/top") auf der x-Achse angezeigt.
        """
        col_name = f"TestIdxPred_{test_idx}"
        if col_name not in self.attr_matrix.columns:
            print(f"Spalte {col_name} nicht gefunden.")
            return
        if "Label" not in self.reduced_data_idx.columns:
            print("Spalte 'Label' nicht gefunden in reduced_data_idx.")
            return

        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": self.attr_matrix[col_name]
        })
        df = df.dropna(subset=["Influence"])

        grouped = df.groupby("Label")["Influence"]
        means = grouped.mean()
        stds = grouped.std()

        label_mapping = {
            0: "T-shirt/top",
            1: "Trouser",
            2: "Pullover",
            3: "Dress",
            4: "Coat",
            5: "Sandal",
            6: "Shirt",
            7: "Sneaker",
            8: "Bag",
            9: "Ankle boot"
        }

        labels_sorted = sorted(means.index)
        x_labels = [f"{label}: {label_mapping.get(label, 'Unknown')}" for label in labels_sorted]
        mean_vals = [means[label] for label in labels_sorted]
        std_vals = [stds[label] for label in labels_sorted]

        plt.figure(figsize=(10, 6))
        x = range(len(x_labels))
        plt.bar(x, mean_vals, yerr=std_vals, color="lightgreen", edgecolor="black", alpha=0.8, capsize=5)
        plt.xticks(x, x_labels, rotation=45)
        plt.xlabel("Label", fontsize=14)
        plt.ylabel("Durchschnittlicher Einflusswert", fontsize=14)
        plt.title(f"Durchschnittlicher Einfluss pro Label mit Standardabweichung (TestIDX {test_idx})", fontsize=16)
        plt.grid(True, axis="y", alpha=0.5)
        plt.tight_layout()
        plt.show()
