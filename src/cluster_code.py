import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def perform_kmeans_clustering(data_attribution_path, n_clusters=2):
    """
    Führt K-means Clustering auf den Einflusswerten der Data Attribution Matrix durch.

    Args:
        data_attribution_path (str): Pfad zur CSV-Datei der Data Attribution Matrix.
        n_clusters (int): Anzahl der Cluster.

    Returns:
        tuple: (Data Attribution Matrix als DataFrame, K-means Labels als Array)
    """
    from sklearn.cluster import KMeans
    import pandas as pd

    # Lade die Data Attribution Matrix
    data_attribution_matrix = pd.read_csv(data_attribution_path, index_col=0)

    # Extrahiere die Einflusswerte aus allen Spalten außer der Indexspalte
    influence_values = data_attribution_matrix.values.flatten()  # Alle Werte aus der Matrix
    influence_values = influence_values[~pd.isnull(influence_values)]  # Entferne NaN-Werte

    print(f"Anzahl Einflusswerte: {len(influence_values)}")

    # K-means Clustering durchführen
    influence_values_reshaped = influence_values.reshape(-1, 1)  # Form für K-means anpassen
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(influence_values_reshaped)

    # Cluster-Zentren und Labels
    cluster_centers = kmeans.cluster_centers_.flatten()
    labels = kmeans.labels_

    print(f"Cluster-Zentren: {cluster_centers}")
    print(f"Anzahl Punkte in Cluster 1: {sum(labels == 0)}")
    print(f"Anzahl Punkte in Cluster 2: {sum(labels == 1)}")

    # Visualisierung der Verteilung und Cluster-Zentren
    plt.hist(influence_values, bins=50, alpha=0.7, color='blue', label="Daten")
    for i, center in enumerate(cluster_centers):
        plt.axvline(center, color=['orange', 'green'][i], linestyle='--', label=f"Cluster-{i+1} Zentrum: {center:.3f}")
    plt.title("Histogramm der Einflusswerte mit K-means Cluster-Zentren")
    plt.xlabel("Einflusswert")
    plt.ylabel("Häufigkeit")
    plt.legend()
    plt.show()

    return data_attribution_matrix, labels

def save_clusters_to_files(data, labels, file_path_cluster_1, file_path_cluster_2):
    """
    Speichert die Daten der Cluster in separaten Dateien.

    Args:
        data (pd.DataFrame): Original-Daten.
        labels (array-like): Cluster-Zugehörigkeit (0 oder 1).
        file_path_cluster_1 (str): Pfad für die Datei des ersten Clusters.
        file_path_cluster_2 (str): Pfad für die Datei des zweiten Clusters.
    """
    # Cluster 1 und Cluster 2 filtern
    cluster_1_data = data[labels == 0]
    cluster_2_data = data[labels == 1]

    # In Dateien speichern
    cluster_1_data.to_csv(file_path_cluster_1, index=False)
    cluster_2_data.to_csv(file_path_cluster_2, index=False)

    print(f"Cluster 1 gespeichert in: {file_path_cluster_1} mit {len(cluster_1_data)} Einträgen")
    print(f"Cluster 2 gespeichert in: {file_path_cluster_2} mit {len(cluster_2_data)} Einträgen")

# Beispielanwendung
data_attribution_path = "data_attribution_results/experiment_results_7000_neu_matrix.csv"

# K-means Clustering durchführen
data_attribution_matrix, labels = perform_kmeans_clustering(data_attribution_path)

# Cluster-Daten speichern
save_clusters_to_files(
    data=data_attribution_matrix,
    labels=labels,
    file_path_cluster_1="cluster_1_data.csv",
    file_path_cluster_2="cluster_2_data.csv",
)