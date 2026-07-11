import pandas as pd
import numpy as np
import json
import math


class EChartsAttributionDistributions:
    def __init__(self, reduced_data_csv, attribution_csv, dataset_test=None):
        """
        Initialisiert die Verteilungsanalysen mit ECharts:
         - reduced_data_csv: Pfad zur CSV-Datei des reduzierten Trainingsdatensatzes.
         - attribution_csv: Pfad zur CSV-Datei mit der Influence-Matrix.
         - dataset_test: (Optional) Testdataset, falls Funktionen spezifische Zugriffe benötigen.
        """
        # Lade nur die benötigten Spalten für den Basisdatensatz
        self.reduced_data_idx = pd.read_csv(reduced_data_csv, usecols=["Label"])

        # Speichere den Pfad zur attribution_csv für späteres Lesen
        self.attribution_csv_path = attribution_csv
        self.dataset_test = dataset_test
        self.label_mapping = {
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

        # Überprüfen, ob die Dateien existieren und lesbar sind
        test_columns = self._get_test_columns()
        if not test_columns:
            print("Warnung: Keine Test-Spalten in der Influence-Matrix gefunden.")

    def _get_test_columns(self):
        """Helper-Methode, um alle Test-Spalten zu identifizieren."""
        try:
            # Nur die Spaltenheader lesen, nicht die Daten
            columns = pd.read_csv(self.attribution_csv_path, nrows=0).columns
            test_columns = [col for col in columns if col.startswith("TestIdxPred_")]
            return test_columns
        except Exception as e:
            print(f"Fehler beim Lesen der Spaltenheader: {str(e)}")
            return []

    def _sample_data(self, data, max_points=10000):
        """Reduziert die Anzahl der Datenpunkte für die Visualisierung."""
        if len(data) > max_points:
            if isinstance(data, pd.DataFrame) and 'Label' in data.columns:
                # Stratifiziertes Sampling
                sample_frac = max_points / len(data)
                return data.groupby('Label').apply(lambda x: x.sample(frac=sample_frac)).reset_index(drop=True)
            else:
                # Einfaches Zufallssampling
                indices = np.random.choice(len(data), max_points, replace=False)
                if isinstance(data, pd.DataFrame):
                    return data.iloc[indices]
                elif isinstance(data, np.ndarray):
                    return data[indices]
                else:
                    return [data[i] for i in indices]
        return data

    def _auto_bins(self, data_length):
        """Passt die Anzahl der Bins basierend auf der Datenmenge an."""
        if data_length > 100000:
            return 20
        elif data_length > 10000:
            return 30
        elif data_length > 1000:
            return 40
        else:
            return 50

    def plot_all_influences_histogram(self, bins=50):
        """Plottet ein Histogramm aller Einflusswerte mit ECharts."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Daten wie in der ursprünglichen Methode aufbereiten
        sample_size = 500000
        chunk_size = 1000

        influence_values = []
        total_read = 0

        for chunk in pd.read_csv(self.attribution_csv_path, usecols=test_columns, chunksize=chunk_size):
            values = chunk.values.flatten()
            values = values[~np.isnan(values)]

            if len(values) > 0:
                if total_read + len(values) <= sample_size:
                    influence_values.extend(values)
                    total_read += len(values)
                else:
                    remaining = sample_size - total_read
                    if remaining > 0:
                        sample_indices = np.random.choice(len(values), remaining, replace=False)
                        influence_values.extend(values[sample_indices])
                        total_read += remaining
                    break

            if total_read >= sample_size:
                break

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(influence_values))

        # Histogramm berechnen
        hist, bin_edges = np.histogram(influence_values, bins=bins)

        # Mittelpunkte der Bins für die x-Achse berechnen
        bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

        # ECharts-Konfiguration erstellen
        option = {
            "title": {
                "text": "Histogramm der Einflusswerte",
                "subtext": f"Stichprobe von max. {sample_size} Werten",
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"}
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "dataZoom": {"title": "Zoom"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Einflusswert",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": [f"{x:.2f}" for x in bin_centers],
                "axisLabel": {
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Anzahl",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100}
            ],
            "series": [{
                "data": hist.tolist(),
                "type": "bar",
                "itemStyle": {"color": "#90EE90"},  # lightgreen
                "emphasis": {
                    "itemStyle": {"color": "#32CD32"}  # limegreen
                },
                "name": "Anzahl",
                "barWidth": "90%"
            }]
        }

        return option

    def plot_label_distribution(self, bins=None):
        """Plottet ein Histogramm der Labelverteilung mit ECharts."""
        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        labels = self.reduced_data_idx["Label"]

        # Zähle die Häufigkeit jedes Labels
        label_counts = labels.value_counts().sort_index()

        # Label-Beschreibungen für Tooltips vorbereiten
        x_labels = []
        for label in label_counts.index:
            x_labels.append(f"{label}: {self.label_mapping.get(label, 'Unbekannt')}")

        # ECharts-Konfiguration erstellen
        option = {
            "title": {
                "text": "Verteilung der Labels",
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "item"
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Label",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": x_labels,
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Anzahl",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "series": [{
                "data": label_counts.values.tolist(),
                "type": "bar",
                "itemStyle": {"color": "#EE82EE"},  # violet
                "emphasis": {
                    "itemStyle": {"color": "#9932CC"}  # darkorchid
                },
                "name": "Anzahl",
                "barWidth": "60%"
            }]
        }

        return option

    def plot_label_influence_distribution(self, bins=50):
        """Plottet die Verteilung der aggregierten Einflusswerte pro Label mit ECharts."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Wir lesen die Daten in Chunks und berechnen den Durchschnitt pro Zeile
        chunk_size = 1000
        max_samples_per_label = 2000

        # Dictionary zur Speicherung der Einflusswerte pro Label
        label_influences = {}

        for label in self.reduced_data_idx["Label"].unique():
            label_influences[label] = []

        # Lade und verarbeite die Daten in Chunks
        total_rows = 0
        for i, chunk in enumerate(pd.read_csv(self.attribution_csv_path, chunksize=chunk_size)):
            # Nur die Test-Spalten behalten
            chunk = chunk[test_columns]

            # Berechne die Summe der Einflüsse pro Zeile
            chunk_sum = chunk.sum(axis=1, skipna=True)

            # Kombiniere mit Labels für diesen Chunk
            chunk_labels = self.reduced_data_idx.iloc[i * chunk_size:(i + 1) * chunk_size]["Label"]

            # Füge die Werte dem entsprechenden Label hinzu
            for j, (label, influence) in enumerate(zip(chunk_labels, chunk_sum)):
                if len(label_influences[label]) < max_samples_per_label:
                    label_influences[label].append(influence)

            # Prüfe, ob wir genug Samples für jedes Label haben
            all_satisfied = True
            for label, influences in label_influences.items():
                if len(influences) < max_samples_per_label:
                    all_satisfied = False
                    break

            if all_satisfied:
                break

            total_rows += len(chunk)

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            # Ein angemessener Wert für die Visualisierung
            bins = min(50, self._auto_bins(max([len(inf) for inf in label_influences.values()])))

        # Bestimme das gewünschte Layout für die Subplots
        unique_labels = sorted(label_influences.keys())
        n_labels = len(unique_labels)

        # Für ein Grid-Layout mit 3 Spalten
        cols = 3
        rows = math.ceil(n_labels / cols)

        # Berechne die Layout-Parameter für jeden Subplot
        options = []

        for i, label in enumerate(unique_labels):
            values = label_influences[label]
            hist, bin_edges = np.histogram(values, bins=bins)
            bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

            # Erstelle ein separates ECharts-Objekt für jeden Subplot
            subplot_option = {
                "title": {
                    "text": f"Label {label}: {self.label_mapping.get(label, 'Unbekannt')}",
                    "left": "center",
                    "textStyle": {"fontSize": 14}
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"}
                },
                "grid": {
                    "left": "15%",
                    "right": "10%",
                    "top": "20%",
                    "bottom": "15%",
                    "containLabel": True
                },
                "xAxis": {
                    "type": "category",
                    "name": "Gesamteinfluss",
                    "nameLocation": "middle",
                    "nameGap": 25,
                    "data": [f"{x:.2f}" for x in bin_centers],
                    "axisLabel": {"rotate": 45, "fontSize": 9}
                },
                "yAxis": {
                    "type": "value",
                    "name": "Anzahl",
                    "nameLocation": "middle",
                    "nameGap": 30
                },
                "series": [{
                    "data": hist.tolist(),
                    "type": "bar",
                    "itemStyle": {"color": "orange", "opacity": 0.8},
                    "emphasis": {"itemStyle": {"opacity": 1}},
                    "name": f"Label {label}",
                    "barWidth": "80%"
                }]
            }

            options.append(subplot_option)

        # Hauptoption für das Gesamtlayout
        main_option = {
            "title": {
                "text": "Verteilung der aggregierten Einflusswerte pro Label",
                "subtext": f"Stichprobe (max. {max_samples_per_label} pro Label)",
                "left": "center",
                "top": "0%",
                "textStyle": {"fontSize": 18}
            },
            "charts": options,
            "rows": rows,
            "cols": cols
        }

        return main_option

    def plot_average_influence_per_test(self, bins=50):
        """Plottet ein Histogramm der durchschnittlichen Einflusswerte pro Testdatensatz."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Berechne die durchschnittlichen Einflusswerte für jede Test-Spalte
        average_influences = []
        sample_cols = min(len(test_columns), 100)  # Begrenze die Anzahl der Spalten

        # Zufällige Auswahl von Testspalten, falls es zu viele gibt
        if len(test_columns) > sample_cols:
            selected_columns = np.random.choice(test_columns, sample_cols, replace=False)
        else:
            selected_columns = test_columns

        # Lese nur die ausgewählten Spalten
        test_data = pd.read_csv(self.attribution_csv_path, usecols=selected_columns)

        # Berechne den Durchschnitt für jede Spalte
        for col in selected_columns:
            values = test_data[col].dropna().values
            if len(values) > 0:
                average_influences.append(np.mean(values))

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(average_influences))

        # Histogramm berechnen
        hist, bin_edges = np.histogram(average_influences, bins=bins)
        bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

        # ECharts-Konfiguration
        option = {
            "title": {
                "text": "Histogramm der durchschnittlichen Einflusswerte",
                "subtext": f"Stichprobe von {sample_cols} Test-Instanzen",
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"}
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "dataZoom": {"title": "Zoom"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Durchschnittlicher Einflusswert",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": [f"{x:.3f}" for x in bin_centers],
                "axisLabel": {
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Anzahl Testdatensätze",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100}
            ],
            "series": [{
                "data": hist.tolist(),
                "type": "bar",
                "itemStyle": {"color": "#FF7F50"},  # coral
                "emphasis": {
                    "itemStyle": {"color": "#FF6347"}  # tomato
                },
                "name": "Anzahl",
                "barWidth": "90%"
            }]
        }

        return option

    def plot_average_influence_per_train(self, bins=50):
        """Plottet ein Histogramm des durchschnittlichen Einflusswerts pro Trainingsdatensatz."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Begrenze die Anzahl der Spalten für die Berechnung
        sample_cols = min(len(test_columns), 50)  # Wir verwenden maximal 50 Spalten

        # Zufällige Auswahl von Testspalten, falls es zu viele gibt
        if len(test_columns) > sample_cols:
            selected_columns = np.random.choice(test_columns, sample_cols, replace=False)
        else:
            selected_columns = test_columns

        # Lese die Daten in Chunks und berechne den Durchschnitt pro Zeile
        chunk_size = 1000
        max_rows = 10000  # Maximale Anzahl von Zeilen für das Histogramm

        avg_influences = []
        total_rows = 0

        for chunk in pd.read_csv(self.attribution_csv_path, usecols=selected_columns, chunksize=chunk_size):
            # Berechne den Mittelwert jeder Zeile (ignoriere NaN-Werte)
            chunk_means = chunk.mean(axis=1, skipna=True)

            # Füge die Mittelwerte der Liste hinzu
            avg_influences.extend(chunk_means)

            total_rows += len(chunk)
            if total_rows >= max_rows:
                break

        # Sample die Werte, falls nötig
        if len(avg_influences) > max_rows:
            avg_influences = self._sample_data(avg_influences, max_rows)

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(avg_influences))

        # Histogramm berechnen
        hist, bin_edges = np.histogram(avg_influences, bins=bins)
        bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

        # ECharts-Konfiguration
        option = {
            "title": {
                "text": "Histogramm des durchschnittlichen Einflusswerts",
                "subtext": f"Stichprobe aus {sample_cols} Test-Spalten, max. {max_rows} Zeilen",
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"}
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "dataZoom": {"title": "Zoom"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Durchschnittlicher Einflusswert",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": [f"{x:.3f}" for x in bin_centers],
                "axisLabel": {
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Anzahl Trainingsdatensätze",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100}
            ],
            "series": [{
                "data": hist.tolist(),
                "type": "bar",
                "itemStyle": {"color": "#0000CD"},  # mediumblue
                "emphasis": {
                    "itemStyle": {"color": "#000080"}  # navy
                },
                "name": "Anzahl",
                "barWidth": "90%"
            }]
        }

        return option

    def plot_influence_histogram(self, test_idx, bins=50):
        """Plottet ein Histogramm der Einflusswerte für einen bestimmten Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])
        influence_values = influence_data[col_name].dropna().values

        # Sample die Werte, falls nötig
        max_sample = 10000
        if len(influence_values) > max_sample:
            indices = np.random.choice(len(influence_values), max_sample, replace=False)
            influence_values = influence_values[indices]

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(influence_values))

        # Histogramm berechnen
        hist, bin_edges = np.histogram(influence_values, bins=bins)
        bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

        # ECharts-Konfiguration
        subtitle = f"Stichprobe von {max_sample} Werten" if len(influence_values) == max_sample else ""

        option = {
            "title": {
                "text": f"Histogramm der Einflusswerte für TestIDX {test_idx}",
                "subtext": subtitle,
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"}
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "dataZoom": {"title": "Zoom"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Einflusswert",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": [f"{x:.3f}" for x in bin_centers],
                "axisLabel": {
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Anzahl",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "dataZoom": [
                {"type": "inside", "start": 0, "end": 100},
                {"type": "slider", "start": 0, "end": 100}
            ],
            "series": [{
                "data": hist.tolist(),
                "type": "bar",
                "itemStyle": {"color": "#87CEEB"},  # skyblue
                "emphasis": {
                    "itemStyle": {"color": "#4682B4"}  # steelblue
                },
                "name": "Anzahl",
                "barWidth": "90%"
            }]
        }

        return option

    def plot_influence_by_label_for_test(self, test_idx, bins=50):
        """Plottet die Einflussverteilung pro Label für einen bestimmten Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])

        # Erstelle DataFrame mit Label und Influence
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_data[col_name].values
        })
        df = df.dropna(subset=["Influence"])

        # Sample die Daten, falls nötig
        max_samples_per_label = 2000
        sampled_df = pd.DataFrame()
        for label in df["Label"].unique():
            label_data = df[df["Label"] == label]
            if len(label_data) > max_samples_per_label:
                label_data = label_data.sample(max_samples_per_label)
            sampled_df = pd.concat([sampled_df, label_data])

        df = sampled_df
        unique_labels = sorted(df["Label"].unique())

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(df) // len(unique_labels))

        # Ähnlicher Ansatz wie bei label_influence_distribution
        options = []

        for label in unique_labels:
            subset = df[df["Label"] == label]["Influence"].values
            hist, bin_edges = np.histogram(subset, bins=bins)
            bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

            # Erstelle ein separates ECharts-Objekt für jeden Subplot
            subplot_option = {
                "title": {
                    "text": f"Label {label}: {self.label_mapping.get(label, 'Unbekannt')}",
                    "left": "center",
                    "textStyle": {"fontSize": 14}
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"}
                },
                "grid": {
                    "left": "15%",
                    "right": "10%",
                    "top": "20%",
                    "bottom": "15%",
                    "containLabel": True
                },
                "xAxis": {
                    "type": "category",
                    "name": "Einflusswert",
                    "nameLocation": "middle",
                    "nameGap": 25,
                    "data": [f"{x:.3f}" for x in bin_centers],
                    "axisLabel": {"rotate": 45, "fontSize": 9}
                },
                "yAxis": {
                    "type": "value",
                    "name": "Anzahl",
                    "nameLocation": "middle",
                    "nameGap": 30
                },
                "series": [{
                    "data": hist.tolist(),
                    "type": "bar",
                    "itemStyle": {"color": "#F08080", "opacity": 0.8},  # lightcoral
                    "emphasis": {"itemStyle": {"opacity": 1}},
                    "name": f"Label {label}",
                    "barWidth": "80%"
                }]
            }

            options.append(subplot_option)

        # Hauptoption für das Gesamtlayout
        subtitle = f"max. {max_samples_per_label} Samples pro Label" if max(
            df.groupby("Label").size()) == max_samples_per_label else ""

        main_option = {
            "title": {
                "text": f"Einflussverteilung pro Label für TestIDX {test_idx}",
                "subtext": subtitle,
                "left": "center",
                "top": "0%",
                "textStyle": {"fontSize": 18}
            },
            "charts": options,
            "rows": math.ceil(len(unique_labels) / 3),
            "cols": 3
        }

        return main_option

    def plot_influence_histogram_density(self, test_idx, bins=50):
        """Plottet die relative Einflussverteilung (Dichte) pro Label für einen Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])

        # Erstelle DataFrame mit Label und Influence
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_data[col_name].values
        })
        df = df.dropna(subset=["Influence"])

        # Sample die Daten, falls nötig
        max_samples_per_label = 2000
        sampled_df = pd.DataFrame()
        for label in df["Label"].unique():
            label_data = df[df["Label"] == label]
            if len(label_data) > max_samples_per_label:
                label_data = label_data.sample(max_samples_per_label)
            sampled_df = pd.concat([sampled_df, label_data])

        df = sampled_df
        unique_labels = sorted(df["Label"].unique())

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:
            bins = self._auto_bins(len(df) // len(unique_labels))

        # Wir verwenden wieder den Grid-Layout-Ansatz
        options = []

        for label in unique_labels:
            subset = df[df["Label"] == label]["Influence"].values

            # Für Dichteberechnung: normalisierte Histogramm-Daten
            hist, bin_edges = np.histogram(subset, bins=bins, density=True)
            bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

            # Erstelle ein separates ECharts-Objekt für jeden Subplot
            subplot_option = {
                "title": {
                    "text": f"Label {label}: {self.label_mapping.get(label, 'Unbekannt')}",
                    "left": "center",
                    "textStyle": {"fontSize": 14}
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"}
                },
                "grid": {
                    "left": "15%",
                    "right": "10%",
                    "top": "20%",
                    "bottom": "15%",
                    "containLabel": True
                },
                "xAxis": {
                    "type": "category",
                    "name": "Einflusswert",
                    "nameLocation": "middle",
                    "nameGap": 25,
                    "data": [f"{x:.3f}" for x in bin_centers],
                    "axisLabel": {"rotate": 45, "fontSize": 9}
                },
                "yAxis": {
                    "type": "value",
                    "name": "Dichte",
                    "nameLocation": "middle",
                    "nameGap": 30
                },
                "series": [{
                    "data": hist.tolist(),
                    "type": "bar",
                    "itemStyle": {"color": "#87CEFA", "opacity": 0.8},  # lightskyblue
                    "emphasis": {"itemStyle": {"opacity": 1}},
                    "name": f"Label {label}",
                    "barWidth": "80%"
                }]
            }

            options.append(subplot_option)

        # Hauptoption für das Gesamtlayout
        subtitle = f"max. {max_samples_per_label} Samples pro Label" if max(
            df.groupby("Label").size()) == max_samples_per_label else ""

        main_option = {
            "title": {
                "text": f"Relative Einflussverteilung (Dichte) pro Label für TestIDX {test_idx}",
                "subtext": subtitle,
                "left": "center",
                "top": "0%",
                "textStyle": {"fontSize": 18}
            },
            "charts": options,
            "rows": math.ceil(len(unique_labels) / 3),
            "cols": 3
        }

        return main_option

    def plot_average_influence_per_label(self, test_idx):
        """Plottet den durchschnittlichen Einfluss pro Label für einen Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])

        # Erstelle DataFrame mit Label und Influence
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_data[col_name].values
        })
        df = df.dropna(subset=["Influence"])

        # Berechne Durchschnittswerte pro Label
        mean_influence = df.groupby("Label")["Influence"].mean().reset_index()

        # Sortieren nach Label
        mean_influence = mean_influence.sort_values("Label")

        # Label-Beschreibungen für die X-Achse
        x_labels = [f"{label}: {self.label_mapping.get(label, 'Unbekannt')}" for label in mean_influence["Label"]]

        # ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Durchschnittlicher Einfluss pro Label (TestIDX {test_idx})",
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"}
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "10%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "name": "Label",
                "nameLocation": "middle",
                "nameGap": 30,
                "data": x_labels,
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Durchschnittlicher Einflusswert",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "series": [{
                "data": mean_influence["Influence"].tolist(),
                "type": "bar",
                "itemStyle": {"color": "#90EE90"},  # lightgreen
                "emphasis": {
                    "itemStyle": {"color": "#32CD32"}  # limegreen
                },
                "name": "Durchschnittlicher Einfluss",
                "barWidth": "60%"
            }]
        }

        return option

    def plot_influence_boxplot_by_label(self, test_idx):
        """Plottet einen Boxplot der Einflusswerte pro Label für einen Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])

        # Erstelle DataFrame mit Label und Influence
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_data[col_name].values
        })
        df = df.dropna(subset=["Influence"])

        # Sample die Daten, falls nötig
        max_samples_per_label = 1000
        sampled_df = pd.DataFrame()
        for label in df["Label"].unique():
            label_data = df[df["Label"] == label]
            if len(label_data) > max_samples_per_label:
                label_data = label_data.sample(max_samples_per_label)
            sampled_df = pd.concat([sampled_df, label_data])

        df = sampled_df

        # Boxplot-Daten pro Label vorbereiten
        unique_labels = sorted(df["Label"].unique())
        boxplot_data = []

        for label in unique_labels:
            values = df[df["Label"] == label]["Influence"].values

            # Berechne Boxplot-Statistiken
            q1, q2, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr

            # Outliers identifizieren
            outliers = [v for v in values if v < lower_fence or v > upper_fence]

            # Füge Daten für dieses Label hinzu
            boxplot_data.append({
                "name": f"{label}: {self.label_mapping.get(label, 'Unbekannt')}",
                "value": [lower_fence, q1, q2, q3, upper_fence],
                "itemStyle": {"color": f"rgba({(label * 30) % 255}, {(label * 50) % 255}, {(label * 70) % 255}, 0.7)"},
                "outliers": outliers
            })

        # ECharts-Konfiguration
        title_text = f"Boxplot der Einflusswerte pro Label für TestIDX {test_idx}"
        subtitle = f"max. {max_samples_per_label} Samples pro Label" if max(
            df.groupby("Label").size()) == max_samples_per_label else ""

        option = {
            "title": {
                "text": title_text,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "item"
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "15%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "data": [item["name"] for item in boxplot_data],
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Einflusswert",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "series": [
                {
                    "name": "boxplot",
                    "type": "boxplot",
                    "data": [item["value"] for item in boxplot_data],
                    "itemStyle": {
                        "borderWidth": 1.5,
                    }
                },
                {
                    "name": "outliers",
                    "type": "scatter",
                    "data": [
                        [i, outlier] for i, item in enumerate(boxplot_data)
                        for outlier in item.get("outliers", [])
                    ],
                    "symbolSize": 6,
                    "itemStyle": {
                        "color": "#ee6666"
                    }
                }
            ]
        }

        return option

    def plot_overall_influence_boxplot(self):
        """Plottet einen Boxplot der durchschnittlichen Einflusswerte pro Label für den gesamten Datensatz."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Begrenze die Anzahl der Spalten für die Berechnung
        sample_cols = min(len(test_columns), 20)

        # Zufällige Auswahl von Testspalten, falls es zu viele gibt
        if len(test_columns) > sample_cols:
            selected_columns = np.random.choice(test_columns, sample_cols, replace=False)
        else:
            selected_columns = test_columns

        # Lese die Daten in Chunks und berechne den Durchschnitt pro Zeile
        chunk_size = 1000
        max_samples_per_label = 1000

        # Dictionary zur Speicherung der Einflusswerte pro Label
        label_avg_influences = {}

        for label in self.reduced_data_idx["Label"].unique():
            label_avg_influences[label] = []

        # Lese und verarbeite die Daten in Chunks
        for i, chunk in enumerate(
                pd.read_csv(self.attribution_csv_path, usecols=selected_columns, chunksize=chunk_size)):
            # Berechne den Mittelwert jeder Zeile (ignoriere NaN-Werte)
            chunk_means = chunk.mean(axis=1, skipna=True)

            # Kombiniere mit Labels für diesen Chunk
            chunk_labels = self.reduced_data_idx.iloc[i * chunk_size:(i + 1) * chunk_size]["Label"]

            # Füge die Werte dem entsprechenden Label hinzu
            for j, (label, avg_influence) in enumerate(zip(chunk_labels, chunk_means)):
                if len(label_avg_influences[label]) < max_samples_per_label:
                    label_avg_influences[label].append(avg_influence)

            # Prüfe, ob wir genug Samples für jedes Label haben
            all_satisfied = True
            for label, influences in label_avg_influences.items():
                if len(influences) < max_samples_per_label:
                    all_satisfied = False
                    break

            if all_satisfied:
                break

        # Boxplot-Daten pro Label vorbereiten
        unique_labels = sorted(label_avg_influences.keys())
        boxplot_data = []

        for label in unique_labels:
            values = label_avg_influences[label]
            if not values:
                continue

            # Berechne Boxplot-Statistiken
            q1, q2, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr

            # Outliers identifizieren
            outliers = [v for v in values if v < lower_fence or v > upper_fence]

            # Füge Daten für dieses Label hinzu
            boxplot_data.append({
                "name": f"{label}: {self.label_mapping.get(label, 'Unbekannt')}",
                "value": [lower_fence, q1, q2, q3, upper_fence],
                "itemStyle": {"color": f"rgba({(label * 30) % 255}, {(label * 50) % 255}, {(label * 70) % 255}, 0.7)"},
                "outliers": outliers
            })

        # ECharts-Konfiguration
        title_text = f"Boxplot der durchschnittlichen Einflusswerte pro Label"
        subtitle = f"Stichprobe aus {sample_cols} Test-Spalten, max. {max_samples_per_label} pro Label"

        option = {
            "title": {
                "text": title_text,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "item"
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "15%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "data": [item["name"] for item in boxplot_data],
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Durchschnittlicher Einflusswert",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "series": [
                {
                    "name": "boxplot",
                    "type": "boxplot",
                    "data": [item["value"] for item in boxplot_data],
                    "itemStyle": {
                        "borderWidth": 1.5,
                    }
                },
                {
                    "name": "outliers",
                    "type": "scatter",
                    "data": [
                        [i, outlier] for i, item in enumerate(boxplot_data)
                        for outlier in item.get("outliers", [])
                    ],
                    "symbolSize": 6,
                    "itemStyle": {
                        "color": "#ee6666"
                    }
                }
            ]
        }

        return option

    def plot_avg_influence_with_std(self, test_idx):
        """Plottet den durchschnittlichen Einfluss pro Label mit Standardabweichung."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])

        # Erstelle DataFrame mit Label und Influence
        df = pd.DataFrame({
            "Label": self.reduced_data_idx["Label"],
            "Influence": influence_data[col_name].values
        })
        df = df.dropna(subset=["Influence"])

        # Sample die Daten, falls nötig
        max_samples_per_label = 2000
        sampled_df = pd.DataFrame()
        for label in df["Label"].unique():
            label_data = df[df["Label"] == label]
            if len(label_data) > max_samples_per_label:
                label_data = label_data.sample(max_samples_per_label)
            sampled_df = pd.concat([sampled_df, label_data])

        df = sampled_df

        # Berechne Durchschnitt und Standardabweichung pro Label
        grouped = df.groupby("Label")["Influence"]
        means = grouped.mean()
        stds = grouped.std()

        # Sortiere nach Label
        labels_sorted = sorted(means.index)
        mean_vals = [means[label] for label in labels_sorted]
        std_vals = [stds[label] for label in labels_sorted]

        # Erstelle Beschriftungen für die X-Achse
        x_labels = [f"{label}: {self.label_mapping.get(label, 'Unbekannt')}" for label in labels_sorted]

        # Erstelle Liste mit Daten inkl. Standardabweichung für Serie
        chart_data = []
        for i, (mean, std) in enumerate(zip(mean_vals, std_vals)):
            chart_data.append({
                "value": mean,
                "itemStyle": {"color": "#90EE90"},
                "std": std  # Standardabweichung als eigene Eigenschaft speichern
            })

        # ECharts-Konfiguration
        title_text = f"Durchschnittlicher Einfluss pro Label mit Standardabweichung (TestIDX {test_idx})"
        subtitle = f"max. {max_samples_per_label} Samples pro Label" if max(
            df.groupby("Label").size()) == max_samples_per_label else ""

        option = {
            "title": {
                "text": title_text,
                "subtext": subtitle,
                "left": "center",
                "textStyle": {"fontSize": 16}
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "formatter": "{b}<br>Einfluss: {c}<br>Std: +/-{@stdev}"
            },
            "toolbox": {
                "feature": {
                    "saveAsImage": {"title": "Speichern"},
                    "restore": {"title": "Zurücksetzen"}
                },
                "right": "5%",
                "top": "5%"
            },
            "grid": {
                "left": "5%",
                "right": "5%",
                "bottom": "15%",
                "top": "15%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "data": x_labels,
                "axisLabel": {
                    "interval": 0,
                    "rotate": 45,
                    "fontSize": 10
                }
            },
            "yAxis": {
                "type": "value",
                "name": "Durchschnittlicher Einflusswert",
                "nameLocation": "middle",
                "nameGap": 40
            },
            "series": [{
                "name": "Durchschnittlicher Einfluss",
                "type": "bar",
                "data": chart_data,
                "itemStyle": {"color": "#90EE90"},  # lightgreen
                "emphasis": {"itemStyle": {"color": "#32CD32"}},  # limegreen
                "barWidth": "60%",
                "markLine": {
                    "silent": True,
                    "lineStyle": {"width": 2, "type": "solid"},
                    "data": [{"type": "average", "name": "Avg"}]
                }
            }]
        }

        # Ersetze den Platzhalter im Tooltip mit den tatsächlichen Standardabweichungen
        tooltip_formatter = option["tooltip"]["formatter"]
        tooltip_formatter = tooltip_formatter.replace("{@stdev}", "")
        option["tooltip"]["formatter"] = tooltip_formatter

        # Füge benutzerdefinierte Daten für die Standardabweichung hinzu
        option["dataset"] = {
            "source": [
                {"label": x_labels[i], "mean": mean, "std": std}
                for i, (mean, std) in enumerate(zip(mean_vals, std_vals))
            ]
        }

        return option