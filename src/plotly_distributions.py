import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


class PlotlyAttributionDistributions:
    def __init__(self, reduced_data_csv, attribution_csv, dataset_test=None):
        """
        Initialisiert die Verteilungsanalysen:
         - reduced_data_csv: Pfad zur CSV-Datei des reduzierten Trainingsdatensatzes.
         - attribution_csv: Pfad zur CSV-Datei mit der Influence-Matrix.
         - dataset_test: (Optional) Testdataset, falls Funktionen wie plot_influence_histogram
           einen Zugriff auf die Testbilder benötigen.
        """
        # Lade nur die benötigten Spalten für den Basisdatensatz
        self.reduced_data_idx = pd.read_csv(reduced_data_csv, usecols=["Label"])

        # Lade NICHT die gesamte attribution_csv - das speichern wir uns für später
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
            # Stratifiziertes Sampling, falls möglich
            if isinstance(data, pd.DataFrame) and 'Label' in data.columns:
                # Prozentuales Sampling basierend auf der Labelverteilung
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
                    # Für einfache Listen
                    return [data[i] for i in indices]
        return data

    def _auto_bins(self, data_length):
        """Passt die Anzahl der Bins basierend auf der Datenmenge an."""
        # Für große Datenmengen weniger Bins verwenden
        if data_length > 100000:
            return 20
        elif data_length > 10000:
            return 30
        elif data_length > 1000:
            return 40
        else:
            return 50

    def plot_all_influences_histogram(self, bins=50):
        """Plottet ein Histogramm aller Einflusswerte über alle Testinstanzen."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Lese nur eine Stichprobe der Daten für die Analyse
        # Wir lesen die Spalten blockweise, um den Speicherverbrauch zu reduzieren
        sample_size = 500000  # Maximale Anzahl von Werten für das Histogramm
        chunk_size = 1000  # Wir lesen die Datei in Chunks

        influence_values = []
        total_read = 0

        for chunk in pd.read_csv(self.attribution_csv_path, usecols=test_columns, chunksize=chunk_size):
            # Flatten the chunk and add non-NaN values to our list
            values = chunk.values.flatten()
            values = values[~np.isnan(values)]

            # Add a sample of these values
            if len(values) > 0:
                if total_read + len(values) <= sample_size:
                    influence_values.extend(values)
                    total_read += len(values)
                else:
                    # If we have too many values, sample them
                    remaining = sample_size - total_read
                    if remaining > 0:
                        sample_indices = np.random.choice(len(values), remaining, replace=False)
                        influence_values.extend(values[sample_indices])
                        total_read += remaining
                    break

            if total_read >= sample_size:
                break

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(influence_values))

        # Histogramm erstellen
        fig = px.histogram(
            x=influence_values,
            nbins=bins,
            labels={"x": "Einflusswert", "y": "Anzahl"},
            title="Histogramm der Einflusswerte (Stichprobe von max. 500k Werten)",
            color_discrete_sequence=["lightgreen"]
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

    def plot_label_distribution(self, bins=None):
        """Plottet ein Histogramm der Labelverteilung."""
        if "Label" not in self.reduced_data_idx.columns:
            return {"error": "Spalte 'Label' nicht gefunden in reduced_data_idx."}

        labels = self.reduced_data_idx["Label"]
        if bins is None:
            bins = labels.nunique()

        # Zähle die Häufigkeit jedes Labels
        label_counts = labels.value_counts().sort_index()

        # Erstelle einen Balkenplot mit Beschriftungen für jedes Label
        fig = px.bar(
            x=label_counts.index.astype(str),
            y=label_counts.values,
            labels={"x": "Label", "y": "Anzahl"},
            title="Verteilung der Labels",
            color_discrete_sequence=["violet"]
        )

        # Füge Hover-Information mit Labelnamen hinzu
        hover_data = [f"{label}: {self.label_mapping.get(label, 'Unbekannt')}" for label in label_counts.index]
        fig.update_traces(
            hovertemplate="<b>Label</b>: %{x}<br><b>Anzahl</b>: %{y}<br><b>Klasse</b>: %{customdata}<extra></extra>",
            customdata=hover_data
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

    def plot_label_influence_distribution(self, bins=50):
        """Plottet die Verteilung der aggregierten Einflusswerte pro Label."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Wir lesen die Daten in Chunks und berechnen den Durchschnitt pro Zeile
        chunk_size = 1000  # Größe des Chunks
        max_samples_per_label = 2000  # Maximale Anzahl von Samples pro Label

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

        # Erstelle einen DataFrame für die Visualisierung
        data = []
        for label, influences in label_influences.items():
            for influence in influences:
                data.append({"Label": label, "TotalInfluence": influence})

        df = pd.DataFrame(data)
        unique_labels = sorted(df["Label"].unique())

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = min(bins, self._auto_bins(len(df)))

        # Erstelle Subplots (bis zu 3 Spalten)
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols

        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=[f"Label {lab}: {self.label_mapping.get(lab, 'Unbekannt')}" for lab in unique_labels],
            vertical_spacing=0.1,
            horizontal_spacing=0.05
        )

        for i, lab in enumerate(unique_labels):
            row_idx = i // cols + 1
            col_idx = i % cols + 1

            subset = df[df["Label"] == lab]["TotalInfluence"]

            # Erstelle Histogramm für dieses Label
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    nbinsx=bins,
                    marker_color='orange',
                    opacity=0.8,
                    name=f"Label {lab}"
                ),
                row=row_idx,
                col=col_idx
            )

            # Aktualisiere Achsenbeschriftungen
            fig.update_xaxes(title_text="Gesamteinfluss", row=row_idx, col=col_idx)
            fig.update_yaxes(title_text="Anzahl", row=row_idx, col=col_idx)

        fig.update_layout(
            title_text="Verteilung der aggregierten Einflusswerte pro Label (Stichprobe)",
            title_font_size=16,
            showlegend=False,
            template="plotly_white",
            autosize=True,
            height=250 * rows,
            width=900,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(average_influences))

        # Histogramm erstellen
        fig = px.histogram(
            x=average_influences,
            nbins=bins,
            labels={"x": "Durchschnittlicher Einflusswert", "y": "Anzahl Testdatensätze"},
            title=f"Histogramm der durchschnittlichen Einflusswerte (Stichprobe von {sample_cols} Test-Instanzen)",
            color_discrete_sequence=["coral"]
        )

        # Interaktive Elemente hinzufügen
        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(avg_influences))

        # Histogramm erstellen
        fig = px.histogram(
            x=avg_influences,
            nbins=bins,
            labels={"x": "Durchschnittlicher Einflusswert", "y": "Anzahl Trainingsdatensätze"},
            title=f"Histogramm des durchschnittlichen Einflusswerts (Stichprobe aus {sample_cols} Test-Spalten, max. {max_rows} Zeilen)",
            color_discrete_sequence=["mediumblue"]
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

    def plot_influence_histogram(self, test_idx, bins=50):
        """Plottet ein Histogramm der Einflusswerte für einen bestimmten Test-Index."""
        col_name = f"TestIdxPred_{test_idx}"

        # Überprüfe, ob die Spalte existiert
        test_columns = self._get_test_columns()
        if col_name not in test_columns:
            return {"error": f"Spalte {col_name} nicht gefunden."}

        # Lese nur die eine Spalte
        influence_data = pd.read_csv(self.attribution_csv_path, usecols=[col_name])
        influence_values = influence_data[col_name].dropna()

        # Sample die Werte, falls nötig
        max_sample = 10000
        if len(influence_values) > max_sample:
            influence_values = influence_values.sample(max_sample)

        # Dynamisch die Anzahl der Bins anpassen
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(influence_values))

        # Histogramm erstellen
        fig = px.histogram(
            x=influence_values,
            nbins=bins,
            labels={"x": "Einflusswert", "y": "Anzahl"},
            title=f"Histogramm der Einflusswerte für TestIDX {test_idx}" +
                  (f" (Stichprobe von {max_sample} Werten)" if len(influence_values) == max_sample else ""),
            color_discrete_sequence=["skyblue"]
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(df) // len(unique_labels))

        # Erstelle Subplots (bis zu 3 Spalten)
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols

        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=[f"Label {lab}: {self.label_mapping.get(lab, 'Unbekannt')}" for lab in unique_labels],
            vertical_spacing=0.1,
            horizontal_spacing=0.05
        )

        for i, lab in enumerate(unique_labels):
            row_idx = i // cols + 1
            col_idx = i % cols + 1

            subset = df[df["Label"] == lab]["Influence"]

            # Erstelle Histogramm für dieses Label
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    nbinsx=bins,
                    marker_color='lightcoral',
                    opacity=0.8,
                    name=f"Label {lab}"
                ),
                row=row_idx,
                col=col_idx
            )

            # Aktualisiere Achsenbeschriftungen
            fig.update_xaxes(title_text="Einflusswert", row=row_idx, col=col_idx)
            fig.update_yaxes(title_text="Anzahl", row=row_idx, col=col_idx)

        title_text = f"Einflussverteilung pro Label für TestIDX {test_idx}"
        if max(df.groupby("Label").size()) == max_samples_per_label:
            title_text += f" (max. {max_samples_per_label} Samples pro Label)"

        fig.update_layout(
            title_text=title_text,
            title_font_size=16,
            showlegend=False,
            template="plotly_white",
            autosize=True,
            height=250 * rows,
            width=900,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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
        if bins == 50:  # Falls der Standardwert verwendet wird
            bins = self._auto_bins(len(df) // len(unique_labels))

        # Erstelle Subplots (bis zu 3 Spalten)
        n_labels = len(unique_labels)
        cols = 3
        rows = (n_labels + cols - 1) // cols

        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=[f"Label {lab}: {self.label_mapping.get(lab, 'Unbekannt')}" for lab in unique_labels],
            vertical_spacing=0.1,
            horizontal_spacing=0.05
        )

        for i, lab in enumerate(unique_labels):
            row_idx = i // cols + 1
            col_idx = i % cols + 1

            subset = df[df["Label"] == lab]["Influence"]

            # Erstelle Histogramm für dieses Label mit normalisierter Y-Achse (Dichte)
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    nbinsx=bins,
                    histnorm='probability density',
                    marker_color='skyblue',
                    opacity=0.8,
                    name=f"Label {lab}"
                ),
                row=row_idx,
                col=col_idx
            )

            # Aktualisiere Achsenbeschriftungen
            fig.update_xaxes(title_text="Einflusswert", row=row_idx, col=col_idx)
            fig.update_yaxes(title_text="Dichte", row=row_idx, col=col_idx)

        title_text = f"Relative Einflussverteilung (Dichte) pro Label für TestIDX {test_idx}"
        if max(df.groupby("Label").size()) == max_samples_per_label:
            title_text += f" (max. {max_samples_per_label} Samples pro Label)"

        fig.update_layout(
            title_text=title_text,
            title_font_size=16,
            showlegend=False,
            template="plotly_white",
            autosize=True,
            height=250 * rows,
            width=900,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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

        # Füge Label-Beschreibungen hinzu
        mean_influence["Label_desc"] = mean_influence["Label"].apply(
            lambda x: f"{x}: {self.label_mapping.get(x, 'Unbekannt')}"
        )

        # Sortiere nach Label
        mean_influence = mean_influence.sort_values("Label")

        fig = px.bar(
            mean_influence,
            x="Label_desc",
            y="Influence",
            title=f"Durchschnittlicher Einfluss pro Label (TestIDX {test_idx})",
            color_discrete_sequence=["lightgreen"],
            labels={"Label_desc": "Label", "Influence": "Durchschnittlicher Einflusswert"}
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            xaxis={'categoryorder': 'array', 'categoryarray': mean_influence["Label_desc"]},
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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

        # Füge Label-Beschreibungen hinzu
        df["Label_desc"] = df["Label"].apply(
            lambda x: f"{x}: {self.label_mapping.get(x, 'Unbekannt')}"
        )

        # Sortiere die Kategorien nach Label-Nummer
        category_orders = sorted([f"{i}: {self.label_mapping.get(i, 'Unbekannt')}" for i in range(10)])

        title_text = f"Boxplot der Einflusswerte pro Label für TestIDX {test_idx}"
        if max(df.groupby("Label").size()) == max_samples_per_label:
            title_text += f" (max. {max_samples_per_label} Samples pro Label)"

        fig = px.box(
            df,
            x="Label_desc",
            y="Influence",
            title=title_text,
            color="Label_desc",
            category_orders={"Label_desc": category_orders},
            labels={"Label_desc": "Label", "Influence": "Einflusswert"}
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            showlegend=False,
            xaxis={'categoryorder': 'array', 'categoryarray': category_orders},
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

    def plot_overall_influence_boxplot(self):
        """Plottet einen Boxplot der durchschnittlichen Einflusswerte pro Label für den gesamten Datensatz."""
        test_columns = self._get_test_columns()
        if not test_columns:
            return {"error": "Keine Testspalten in der Influence-Matrix gefunden."}

        # Begrenze die Anzahl der Spalten für die Berechnung
        sample_cols = min(len(test_columns), 20)  # Wir verwenden maximal 20 Spalten

        # Zufällige Auswahl von Testspalten, falls es zu viele gibt
        if len(test_columns) > sample_cols:
            selected_columns = np.random.choice(test_columns, sample_cols, replace=False)
        else:
            selected_columns = test_columns

        # Lese die Daten in Chunks und berechne den Durchschnitt pro Zeile
        chunk_size = 1000
        max_samples_per_label = 1000  # Maximale Anzahl von Zeilen pro Label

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

        # Erstelle einen DataFrame für die Visualisierung
        data = []
        for label, avg_influences in label_avg_influences.items():
            for avg_influence in avg_influences:
                data.append({"Label": label, "AvgInfluence": avg_influence})

        df = pd.DataFrame(data)

        # Füge Label-Beschreibungen hinzu
        df["Label_desc"] = df["Label"].apply(
            lambda x: f"{x}: {self.label_mapping.get(x, 'Unbekannt')}"
        )

        # Sortiere die Kategorien nach Label-Nummer
        category_orders = sorted([f"{i}: {self.label_mapping.get(i, 'Unbekannt')}" for i in range(10)])

        title_text = f"Boxplot der durchschnittlichen Einflusswerte pro Label"
        title_text += f" (Stichprobe aus {sample_cols} Test-Spalten, max. {max_samples_per_label} pro Label)"

        fig = px.box(
            df,
            x="Label_desc",
            y="AvgInfluence",
            title=title_text,
            color="Label_desc",
            category_orders={"Label_desc": category_orders},
            labels={"Label_desc": "Label", "AvgInfluence": "Durchschnittlicher Einflusswert"}
        )

        fig.update_layout(
            title_font_size=16,
            xaxis_title_font_size=14,
            yaxis_title_font_size=14,
            template="plotly_white",
            showlegend=False,
            xaxis={'categoryorder': 'array', 'categoryarray': category_orders},
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig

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

        # Erstelle einen Balkendiagramm mit Fehlerbalken
        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=x_labels,
            y=mean_vals,
            error_y=dict(
                type='data',
                array=std_vals,
                visible=True
            ),
            marker_color='lightgreen',
            name="Durchschnittlicher Einfluss"
        ))

        title_text = f"Durchschnittlicher Einfluss pro Label mit Standardabweichung (TestIDX {test_idx})"
        if max(df.groupby("Label").size()) == max_samples_per_label:
            title_text += f" (max. {max_samples_per_label} Samples pro Label)"

        fig.update_layout(
            title=title_text,
            title_font_size=16,
            xaxis_title="Label",
            xaxis_title_font_size=14,
            yaxis_title="Durchschnittlicher Einflusswert",
            yaxis_title_font_size=14,
            template="plotly_white",
            xaxis={'categoryorder': 'array', 'categoryarray': x_labels},
            autosize=True,
            height=600,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig