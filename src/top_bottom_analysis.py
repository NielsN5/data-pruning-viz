import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import json


class TopBottomAnalysis:
    """
    Klasse zur Berechnung und Visualisierung von Top/Bottom Einflusswerten
    für Trainings- und Testinstanzen.
    """

    def __init__(self, attribution_csv: str, reduced_data_csv: str):
        """
        Initialisiert die Top-Bottom-Analyse mit den relevanten Dateipfaden.

        Args:
            attribution_csv: Pfad zur Attributionsmatrix-CSV
            reduced_data_csv: Pfad zur reduzierten Datensatz-CSV
        """
        self.attribution_csv = attribution_csv
        self.reduced_data_csv = reduced_data_csv

        # Lade die Daten
        self.attr_matrix = self._load_attribution_matrix()
        self.reduced_data_idx = self._load_reduced_dataset()

        # Label-Mapping für Fashion-MNIST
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

        # Berechne Top/Bottom-Analysen
        self.test_influence_max, self.test_influence_min = self._calculate_test_influences()
        (
            self.training_info,
            self.sorted_training_by_max,
            self.sorted_training_by_min,
            self.sorted_training_by_avg
        ) = self._calculate_training_influences()

    def _load_attribution_matrix(self) -> pd.DataFrame:
        """Lädt die Attributionsmatrix aus der CSV-Datei."""
        try:
            return pd.read_csv(self.attribution_csv)
        except Exception as e:
            print(f"Fehler beim Laden der Attributionsmatrix: {e}")
            return pd.DataFrame()

    def _load_reduced_dataset(self) -> pd.DataFrame:
        """Lädt den reduzierten Datensatz aus der CSV-Datei."""
        try:
            reduced_data = pd.read_csv(self.reduced_data_csv)
            return reduced_data
        except Exception as e:
            print(f"Fehler beim Laden des reduzierten Datensatzes: {e}")
            return pd.DataFrame()

    def _get_label_column(self) -> str:
        """Ermittelt den Spaltennamen für die Label im reduzierten Datensatz."""
        if "label" in self.reduced_data_idx.columns:
            return "label"
        elif "Label" in self.reduced_data_idx.columns:
            return "Label"
        elif "target" in self.reduced_data_idx.columns:
            return "target"
        else:
            return "ID"  # Fallback

    def _calculate_test_influences(self) -> Tuple[Dict[int, float], Dict[int, float]]:
        """
        Berechnet die höchsten und niedrigsten Einflusswerte für jede Testinstanz.

        Returns:
            Tuple mit zwei Dictionaries:
            - test_id -> höchster positiver Einfluss
            - test_id -> niedrigster negativer Einfluss
        """
        influence_dict_max = {}
        influence_dict_min = {}

        # Durchlaufe alle Spalten der Influence-Matrix, die mit "TestIdxPred_" beginnen
        for col in self.attr_matrix.columns:
            if col.startswith("TestIdxPred_"):
                try:
                    test_id = int(col.split("_")[1])
                except (IndexError, ValueError):
                    continue

                values = self.attr_matrix[col]
                influence_dict_max[test_id] = values.max()  # höchster (positiver) Einfluss
                influence_dict_min[test_id] = values.min()  # niedrigster (negativster) Einfluss

        return influence_dict_max, influence_dict_min

    def _calculate_training_influences(self) -> Tuple[List[Tuple], List[Tuple], List[Tuple], List[Tuple]]:
        """
        Berechnet verschiedene Einflusswerte für die Trainingsinstanzen.

        Returns:
            Tuple mit vier Listen:
            - training_info: Alle Trainingsinformationen
            - sorted_by_max: Nach maximalem Einfluss sortiert
            - sorted_by_min: Nach minimalem Einfluss sortiert
            - sorted_by_avg: Nach durchschnittlichem Einfluss sortiert
        """
        # Wähle alle Spalten, die mit "TestIdxPred_" beginnen
        test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]
        influence_matrix = self.attr_matrix[test_columns]

        # Berechne aggregierte Einflusswerte
        training_max_influence = influence_matrix.max(axis=1)
        training_min_influence = influence_matrix.min(axis=1)
        training_avg_influence = influence_matrix.mean(axis=1)
        training_std_influence = influence_matrix.std(axis=1)

        # Hole die Original-Trainingsdaten-ID und das Label
        training_ids = self.reduced_data_idx["ID"].tolist() if "ID" in self.reduced_data_idx.columns else list(
            range(len(training_max_influence)))

        # Hole Label
        label_column = self._get_label_column()
        training_labels = self.reduced_data_idx[
            label_column].tolist() if label_column in self.reduced_data_idx.columns else ["N/A"] * len(training_ids)

        # Erstelle Info-Liste
        training_info = [
            (
                i,  # Original Zeilenindex
                training_ids[i] if i < len(training_ids) else i,  # Trainings-ID
                training_labels[i] if i < len(training_labels) else "N/A",  # Label
                training_max_influence.iloc[i] if hasattr(training_max_influence, 'iloc') else training_max_influence[
                    i],  # Max Einfluss
                training_min_influence.iloc[i] if hasattr(training_min_influence, 'iloc') else training_min_influence[
                    i],  # Min Einfluss
                training_avg_influence.iloc[i] if hasattr(training_avg_influence, 'iloc') else training_avg_influence[
                    i],  # Avg Einfluss
                training_std_influence.iloc[i] if hasattr(training_std_influence, 'iloc') else training_std_influence[
                    i],  # Std Einfluss
                influence_matrix.iloc[i].idxmax() if hasattr(influence_matrix, 'iloc') else "N/A",
                # Testidx für max Einfluss
                influence_matrix.iloc[i].idxmin() if hasattr(influence_matrix, 'iloc') else "N/A"
            # Testidx für min Einfluss
            )
            for i in range(len(training_max_influence))
        ]

        # Sortiere nach verschiedenen Kriterien
        sorted_training_by_max = sorted(training_info, key=lambda x: x[3], reverse=True)
        sorted_training_by_min = sorted(training_info, key=lambda x: x[4])
        sorted_training_by_avg = sorted(training_info, key=lambda x: x[5], reverse=True)

        return training_info, sorted_training_by_max, sorted_training_by_min, sorted_training_by_avg

    def get_test_label(self, test_col: str) -> str:
        """
        Extrahiert das Label aus der Testinstanz.

        Args:
            test_col: Spaltenname im Format "TestIdxPred_123"

        Returns:
            Label als String oder "N/A" bei Fehler
        """
        try:
            test_idx = int(test_col.split('_')[1])
            return str(test_idx)  # Ohne Datensatz kann nur der Index zurückgegeben werden
        except Exception:
            return "N/A"

    def get_top_test_instances_max(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Gibt die Top-N Testinstanzen mit dem höchsten positiven Einfluss zurück.

        Args:
            limit: Anzahl der zurückzugebenden Instanzen

        Returns:
            Liste von Dictionaries mit Testinfos
        """
        sorted_test_max = sorted(self.test_influence_max.items(), key=lambda x: x[1], reverse=True)

        result = []
        for test_id, influence in sorted_test_max[:limit]:
            result.append({
                "test_id": test_id,
                "influence": float(influence),
                "label": "N/A"  # Ohne Datensatz kann das Label nicht bestimmt werden
            })

        return result

    def get_top_test_instances_min(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Gibt die Top-N Testinstanzen mit dem niedrigsten (negativsten) Einfluss zurück.

        Args:
            limit: Anzahl der zurückzugebenden Instanzen

        Returns:
            Liste von Dictionaries mit Testinfos
        """
        sorted_test_min = sorted(self.test_influence_min.items(), key=lambda x: x[1])

        result = []
        for test_id, influence in sorted_test_min[:limit]:
            result.append({
                "test_id": test_id,
                "influence": float(influence),
                "label": "N/A"  # Ohne Datensatz kann das Label nicht bestimmt werden
            })

        return result

    def get_top_training_instances_max(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Gibt die Top-N Trainingsinstanzen mit dem höchsten positiven Einfluss zurück.

        Args:
            limit: Anzahl der zurückzugebenden Instanzen

        Returns:
            Liste von Dictionaries mit Trainingsinfos
        """
        result = []
        for idx, (_, train_id, train_label, max_inf, min_inf, avg_inf, std_inf, max_test, min_test) in enumerate(
                self.sorted_training_by_max[:limit], 1):
            result.append({
                "index": idx,
                "train_id": int(train_id) if isinstance(train_id, (int, float)) else train_id,
                "label": train_label,
                "max_influence": float(max_inf),
                "min_influence": float(min_inf),
                "avg_influence": float(avg_inf),
                "std_influence": float(std_inf),
                "max_test": max_test,
                "max_test_label": self.get_test_label(max_test),
                "min_test": min_test,
                "min_test_label": self.get_test_label(min_test)
            })

        return result

    def get_top_training_instances_min(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Gibt die Top-N Trainingsinstanzen mit dem niedrigsten (negativsten) Einfluss zurück.

        Args:
            limit: Anzahl der zurückzugebenden Instanzen

        Returns:
            Liste von Dictionaries mit Trainingsinfos
        """
        result = []
        for idx, (_, train_id, train_label, max_inf, min_inf, avg_inf, std_inf, max_test, min_test) in enumerate(
                self.sorted_training_by_min[:limit], 1):
            result.append({
                "index": idx,
                "train_id": int(train_id) if isinstance(train_id, (int, float)) else train_id,
                "label": train_label,
                "max_influence": float(max_inf),
                "min_influence": float(min_inf),
                "avg_influence": float(avg_inf),
                "std_influence": float(std_inf),
                "max_test": max_test,
                "max_test_label": self.get_test_label(max_test),
                "min_test": min_test,
                "min_test_label": self.get_test_label(min_test)
            })

        return result

    def get_top_training_instances_avg(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Gibt die Top-N Trainingsinstanzen mit dem höchsten durchschnittlichen Einfluss zurück.

        Args:
            limit: Anzahl der zurückzugebenden Instanzen

        Returns:
            Liste von Dictionaries mit Trainingsinfos
        """
        result = []
        for idx, (orig_idx, train_id, train_label, max_inf, min_inf, avg_inf, std_inf, max_test, min_test) in enumerate(
                self.sorted_training_by_avg[:limit], 1):
            result.append({
                "index": idx,
                "orig_idx": orig_idx,
                "train_id": int(train_id) if isinstance(train_id, (int, float)) else train_id,
                "label": train_label,
                "max_influence": float(max_inf),
                "min_influence": float(min_inf),
                "avg_influence": float(avg_inf),
                "std_influence": float(std_inf),
                "max_test": max_test,
                "max_test_label": self.get_test_label(max_test),
                "min_test": min_test,
                "min_test_label": self.get_test_label(min_test)
            })

        return result

    def get_echarts_top_test_max(self, limit: int = 10) -> Dict:
        """
        Erzeugt eine ECharts-Konfiguration für die Top-N Testinstanzen mit
        dem höchsten positiven Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_test_instances_max(limit)

        # Extrahiere Daten für das Diagramm
        test_ids = [item["test_id"] for item in data]
        influences = [item["influence"] for item in data]

        # Erstelle ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Top {limit} Testinstanzen mit höchstem (positiven) Einfluss",
                "left": "center",
                "top": 0
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                },
                "formatter": "function(params) { const data = params[0]; return '<strong>Test ID: ' + data.name + '</strong><br/>Einfluss: ' + data.value.toFixed(4); }"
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
                "data": test_ids,
                "axisTick": {
                    "alignWithLabel": True
                },
                "axisLabel": {
                    "rotate": 45
                },
                "name": "Test ID"
            },
            "yAxis": {
                "type": "value",
                "name": "Einfluss"
            },
            "series": [
                {
                    "name": "Positiver Einfluss",
                    "type": "bar",
                    "data": influences,
                    "itemStyle": {
                        "color": "#1E88E5"  # Blau
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": "function(params) { return params.value.toFixed(2); }"
                    }
                }
            ]
        }

        return option

    def get_echarts_top_test_min(self, limit: int = 10) -> Dict:
        """
        Erzeugt eine ECharts-Konfiguration für die Top-N Testinstanzen mit
        dem niedrigsten (negativsten) Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_test_instances_min(limit)

        # Extrahiere Daten für das Diagramm
        test_ids = [item["test_id"] for item in data]
        influences = [item["influence"] for item in data]

        # Erstelle ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Top {limit} Testinstanzen mit niedrigstem (negativsten) Einfluss",
                "left": "center",
                "top": 0
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                },
                "formatter": "function(params) { const data = params[0]; return '<strong>Test ID: ' + data.name + '</strong><br/>Einfluss: ' + data.value.toFixed(4); }"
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
                "data": test_ids,
                "axisTick": {
                    "alignWithLabel": True
                },
                "axisLabel": {
                    "rotate": 45
                },
                "name": "Test ID"
            },
            "yAxis": {
                "type": "value",
                "name": "Einfluss"
            },
            "series": [
                {
                    "name": "Negativer Einfluss",
                    "type": "bar",
                    "data": influences,
                    "itemStyle": {
                        "color": "#E53935"  # Rot
                    },
                    "label": {
                        "show": True,
                        "position": "bottom",
                        "formatter": "function(params) { return params.value.toFixed(2); }"
                    }
                }
            ]
        }

        return option

    def get_echarts_top_training_max(self, limit: int = 10) -> Dict:
        """
        Erzeugt eine ECharts-Konfiguration für die Top-N Trainingsinstanzen mit
        dem höchsten positiven Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_training_instances_max(limit)

        # Extrahiere Daten für das Diagramm
        train_ids = [item["train_id"] for item in data]
        max_influences = [item["max_influence"] for item in data]
        avg_influences = [item["avg_influence"] for item in data]

        # Erstelle ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Top {limit} Trainingsinstanzen mit höchstem (positiven) Einfluss",
                "left": "center",
                "top": 0
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                },
                "formatter": "function(params) { let html = '<strong>Train ID: ' + params[0].name + '</strong><br/>'; params.forEach(param => { html += param.seriesName + ': ' + param.value.toFixed(4) + '<br/>'; }); return html; }"
            },
            "legend": {
                "data": ["Maximaler Einfluss", "Durchschnittlicher Einfluss"],
                "top": "bottom"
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
                "data": train_ids,
                "axisTick": {
                    "alignWithLabel": True
                },
                "axisLabel": {
                    "rotate": 45
                },
                "name": "Train ID"
            },
            "yAxis": {
                "type": "value",
                "name": "Einfluss"
            },
            "series": [
                {
                    "name": "Maximaler Einfluss",
                    "type": "bar",
                    "data": max_influences,
                    "itemStyle": {
                        "color": "#1E88E5"  # Blau
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": "function(params) { return params.value.toFixed(2); }"
                    }
                },
                {
                    "name": "Durchschnittlicher Einfluss",
                    "type": "line",
                    "data": avg_influences,
                    "itemStyle": {
                        "color": "#43A047"  # Grün
                    },
                    "lineStyle": {
                        "width": 2
                    },
                    "symbol": "circle",
                    "symbolSize": 8
                }
            ]
        }

        return option

    def get_echarts_top_training_min(self, limit: int = 10) -> Dict:
        """
        Erzeugt eine ECharts-Konfiguration für die Top-N Trainingsinstanzen mit
        dem niedrigsten (negativsten) Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_training_instances_min(limit)

        # Extrahiere Daten für das Diagramm
        train_ids = [item["train_id"] for item in data]
        min_influences = [item["min_influence"] for item in data]
        avg_influences = [item["avg_influence"] for item in data]

        # Erstelle ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Top {limit} Trainingsinstanzen mit niedrigstem (negativsten) Einfluss",
                "left": "center",
                "top": 0
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                },
                "formatter": "function(params) { let html = '<strong>Train ID: ' + params[0].name + '</strong><br/>'; params.forEach(param => { html += param.seriesName + ': ' + param.value.toFixed(4) + '<br/>'; }); return html; }"
            },
            "legend": {
                "data": ["Minimaler Einfluss", "Durchschnittlicher Einfluss"],
                "top": "bottom"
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
                "data": train_ids,
                "axisTick": {
                    "alignWithLabel": True
                },
                "axisLabel": {
                    "rotate": 45
                },
                "name": "Train ID"
            },
            "yAxis": {
                "type": "value",
                "name": "Einfluss"
            },
            "series": [
                {
                    "name": "Minimaler Einfluss",
                    "type": "bar",
                    "data": min_influences,
                    "itemStyle": {
                        "color": "#E53935"  # Rot
                    },
                    "label": {
                        "show": True,
                        "position": "bottom",
                        "formatter": "function(params) { return params.value.toFixed(2); }"
                    }
                },
                {
                    "name": "Durchschnittlicher Einfluss",
                    "type": "line",
                    "data": avg_influences,
                    "itemStyle": {
                        "color": "#43A047"  # Grün
                    },
                    "lineStyle": {
                        "width": 2
                    },
                    "symbol": "circle",
                    "symbolSize": 8
                }
            ]
        }

        return option

    def get_echarts_top_training_avg(self, limit: int = 10) -> Dict:
        """
        Erzeugt eine ECharts-Konfiguration für die Top-N Trainingsinstanzen mit
        dem höchsten durchschnittlichen Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_training_instances_avg(limit)

        # Extrahiere Daten für das Diagramm
        train_ids = [item["train_id"] for item in data]
        avg_influences = [item["avg_influence"] for item in data]
        std_influences = [item["std_influence"] for item in data]

        # Erstelle Daten für Fehlerbalken (Error Bars)
        error_data = []
        for i, item in enumerate(data):
            error_data.append([
                i,  # x-Wert (Index)
                item["avg_influence"] - item["std_influence"],  # untere Grenze
                item["avg_influence"] + item["std_influence"]  # obere Grenze
            ])

        # Erstelle ECharts-Konfiguration
        option = {
            "title": {
                "text": f"Top {limit} Trainingsinstanzen mit höchstem durchschnittlichen Einfluss",
                "left": "center",
                "top": 0
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {
                    "type": "shadow"
                },
                "formatter": "function(params) { const barData = params[0]; return '<strong>Train ID: ' + barData.name + '</strong><br/>Durch. Einfluss: ' + barData.value.toFixed(4) + '<br/>Std: ' + " + json.dumps(
                    std_influences) + "[barData.dataIndex].toFixed(4); }"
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
                "data": train_ids,
                "axisTick": {
                    "alignWithLabel": True
                },
                "axisLabel": {
                    "rotate": 45
                },
                "name": "Train ID"
            },
            "yAxis": {
                "type": "value",
                "name": "Durchschnittlicher Einfluss"
            },
            "series": [
                {
                    "name": "Durchschnittlicher Einfluss",
                    "type": "bar",
                    "data": avg_influences,
                    "itemStyle": {
                        "color": "#43A047"  # Grün
                    },
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": "function(params) { return params.value.toFixed(2); }"
                    },
                    "markLine": {
                        "data": [
                            {
                                "type": "average",
                                "name": "Durchschnitt"
                            }
                        ],
                        "label": {
                            "formatter": "{b}: {c}"
                        }
                    }
                },
                {
                    "name": "Standardabweichung",
                    "type": "custom",
                    "renderItem": "function(params, api) { const xIndex = api.value(0); const min = api.value(1); const max = api.value(2); const xValue = api.coord([xIndex, 0]); const minY = api.coord([0, min]); const maxY = api.coord([0, max]); const avgY = api.coord([0, " + json.dumps(
                        avg_influences) + "[xIndex]); const rectWidth = 10; const capWidth = 15; return { type: 'group', children: [ { type: 'line', shape: { x1: xValue[0], y1: minY[1], x2: xValue[0], y2: maxY[1] }, style: { stroke: '#777', lineWidth: 2 } }, { type: 'line', shape: { x1: xValue[0] - capWidth / 2, y1: minY[1], x2: xValue[0] + capWidth / 2, y2: minY[1] }, style: { stroke: '#777', lineWidth: 2 } }, { type: 'line', shape: { x1: xValue[0] - capWidth / 2, y1: maxY[1], x2: xValue[0] + capWidth / 2, y2: maxY[1] }, style: { stroke: '#777', lineWidth: 2 } } ] }; }",
                    "data": error_data,
                    "z": 100
                }
            ]
        }

        return option

    def get_echarts_detailed_analysis(self, limit: int = 15) -> Dict:
        """
        Erzeugt eine detaillierte Analyse der Top-N Trainingsinstanzen mit dem höchsten
        durchschnittlichen Einfluss.

        Args:
            limit: Anzahl der anzuzeigenden Instanzen

        Returns:
            ECharts-Konfiguration als Dictionary
        """
        data = self.get_top_training_instances_avg(limit)

        # Erstelle eine Liste von Charts für jede Trainingsinstanz
        charts = []

        for item in data[:5]:  # Begrenze auf die Top 5 für bessere Übersichtlichkeit
            train_id = item["train_id"]

            # Finde die Zeile in der Influence-Matrix für diese Trainingsinstanz
            row_index = item["orig_idx"]
            test_columns = [col for col in self.attr_matrix.columns if col.startswith("TestIdxPred_")]

            # Extrahiere die Einflüsse dieser Trainingsinstanz auf alle Tests
            influences = {}
            for col in test_columns:
                test_id = self.get_test_label(col)
                value = float(self.attr_matrix.loc[row_index, col]) if row_index < len(self.attr_matrix) else 0
                influences[test_id] = value

            # Sortiere die Einflüsse
            sorted_influences = sorted(influences.items(), key=lambda x: x[1], reverse=True)

            # Extrahiere die Top 10 und Bottom 10 Einflüsse
            top_influences = sorted_influences[:10]
            bottom_influences = sorted_influences[-10:]

            # Erstelle ECharts-Konfiguration für diese Trainingsinstanz
            chart = {
                "title": {
                    "text": f"Train ID {train_id} (Label: {item['label']})",
                    "subtext": f"Avg: {item['avg_influence']:.4f} ± {item['std_influence']:.4f}"
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {
                        "type": "shadow"
                    }
                },
                "grid": {
                    "left": "3%",
                    "right": "4%",
                    "bottom": "15%",
                    "top": "25%",
                    "containLabel": True
                },
                "xAxis": {
                    "type": "category",
                    "data": [test[0] for test in top_influences],
                    "axisLabel": {
                        "rotate": 45,
                        "fontSize": 10
                    },
                    "name": "Test ID"
                },
                "yAxis": {
                    "type": "value",
                    "name": "Einfluss"
                },
                "series": [
                    {
                        "name": "Einfluss",
                        "type": "bar",
                        "data": [test[1] for test in top_influences],
                        "itemStyle": {
                            "color": "function(params) { return params.value >= 0 ? '#1E88E5' : '#E53935'; }"
                        },
                        "label": {
                            "show": True,
                            "position": "function(params) { return params.value >= 0 ? 'top' : 'bottom'; }",
                            "formatter": "function(params) { return params.value.toFixed(2); }",
                            "fontSize": 10
                        }
                    }
                ]
            }

            charts.append(chart)

        # Konfiguration für das Grid-Layout
        return {
            "title": {
                "text": "Detaillierte Einflussanalyse für die Top 5 Trainingsinstanzen",
                "subtext": "Zeigt die jeweils 10 Testinstanzen mit dem höchsten Einfluss"
            },
            "charts": charts,
            "rows": 3,
            "cols": 2
        }

    def get_echarts_comprehensive_analysis(self) -> Dict:
        """
        Erzeugt eine umfassende Übersicht über alle wichtigen Top/Bottom-Analysen.

        Returns:
            ECharts-Konfiguration als Dictionary mit mehreren Charts
        """
        # Erstelle Charts für verschiedene Aspekte
        test_max_chart = self.get_echarts_top_test_max(5)
        test_min_chart = self.get_echarts_top_test_min(5)
        train_max_chart = self.get_echarts_top_training_max(5)
        train_min_chart = self.get_echarts_top_training_min(5)
        train_avg_chart = self.get_echarts_top_training_avg(5)

        # Passe die Titel an
        test_max_chart["title"]["text"] = "Top 5 Tests: Höchster Einfluss"
        test_min_chart["title"]["text"] = "Top 5 Tests: Niedrigster Einfluss"
        train_max_chart["title"]["text"] = "Top 5 Training: Höchster Einfluss"
        train_min_chart["title"]["text"] = "Top 5 Training: Niedrigster Einfluss"
        train_avg_chart["title"]["text"] = "Top 5 Training: Durchschnitt"

        # Passe Grid-Einstellungen an
        for chart in [test_max_chart, test_min_chart, train_max_chart, train_min_chart, train_avg_chart]:
            chart["grid"]["top"] = "25%"

        # Konfiguration für das Grid-Layout
        return {
            "title": {
                "text": "Umfassende Top-Bottom Analyse",
                "subtext": "Übersicht über die wichtigsten Einflussmetriken"
            },
            "charts": [
                test_max_chart,
                test_min_chart,
                train_max_chart,
                train_min_chart,
                train_avg_chart
            ],
            "rows": 3,
            "cols": 2
        }