import streamlit as st
import pickle
import numpy as np
import os
from data_utils import DataUtility
import torch
from datetime import datetime
import networkx as nx
import plotly.graph_objects as go
from collections import deque
import matplotlib.pyplot as plt
from Baumstruktur_visualisierung import plot_tree_with_networkx
import streamlit.components.v1 as components
from plotly_distributions import PlotlyAttributionDistributions
from echarts_distributions import EChartsAttributionDistributions
from streamlit_echarts import st_echarts
import base64
from io import BytesIO
from PIL import Image
from interaction_shap_index import add_interaction_shap_to_tree, extract_interaction_shap
from fashion_mnist_attribution import display_fashion_mnist_attribution
from mcnemar_test import add_mcnemar_edge_metrics, safe_get_attr, extract_accuracy_values, extract_single_accuracy_value

# WICHTIG: set_page_config muss als allererster Streamlit-Befehl stehen
st.set_page_config(
    page_title="Interaktive Visualisierung",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-header {
    font-size: 2rem;
    color: #1E88E5;
    text-align: center;
    margin-bottom: 1.5rem;
}
.section-header-container {
    margin-bottom: 20px;
}
.section-header-title {
    font-size: 1.6rem;
    font-weight: bold;
    color: #1976D2;
    margin-bottom: 5px;
}
.card-container {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 15px;
    margin-bottom: 20px;
    background-color: #ffffff;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.1);
}
.card-header {
    font-size: 1.2rem;
    font-weight: bold;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #e0e0e0;
    color: #1E88E5;
}
</style>
""", unsafe_allow_html=True)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------ Loading Helper Functions ------------------
@st.cache_data
def load_experiment_folders():
    """Findet alle Unterordner im baum_strukturen-Verzeichnis"""
    base_dir = "baum_strukturen"
    if not os.path.exists(base_dir):
        return ["Neu"]  # Fallback auf den Standard-Ordner

    # Alle Unterordner finden (ausschließlich Dateien)
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]

    # Falls keine Unterordner gefunden wurden, füge "." hinzu für das Hauptverzeichnis
    if not folders:
        folders = ["."]

    return sorted(folders)


@st.cache_data
def load_experiment_files(folder="Neu"):
    """Lädt alle Pickle-Dateien aus dem angegebenen Unterordner im baum_strukturen-Verzeichnis"""
    # Fallback-Pfad für den Hauptordner
    if folder == ".":
        experiment_dir = "baum_strukturen"
    else:
        experiment_dir = os.path.join("baum_strukturen", folder)

    # Prüfen, ob der Ordner existiert
    if not os.path.exists(experiment_dir):
        # Fallback auf Standarddatei
        return ["baum_strukturen/baumstruktur_test3485_20250223_122928.pkl"]

    # Alle Pickle-Dateien im Ordner finden
    files = [os.path.join(experiment_dir, f) for f in os.listdir(experiment_dir) if f.endswith('.pkl')]

    # Wenn keine Dateien gefunden wurden, auf Standard-Datei zurückfallen
    if not files:
        return ["baum_strukturen/baumstruktur_test3485_20250223_122928.pkl"]

    return sorted(files)


@st.cache_data
def load_experiment(filepath):
    try:
        with open(filepath, 'rb') as file:
            data = pickle.load(file)

        # Debug-Informationen sammeln
        debug_info = {
            "file_type": type(data).__name__,
            "is_dict": isinstance(data, dict),
            "keys": list(data.keys()) if isinstance(data, dict) else "N/A",
            "has_tree": "tree" in data if isinstance(data, dict) else False,
        }

        # Prüfen, ob es das neue Format ist (Dictionary mit 'tree' Key)
        if isinstance(data, dict) and 'tree' in data:
            # Debug-Info in data speichern
            data["_debug_info"] = debug_info
            # Wir extrahieren nur den Tree, ignorieren Matrizen
            return {'tree': data['tree'], '_debug_info': debug_info}
        else:
            # Altes Format: data ist direkt der Baum
            return {'tree': data, '_debug_info': debug_info}
    except Exception as e:
        # Bei Fehlern ein leeres Ergebnis mit Fehlerinfo zurückgeben
        return {
            'tree': [],
            'error': str(e),
            '_debug_info': {
                "error_occurred": True,
                "error_type": type(e).__name__,
                "error_message": str(e)
            }
        }


@st.cache_data
def load_dataset():
    data_util = DataUtility(device=device)
    return data_util.load_reduced_dataset("data/reduced_dataset_10000.csv")


@st.cache_data
def load_distribution_data():
    """Lädt die Daten für die Verteilungsanalysen."""
    try:
        reduced_data_csv = "data/reduced_dataset_10000.csv"
        attribution_csv = "data_attribution_results/experiment_results_7000_neu_v2_matrix.csv"

        # Überprüfe, ob die Dateien existieren
        if not os.path.exists(reduced_data_csv):
            return None, f"Datei nicht gefunden: {reduced_data_csv}"
        if not os.path.exists(attribution_csv):
            return None, f"Datei nicht gefunden: {attribution_csv}"

        # Erstelle und gib das Objekt zurück
        plotly_dist = PlotlyAttributionDistributions(reduced_data_csv, attribution_csv)
        return plotly_dist, None
    except Exception as e:
        return None, str(e)


@st.cache_data
def load_echarts_distribution_data():
    """Lädt die Daten für die ECharts-Verteilungsanalysen."""
    try:
        reduced_data_csv = "data/reduced_dataset_10000.csv"
        attribution_csv = "data_attribution_results/experiment_results_7000_neu_v2_matrix.csv"

        # Überprüfe, ob die Dateien existieren
        if not os.path.exists(reduced_data_csv):
            return None, f"Datei nicht gefunden: {reduced_data_csv}"
        if not os.path.exists(attribution_csv):
            return None, f"Datei nicht gefunden: {attribution_csv}"

        # Erstelle und gib das Objekt zurück
        echarts_dist = EChartsAttributionDistributions(reduced_data_csv, attribution_csv)
        return echarts_dist, None
    except Exception as e:
        return None, str(e)


def convert_gray_to_rgb(image):
    if image.ndim == 2:
        return np.stack((image,) * 3, axis=-1)
    return image


def extract_label(label):
    if hasattr(label, "cpu"):
        return label.cpu().item()
    return label


# Einstellungen für responsives Layout
def get_responsive_settings():
    """
    Liefert responsive Einstellungen mit festen Werten für die Präsentation.
    Verwendet immer das Desktop/Wide-Layout.
    """
    # Standard-Werte für Desktop/Wide-Layout
    settings = {
        'images_per_row': 4,
        'image_width': 120,
        'layout_mode': 'horizontal',  # Immer horizontal für die Präsentation
        'test_image_width': 180
    }

    return settings


# ------------------ Layout-Funktion für ein baumartiges (layered) Layout für Plotly ------------------
def layered_tree_layout(G, root, layer_width=10.0, layer_height=6.0):
    """
    Ordnet die Knoten in Schichten (Levels) an, beginnend beim root.
    Mit optimierten Abständen für bessere Übersichtlichkeit.
    """
    levels = {}
    visited = set()
    queue = deque([(root, 0)])
    visited.add(root)

    # Knoten nach Ebenen gruppieren
    while queue:
        node, depth = queue.popleft()
        if depth not in levels:
            levels[depth] = []
        levels[depth].append(node)

        # Kinder in sortierter Reihenfolge hinzufügen für bessere Verteilung
        children = sorted(list(G.successors(node)), key=lambda x: len(x))
        for child in children:
            if child not in visited:
                visited.add(child)
                queue.append((child, depth + 1))

    pos = {}
    max_depth = max(levels.keys()) if levels else 0

    # Horizontale Verteilung der Knoten pro Ebene optimieren
    for depth in range(max_depth + 1):
        if depth not in levels:
            continue

        layer_nodes = levels[depth]

        # Knoten nach Größe sortieren für konsistentes Layout
        layer_nodes_sorted = sorted(layer_nodes, key=lambda x: len(x))
        n = len(layer_nodes_sorted)

        # Bei tieferen Ebenen mehr horizontalen Platz verwenden
        width_factor = 4.0 + (depth * 1.2)  # Erhöht für mehr Platz

        # Horizontale Verschiebung für ungerade/gerade Ebenen
        x_offset = 0.5 * depth if depth % 2 == 1 else -0.3 * depth

        for i, node in enumerate(layer_nodes_sorted):
            # Nicht-lineare Positionierung für bessere Verteilung
            relative_pos = (i + 0.5) / n

            # Zentralere Knoten bekommen mehr Platz (verhindert Überlappungen in der Mitte)
            adjusted_pos = relative_pos
            if relative_pos > 0.3 and relative_pos < 0.7:
                # Dehne den mittleren Bereich
                adjusted_pos = 0.3 + (relative_pos - 0.3) * 1.4

            # Berechne Position mit allen Faktoren
            x = adjusted_pos * layer_width * width_factor + x_offset
            y = -depth * layer_height

            # Konsistentes aber verteiltes Jittering zur Vermeidung von Überlappungen
            hash_val = hash(str(node)) % 100 / 100.0
            jitter_x = (hash_val - 0.5) * 0.8  # -0.4 bis +0.4
            jitter_y = ((hash_val * 17) % 100 / 100.0 - 0.5) * 0.5  # -0.25 bis +0.25

            pos[node] = (x + jitter_x, y + jitter_y)

    return pos


def plot_tree_with_plotly_tree(tree, selected_test_indices=None, highlight_train_indices=None, x_test=None,
                               x_train=None, y_train=None):
    """
    Erstellt einen interaktiven Baum-Graphen aus der übergebenen Baumstruktur (tree).
    Unterstützt zwei Test-Indices: Der erste wird durch Farbe, der zweite durch Größe visualisiert.
    Kann Knoten entweder nach Sample Accuracy oder nach Interaction SHAP einfärben.
    """
    import base64
    from io import BytesIO
    import matplotlib.pyplot as plt
    import numpy as np
    import networkx as nx

    # Prüfen, ob nach SHAP oder Sample Accuracy eingefärbt werden soll
    color_by_shap = st.session_state.get('color_by_shap', False)

    # HIER EINFÜGEN: Faith-SHAP Berechnung
    # Berechne den Interaction SHAP für jeden Knoten
    if selected_test_indices and len(selected_test_indices) > 0:
        # Verwende die Methode aus der Sidebar (falls definiert)
        method = st.session_state.get('shap_method', 'simple')
        tree = add_interaction_shap_to_tree(tree, selected_test_indices[0], method=method)

    G = nx.DiGraph()

    # [Rest der ursprünglichen Initialisierung bleibt unverändert]
    if highlight_train_indices is None:
        highlight_train_indices = []
    if selected_test_indices is None:
        selected_test_indices = []
    primary_influence_values = {}
    secondary_influence_values = {}
    interaction_shap_values = {}  # Neue Variable für die SHAP-Werte
    highlighted_nodes = set()
    DEBUG = False

    # Knoten anlegen mit verbesserten Labels und Fallbacks für verschiedene Formate
    for level_idx, level in enumerate(tree):
        for node in level:
            # Sichere Attributzugriffe für unterschiedliche Formate
            train_ids = safe_get_attr(node, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])
            key = tuple(sorted(train_ids))

            # Hervorhebungslogik (unverändert)
            should_highlight = False
            if highlight_train_indices:
                if level_idx == 1:
                    should_highlight = any(idx in train_ids for idx in highlight_train_indices)
                else:
                    should_highlight = all(idx in train_ids for idx in highlight_train_indices)
            if should_highlight:
                highlighted_nodes.add(key)

            # WICHTIG: Die ursprüngliche extract_accuracy_values-Funktion für primary_acc und secondary_acc beibehalten
            primary_acc, overall_acc, secondary_acc = extract_accuracy_values(node, selected_test_indices)

            # Interaction SHAP separat extrahieren
            interaction_shap = extract_interaction_shap(node)

            # Speichere die SHAP-Werte, wenn vorhanden
            if interaction_shap is not None and isinstance(interaction_shap, (int, float)):
                interaction_shap_values[key] = float(interaction_shap)

            # Rest der Zuweisungen wie ursprünglich
            if primary_acc is not None and isinstance(primary_acc, (int, float)):
                primary_influence_values[key] = float(primary_acc)

            if secondary_acc is not None and isinstance(secondary_acc, (int, float)):
                secondary_influence_values[key] = float(secondary_acc)

            if overall_acc is not None and isinstance(overall_acc, (int, float)):
                G.add_node(key, overall_accuracy=float(overall_acc))

            # Hover-Text mit zusätzlichem Interaction SHAP
            hover_text = f"Train-Indizes: {key}<br>"

            if key in primary_influence_values:
                test_idx_text = f"Test-Index {selected_test_indices[0]}" if selected_test_indices else "Sample"
                hover_text += f"<b>{test_idx_text} Accuracy: {primary_influence_values[key]:.2f}</b> (Farbe)<br>"

            if key in secondary_influence_values:
                hover_text += f"<b>Test-Index {selected_test_indices[1]} Accuracy: {secondary_influence_values[key]:.2f}</b> (Größe)<br>"

            if overall_acc is not None and isinstance(overall_acc, (int, float)):
                hover_text += f"Overall Accuracy: {float(overall_acc):.2f}<br>"

            # Interaction SHAP hinzufügen
            if interaction_shap is not None and isinstance(interaction_shap, (int, float)):
                if color_by_shap:
                    hover_text += f"<b>Interaction SHAP: {interaction_shap:.3f}</b> (Farbe)<br>"
                else:
                    hover_text += f"Interaction SHAP: {interaction_shap:.3f}<br>"

            # Varianz hinzufügen (unverändert)
            variance = safe_get_attr(node, 'variance', ['var'], None)
            if variance is not None and isinstance(variance, (int, float)):
                hover_text += f"Variance: {variance:.3f}<br>"

            # Display-Text für den Knoten
            if not train_ids:
                display_text = "Root"
                if key in primary_influence_values:
                    display_text += f"\nS1:{primary_influence_values[key]:.2f}"
                if key in secondary_influence_values:
                    display_text += f"\nS2:{secondary_influence_values[key]:.2f}"
                if overall_acc is not None and isinstance(overall_acc, (int, float)):
                    display_text += f"\nO:{float(overall_acc):.2f}"
                # Interaction SHAP hinzufügen
                if interaction_shap is not None and isinstance(interaction_shap, (int, float)):
                    display_text += f"\nI:{interaction_shap:.2f}"

                G.add_node(key, is_root=True)
            else:
                # Knappe Darstellung wie im Original
                if len(train_ids) > 2:
                    train_text = f"T{train_ids[0]}+{len(train_ids) - 1}"
                else:
                    indices_str = ','.join(str(idx) for idx in train_ids)
                    train_text = f"T{indices_str}"

                display_text = train_text

                if key in primary_influence_values:
                    display_text += f"\nS1:{primary_influence_values[key]:.2f}"
                if key in secondary_influence_values:
                    display_text += f"\nS2:{secondary_influence_values[key]:.2f}"
                if overall_acc is not None and isinstance(overall_acc, (int, float)):
                    display_text += f"\nO:{float(overall_acc):.2f}"
                # Interaction SHAP hinzufügen
                if interaction_shap is not None and isinstance(interaction_shap, (int, float)):
                    display_text += f"\nI:{interaction_shap:.2f}"

            G.add_node(key, display_text=display_text, hover_text=hover_text,
                       node_level=level.index(node) if level else 0,
                       is_highlighted=key in highlighted_nodes)

    # Kanten anlegen
    for d in range(len(tree) - 1):
        for node1 in tree[d]:
            # Sichere Attributzugriffe für Train-IDs
            train_ids1 = safe_get_attr(node1, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'], [])
            set1 = set(train_ids1)

            for node2 in tree[d + 1]:
                # Sichere Attributzugriffe für Train-IDs
                train_ids2 = safe_get_attr(node2, 'active_train_idcs', ['train_samples', 'train_indices', 'train_idcs'],
                                           [])
                set2 = set(train_ids2)

                if set1.issubset(set2) and (len(set2) - len(set1)) == 1:
                    edge_key1 = tuple(sorted(train_ids1))
                    edge_key2 = tuple(sorted(train_ids2))
                    G.add_edge(edge_key1, edge_key2)

    # Bestimme den Root-Knoten
    root = None
    for n in G.nodes():
        if len(n) == 0:
            root = n
            break
    if root is None:
        root = min(G.nodes(), key=lambda k: len(k))

    # McNemar-Teststatistiken zu den Kanten hinzufügen
    G = add_mcnemar_edge_metrics(G, tree, selected_test_indices)

    # Berechne das Layout mit noch größeren Abständen
    pos = layered_tree_layout(G, root, layer_width=8.0, layer_height=5.0)

    # Erstelle eine leere Figure
    fig = go.Figure()

    # Node IDs für die Zuordnung
    node_ids = list(G.nodes())

    # Knotenkoordinaten mit separatem Text für Anzeige und Hover
    node_x, node_y = [], []
    display_texts, hover_texts = [], []
    node_colors = []
    border_colors = []  # Liste für Rahmenfarben
    border_widths = []  # Liste für Rahmenbreiten
    node_sizes = []  # Liste für Knotengrößen
    color_values = []  # Liste der Einflusswerte für die Farbzuordnung
    text_positions = []
    custom_data = []  # Für die Speicherung der Node-IDs
    node_symbols = []  # Liste für Knotensymbole (normal vs. root)

    # Bestimme Min und Max der Einflusswerte für die Farbskala (primärer Test-Index oder SHAP)
    if color_by_shap:
        # SHAP-Werte für die Farbskala
        min_color_value = min(interaction_shap_values.values()) if interaction_shap_values else -1.0
        max_color_value = max(interaction_shap_values.values()) if interaction_shap_values else 1.0
        # Beschränke auf -1 bis 1 für SHAP-Werte
        min_color_value = max(min_color_value, -1.0)
        max_color_value = min(max_color_value, 1.0)
    else:
        # Sample Accuracy für die Farbskala
        min_color_value = min(primary_influence_values.values()) if primary_influence_values else 0
        max_color_value = max(primary_influence_values.values()) if primary_influence_values else 1

    # Bestimme Min und Max der Einflusswerte für die Größenskala (sekundärer Test-Index)
    min_secondary = min(secondary_influence_values.values()) if secondary_influence_values else 0
    max_secondary = max(secondary_influence_values.values()) if secondary_influence_values else 1

    # Standardfarbe für Knoten ohne Einflusswert
    default_color = 'rgba(180, 180, 180, 1.0)'  # Grau ohne Transparenz

    # Farbe für hervorgehobene Knoten
    highlight_border_color = 'rgba(0, 0, 0, 1.0)'  # Schwarz für den Rahmen
    normal_border_color = 'rgba(50, 50, 50, 1.0)'  # Normaler Rahmen ohne Transparenz

    # Root-Knoten-Koordinaten speichern für Test-Bild
    root_x, root_y = None, None

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        display_texts.append(G.nodes[node]['display_text'])
        hover_texts.append(G.nodes[node]['hover_text'])
        custom_data.append(node_ids.index(node))  # Speichere den Index des Knotens

        # Speichere Root-Knoten-Koordinaten
        is_root = G.nodes[node].get('is_root', False)
        if is_root or node == root:
            root_x, root_y = x, y
            # Verwende ein Quadrat für den Root-Knoten (statt Kreis)
            node_symbols.append('square')
        else:
            node_symbols.append('circle')  # Verwende Kreis für alle anderen Knoten

        # Prüfen, ob der Knoten hervorgehoben werden soll
        is_highlighted = G.nodes[node].get('is_highlighted', False)

        # Rahmenfarbe und -breite basierend auf Hervorhebung
        if is_highlighted:
            border_colors.append(highlight_border_color)
            border_widths.append(3.0)  # Dickerer Rahmen für hervorgehobene Knoten
        else:
            border_colors.append(normal_border_color)
            border_widths.append(1.5)  # Normaler Rahmen

        # NEU: Knotengröße basierend auf dem sekundären Test-Index (oder Standardgröße)
        base_size = 25  # Basisgröße für Knoten
        if node in secondary_influence_values:
            # Skaliere die Größe basierend auf dem sekundären Einfluss (0.0-1.0 auf 15-55)
            secondary_value = secondary_influence_values[node]
            normalized_value = (secondary_value - min_secondary) / (
                    max_secondary - min_secondary) if max_secondary > min_secondary else 0.5
            node_size = 15 + (normalized_value * 40)  # 15-55 basierend auf 0-1 Werten
        else:
            # Standardgrößen verwenden
            if is_highlighted:
                node_size = 30  # Etwas größer für hervorgehobene Knoten
            else:
                node_size = base_size

        node_sizes.append(node_size)

        # Variable Textpositionierung basierend auf Knotenposition im Baum
        level_index = G.nodes[node].get('node_level', 0) % 4
        positions = ["top center", "bottom center", "top right", "bottom right"]
        text_positions.append(positions[level_index])

        # GEÄNDERT: Farbkodierung entweder nach SHAP oder Sample Accuracy
        if color_by_shap and node in interaction_shap_values:
            # Farbkodierung nach Interaction SHAP
            color_values.append(interaction_shap_values[node])
            node_colors.append(None)  # Wird später über die Colorscale definiert
        elif not color_by_shap and node in primary_influence_values:
            # Farbkodierung nach Sample Accuracy (ursprüngliche Methode)
            color_values.append(primary_influence_values[node])
            node_colors.append(None)  # Wird später über die Colorscale definiert
        else:
            # Für Knoten ohne Einflusswert eine Standardfarbe verwenden
            color_values.append(None)
            node_colors.append(default_color)

    # Wähle Farbschema basierend auf dem Einfärbungsmodus
    if color_by_shap:
        # Divergierende Farbskala für SHAP-Werte (-1 bis 1)
        colorscale = [
            [0.0, "rgb(220, 50, 50)"],  # Rot für negative Werte
            [0.4, "rgb(255, 200, 200)"],  # Hellrot
            [0.5, "rgb(255, 255, 255)"],  # Weiß für Null
            [0.6, "rgb(200, 220, 255)"],  # Hellblau
            [1.0, "rgb(40, 80, 255)"]     # Blau für positive Werte
        ]
        colorbar_title = f"Interaction SHAP ({st.session_state.get('shap_method', 'simple')})"
    else:
        # Monochrome Farbskala für Accuracy (0 bis 1)
        colorscale = [
            [0.0, "rgb(220, 240, 255)"],  # Sehr helles Blau für niedrige Werte
            [0.3, "rgb(150, 200, 255)"],  # Mittleres Blau
            [0.7, "rgb(50, 120, 220)"],  # Kräftiges Blau
            [1.0, "rgb(10, 50, 150)"]  # Sehr dunkles Blau für hohe Werte
        ]
        colorbar_title = f"Accuracy für Test-Index {selected_test_indices[0]}" if selected_test_indices else "Sample Accuracy"

    # Verbesserter Node-Trace mit Farbkodierung
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hovertext=hover_texts,
        hoverinfo='text',
        customdata=custom_data,
        marker=dict(
            size=node_sizes,
            color=[v for v in color_values if v is not None],
            colorscale=colorscale,
            symbol=node_symbols,
            colorbar=dict(
                title=dict(
                    text=colorbar_title,
                    side="right"
                ),
                thickness=15,
                len=0.5,
                y=0.5,
                yanchor="middle"
            ),
            cmin=min_color_value,
            cmax=max_color_value,
            opacity=1.0,
            line=dict(
                width=border_widths,
                color=border_colors
            )
        ),
        textfont=dict(
            size=9,
            family='Arial, sans-serif',
            color='rgba(0,0,0,1.0)'
        )
    )

    # Kanten zur Figure hinzufügen
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]

        # Mittelpunkt der Kante berechnen
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2

        # Prüfen, ob beide Knoten hervorgehoben sind
        is_highlighted_edge = (edge[0] in highlighted_nodes and edge[1] in highlighted_nodes)

        # McNemar-Ergebnisse abrufen, falls vorhanden
        mcnemar_result = G.edges[edge].get('mcnemar_result', {})
        p_value = mcnemar_result.get('p_value')
        is_significant = mcnemar_result.get('is_significant', False)

        # Mit Option zum Ein-/Ausschalten der p-Wert-Hervorhebung
        if is_highlighted_edge:
            # Hervorgehobene Kanten (durch Trainingsindizes) haben immer spezielle Formatierung
            edge_color = 'rgba(0, 0, 0, 0.7)'
            edge_width = 2.5
            edge_dash = 'solid'
        elif p_value is not None and st.session_state.get('highlight_edges_by_pvalue', True):
            # Wissenschaftlich übliche Kategorien für Signifikanz
            if p_value < 0.001:  # Hochsignifikant (***)
                edge_color = 'rgba(178, 34, 34, 0.85)'  # Kräftiges Rot (Firebrick)
                edge_width = 3.0
                edge_dash = 'solid'
            elif p_value < 0.01:  # Sehr signifikant (**)
                edge_color = 'rgba(220, 20, 60, 0.75)'  # Mittleres Rot (Crimson)
                edge_width = 2.5
                edge_dash = 'dash'
            elif p_value < 0.05:  # Signifikant (*)
                edge_color = 'rgba(255, 99, 71, 0.65)'  # Helleres Rot (Tomato)
                edge_width = 2.0
                edge_dash = 'solid'
            else:  # Nicht signifikant
                edge_color = 'rgba(160, 160, 160, 0.4)'  # Hellgrau
                edge_width = 1.0
                edge_dash = 'solid'
        else:
            # Wenn p-Wert-Hervorhebung deaktiviert ist oder kein p-Wert existiert
            # Einheitliche Formatierung
            edge_color = 'rgba(136, 136, 136, 0.5)'  # Standard grau
            edge_width = 1.5
            edge_dash = 'solid'

        if p_value is not None:
            # Wissenschaftliche Notation mit Sternchen
            sig_stars = ""
            sig_level = ""
            sig_color = ""
            if p_value < 0.001:
                sig_stars = " ***"
                sig_level = "<b>Hochsignifikant</b> (p < 0.001)"
                sig_color = "dunkelrot"
            elif p_value < 0.01:
                sig_stars = " **"
                sig_level = "<b>Sehr signifikant</b> (p < 0.01)"
                sig_color = "mittelrot"
            elif p_value < 0.05:
                sig_stars = " *"
                sig_level = "<b>Signifikant</b> (p < 0.05)"
                sig_color = "hellrot"
            else:
                sig_level = "<b>Nicht signifikant</b> (p ≥ 0.05)"
                sig_color = "grau"

            hover_text = f"<b>p = {p_value:.4f}{sig_stars}</b><br>{sig_level}"

            # Bei signifikanten Werten zusätzliche Informationen
            effect_direction = ""
            if 'contingency_table' in mcnemar_result:
                ct = mcnemar_result['contingency_table']
                b_value = ct.get('b', 0)
                c_value = ct.get('c', 0)

                # McNemar-Tabellenwerte anzeigen
                hover_text += f"<br><br>McNemar-Tabelle: {b_value}:{c_value}"

                # Interpretation des Effekts hinzufügen
                if b_value > c_value:
                    effect_direction = "<span style='color:red;'>Negativer Einfluss</span> des Trainingsbeispiels"
                elif c_value > b_value:
                    effect_direction = "<span style='color:green;'>Positiver Einfluss</span> des Trainingsbeispiels"
                else:
                    effect_direction = "Neutraler Einfluss des Trainingsbeispiels"

                # Chi-Quadrat-Wert berechnen (wenn möglich)
                if (b_value + c_value) > 0:
                    chi_square = ((abs(b_value - c_value) - 1) ** 2) / (b_value + c_value)
                    hover_text += f"<br>χ² = {chi_square:.2f}"

                # Interpretation hinzufügen
                hover_text += f"<br>{effect_direction}"

                # Einfache Erklärung für die Interpretation
                hover_text += f"<br><br><b>Interpretation:</b><br>"
                if b_value > 0 and c_value > 0:
                    hover_text += f"• {b_value} Testfälle wurden schlechter<br>• {c_value} Testfälle wurden besser"
                elif b_value > 0 and c_value == 0:
                    hover_text += f"• {b_value} Testfälle wurden schlechter<br>• Keine Testfälle wurden besser"
                elif b_value == 0 and c_value > 0:
                    hover_text += f"• Keine Testfälle wurden schlechter<br>• {c_value} Testfälle wurden besser"

            # Visuelle Hinweise (übereinstimmend mit der Legende)
            hover_text += f"<br><br>Farbe: {sig_color}"
            if p_value < 0.01 and p_value >= 0.001:
                hover_text += "<br>Stil: gestrichelt"
            else:
                hover_text += "<br>Stil: durchgezogen"
        else:
            hover_text = "Kein p-Wert verfügbar"

        # Hinzufügen der eigentlichen Kante mit verbessertem Linienstil
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode='lines',
            line=dict(
                width=edge_width,
                color=edge_color,
                dash=edge_dash
            ),
            hoverinfo='none',
            showlegend=False,
            customdata=[node_ids.index(edge[0]), node_ids.index(edge[1]), None]
        )

        # Füge Kanten-Trace zur Figure hinzu
        fig.add_trace(edge_trace)

        # Code für p-Wert-Boxen
        if p_value is not None and p_value < 0.05 and st.session_state.get('show_p_value_boxes', False):
            # Wissenschaftliche Notation mit Sternchen
            sig_stars = ""
            box_color = ""
            if p_value < 0.001:
                sig_stars = "***"
                box_color = "rgba(178, 34, 34, 0.9)"  # Kräftiges Rot
            elif p_value < 0.01:
                sig_stars = "**"
                box_color = "rgba(220, 20, 60, 0.8)"  # Mittleres Rot
            elif p_value < 0.05:
                sig_stars = "*"
                box_color = "rgba(255, 99, 71, 0.7)"  # Helleres Rot

            # Berechne leichten Versatz, um Überschneidungen zu vermeiden
            offset_factor = (hash(str(edge[0])) + hash(str(edge[1]))) % 10 / 30.0

            # Schlanke Textbeschriftung für signifikante p-Werte
            fig.add_annotation(
                x=mid_x + (offset_factor - 0.15) * (x1 - x0),
                y=mid_y + (offset_factor - 0.15) * (y1 - y0),
                text=f"p={p_value:.3f}{sig_stars}",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1,
                arrowcolor=box_color,
                font=dict(size=9, color="white"),
                bgcolor=box_color,
                bordercolor=box_color,
                borderwidth=1,
                borderpad=3,
                opacity=0.9
            )

        # Füge einen unsichtbaren Marker in der Mitte der Kante hinzu für Hover-Effekt
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2

        # Unsichtbarer Marker für Hover-Effekt
        hover_marker = go.Scatter(
            x=[mid_x],
            y=[mid_y],
            mode='markers',
            marker=dict(
                size=8,
                color='rgba(0,0,0,0)',  # Unsichtbarer Marker
                line=dict(width=0)
            ),
            text=[hover_text],
            hoverinfo='text',
            showlegend=False
        )
        fig.add_trace(hover_marker)

    # JETZT fügen wir den node_trace NACH den Kanten ein, so dass die Knoten über den Kanten liegen
    fig.add_trace(node_trace)

    # Angepasstes Layout
    # Sicherheitsprüfung für node_x und node_y
    if not isinstance(node_x, list) and isinstance(node_x, (int, float)):
        node_x = [node_x]
    if not isinstance(node_y, list) and isinstance(node_y, (int, float)):
        node_y = [node_y]

    # Berechne Min, Max und Range für x und y
    max_x = max(node_x) if node_x else 1
    min_x = min(node_x) if node_x else 0
    x_range = max_x - min_x  # x_range muss hier definiert werden

    max_y = max(node_y) if node_y else 0
    min_y = min(node_y) if node_y else -1
    y_range = max_y - min_y  # y_range muss hier definiert werden

    # Stark erweiterte Grenzen um viel mehr Platz zu schaffen
    x_padding = x_range * 0.4
    y_padding = abs(y_range) * 0.4

    # Titel mit Information zu Test-Indices und Einfärbungsart
    test_info = ""
    if selected_test_indices:
        if len(selected_test_indices) == 1:
            test_info = f" für Test-Index {selected_test_indices[0]}"
        elif len(selected_test_indices) == 2:
            test_info = f" für Test-Indices {selected_test_indices[0]} (Farbe) und {selected_test_indices[1]} (Größe)"

    # Einfärbungsinfo hinzufügen
    colorby_info = " (nach Interaction SHAP)" if color_by_shap else ""
    title_text = f'Interaktive Baum-Visualisierung{test_info}{colorby_info}'

    # Angepasstes Layout mit Auto-Scale für den gesamten Baum
    fig.update_layout(
        title=dict(
            text=title_text,
            font=dict(size=18, family='Arial, sans-serif'),
            x=0.5,  # Zentriert
        ),
        showlegend=False,
        hovermode='closest',
        margin=dict(b=80, l=50, r=50, t=100),  # Erhöhter Abstand oben für den längeren Titel
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min_x - x_padding, max_x + x_padding],
            autorange=True,  # Auto-Range aktivieren
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min_y - y_padding, max_y + y_padding],
            autorange=True,  # Auto-Range aktivieren
            scaleanchor="x",  # Y-Achse an X-Achse koppeln für konsistente Skalierung
            scaleratio=1  # 1:1 Verhältnis beibehalten
        ),
        plot_bgcolor='rgba(245,245,250,0.95)',
        paper_bgcolor='white',
        height=1000,  # Angepasste Höhe für bessere Darstellung
        width=1400,  # Angepasste Breite für bessere Darstellung
        dragmode='zoom',  # Standard-Drag-Modus (zoom) aktivieren
        clickmode='event',  # Nur Klick-Events aktivieren
        modebar=dict(
            add=['resetscale']  # Reset-Scale-Button hinzufügen
        ),
        autosize=True,  # Automatische Größenanpassung aktivieren
    )

    # Kommentar zur Visualisierungsmethode hinzufügen
    if color_by_shap:
        # Info zur SHAP-Einfärbung hinzufügen
        fig.add_annotation(
            x=0.01,
            y=0.01,
            xref="paper",
            yref="paper",
            text=f"Einfärbung nach Interaction SHAP ({st.session_state.get('shap_method', 'simple')})",
            showarrow=False,
            font=dict(size=12, color="black"),
            align="left",
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="black",
            borderwidth=1,
            borderpad=4
        )
    elif len(selected_test_indices) >= 2:
        # Ursprüngliche Info für Sample Accuracy
        fig.add_annotation(
            x=0.01,
            y=0.01,
            xref="paper",
            yref="paper",
            text=f"Test-Index {selected_test_indices[0]}: Farbe | Test-Index {selected_test_indices[1]}: Größe",
            showarrow=False,
            font=dict(size=12, color="black"),
            align="left",
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="black",
            borderwidth=1,
            borderpad=4
        )

    # Kommentar für McNemar-Test hinzufügen
    if selected_test_indices:
        mcnemar_info = "Dickere Kanten = kleinere p-Werte, " if st.session_state.get('highlight_edges_by_pvalue', True) else ""
        fig.add_annotation(
            x=0.01,
            y=0.05,
            xref="paper",
            yref="paper",
            text=f"McNemar-Test: {mcnemar_info}signifikante Werte (p<0.05) rot markiert",
            showarrow=False,
            font=dict(size=12, color="black"),
            align="left",
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="black",
            borderwidth=1,
            borderpad=4
        )

    # Füge die Test-Bilder als Overlays hinzu (Rest der Funktion unverändert)
    if x_test is not None and selected_test_indices and len(
            selected_test_indices) > 0 and root_x is not None and root_y is not None:
        try:
            # Wenn nur ein Test-Index vorhanden ist
            if len(selected_test_indices) == 1:
                # Verwende den ersten Test-Index
                selected_test_idx = selected_test_indices[0]

                # Extrahiere das Test-Bild
                if hasattr(x_test, "cpu"):
                    test_img = x_test[selected_test_idx].cpu().numpy().reshape(28, 28)
                else:
                    test_img = x_test[selected_test_idx].reshape(28, 28)

                # Konvertiere in RGB, falls es ein Graustufenbild ist
                if len(test_img.shape) == 2:
                    test_img_rgb = np.stack((test_img,) * 3, axis=-1)
                else:
                    test_img_rgb = test_img

                # Skaliere die Werte auf 0-255, falls nötig
                if test_img_rgb.max() <= 1.0:
                    test_img_rgb = (test_img_rgb * 255).astype(np.uint8)

                # Erzeuge ein PIL-Bild
                from PIL import Image
                pil_img = Image.fromarray(test_img_rgb.astype(np.uint8))

                # Konvertiere Bild in base64-String
                buffer = BytesIO()
                pil_img.save(buffer, format="PNG")
                img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

                # Bildgröße anpassen - mache das Bild etwas kleiner als den Knoten
                img_width = 0.8  # Kleinere Bildbreite für bessere Zentrierung
                img_height = 0.8  # Kleinere Bildhöhe für bessere Zentrierung

                # Füge das Bild als Layout-Bild hinzu - exakt auf den Root-Knoten zentriert
                fig.add_layout_image(
                    dict(
                        source=f"data:image/png;base64,{img_str}",
                        x=root_x,  # X-Koordinate des Root-Knotens
                        y=root_y,  # Y-Koordinate des Root-Knotens
                        xref="x",
                        yref="y",
                        sizex=img_width,
                        sizey=img_height,
                        sizing="contain",
                        opacity=1.0,
                        layer="above",
                        xanchor="center",  # Zentriere horizontal
                        yanchor="middle"  # Zentriere vertikal
                    )
                )

            # Wenn zwei Test-Indizes vorhanden sind
            elif len(selected_test_indices) == 2:
                for i, test_idx in enumerate(selected_test_indices):
                    # Extrahiere das Test-Bild
                    if hasattr(x_test, "cpu"):
                        test_img = x_test[test_idx].cpu().numpy().reshape(28, 28)
                    else:
                        test_img = x_test[test_idx].reshape(28, 28)

                    # Konvertiere in RGB, falls es ein Graustufenbild ist
                    if len(test_img.shape) == 2:
                        test_img_rgb = np.stack((test_img,) * 3, axis=-1)
                    else:
                        test_img_rgb = test_img

                    # Skaliere die Werte auf 0-255, falls nötig
                    if test_img_rgb.max() <= 1.0:
                        test_img_rgb = (test_img_rgb * 255).astype(np.uint8)

                    # Erzeuge ein PIL-Bild
                    from PIL import Image
                    pil_img = Image.fromarray(test_img_rgb.astype(np.uint8))

                    # Konvertiere Bild in base64-String
                    buffer = BytesIO()
                    pil_img.save(buffer, format="PNG")
                    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

                    # Bildgröße anpassen
                    img_width = 0.7  # Etwas kleinere Bildbreite für zwei Bilder
                    img_height = 0.7  # Etwas kleinere Bildhöhe für zwei Bilder

                    # Position abhängig vom Index (erstes links, zweites rechts vom Root-Knoten)
                    if i == 0:
                        # Erstes Bild (für Farbe) - Links vom Root-Knoten
                        pos_x = root_x - 1.0  # Links vom Root-Knoten
                        pos_y = root_y + 0.5  # Etwas höher als der Root-Knoten
                        visual_type = "Farbe"
                    else:
                        # Zweites Bild (für Größe) - Rechts vom Root-Knoten
                        pos_x = root_x + 1.0  # Rechts vom Root-Knoten
                        pos_y = root_y + 0.5  # Etwas höher als der Root-Knoten
                        visual_type = "Größe"

                    # Füge das Bild hinzu
                    fig.add_layout_image(
                        dict(
                            source=f"data:image/png;base64,{img_str}",
                            x=pos_x,
                            y=pos_y,
                            xref="x",
                            yref="y",
                            sizex=img_width,
                            sizey=img_height,
                            sizing="contain",
                            opacity=1.0,
                            layer="above",
                            xanchor="center",
                            yanchor="middle"
                        )
                    )

        except Exception as e:
            print(f"Error adding test image: {e}")

    # Trainingsbilder für Knoten der ersten Ebene hinzufügen
    if x_train is not None and len(tree) > 1:
        # Liste der Knoten in der ersten Ebene, die einzelne Trainingsindizes repräsentieren
        first_level_nodes = []

        # Durchlaufe alle Knoten im Graphen
        for node in G.nodes():
            # Überspringe den Root-Knoten
            if node == root or len(node) == 0:
                continue

            # Wir suchen nach Knoten, die genau einen Trainingsindex haben
            if len(node) == 1:
                train_idx = node[0]  # Der einzelne Trainingsindex
                first_level_nodes.append((train_idx, node))

        # Für jeden Knoten der ersten Ebene mit genau einem Trainingsindex
        for train_idx, key in first_level_nodes:
            # Hol die Position des Knotens
            if key in pos:
                node_x, node_y = pos[key]

                try:
                    # Extrahiere das Trainingsbild
                    if hasattr(x_train, "cpu"):
                        train_img = x_train[train_idx].cpu().numpy().reshape(28, 28)
                    else:
                        train_img = x_train[train_idx].reshape(28, 28)

                    # Konvertiere in RGB, falls es ein Graustufenbild ist
                    train_img_rgb = convert_gray_to_rgb(train_img)

                    # Skaliere die Werte auf 0-255, falls nötig
                    if train_img_rgb.max() <= 1.0:
                        train_img_rgb = (train_img_rgb * 255).astype(np.uint8)

                    # Erzeuge ein PIL-Bild
                    from PIL import Image
                    pil_img = Image.fromarray(train_img_rgb.astype(np.uint8))

                    # Konvertiere Bild in base64-String
                    buffer = BytesIO()
                    pil_img.save(buffer, format="PNG")
                    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

                    # Füge das Bild als Layout-Bild hinzu
                    fig.add_layout_image(
                        dict(
                            source=f"data:image/png;base64,{img_str}",
                            x=node_x,
                            y=node_y,
                            xref="x",
                            yref="y",
                            sizex=0.4,  # Kleinere Bildbreite für bessere Zentrierung
                            sizey=0.4,  # Kleinere Bildhöhe für bessere Zentrierung
                            sizing="contain",
                            opacity=0.8,
                            layer="above",
                            xanchor="center",  # Zentriere horizontal
                            yanchor="middle"  # Zentriere vertikal
                        )
                    )
                except Exception as e:
                    print(f"Error adding training image for index {train_idx}: {str(e)}")

    return fig

# Funktion zum Rendern von ECharts-Subplots in einem Grid
def render_echarts_grid(option, rows, cols, height=None):
    """
    Rendert mehrere ECharts-Charts in einem Grid-Layout.
    """
    if "charts" not in option or not option["charts"]:
        st.warning("Keine Charts für Grid-Layout gefunden.")
        return

    charts = option["charts"]
    title = option.get("title", {})

    # Titel anzeigen
    st.markdown(f"<h2 style='text-align:center; font-size:18px;'>{title.get('text', '')}</h2>", unsafe_allow_html=True)
    if "subtext" in title and title["subtext"]:
        st.markdown(f"<h3 style='text-align:center; font-size:14px; color:#777;'>{title['subtext']}</h3>",
                    unsafe_allow_html=True)

    # Grid erstellen
    if not height:
        # Standardhöhe basierend auf Anzahl der Zeilen
        height = 300 * rows

    # Erstelle Grid mit entsprechenden Spalten
    for i in range(0, len(charts), cols):
        row_charts = charts[i:i + cols]
        columns = st.columns(cols)

        for j, chart in enumerate(row_charts):
            with columns[j]:
                # Individuelles Chart erstellen
                st_echarts(
                    options=chart,
                    height=f"{int(height / rows)}px",
                    key=f"grid_chart_{i}_{j}"
                )

    return


# Verbesserte Funktion zum Anzeigen von Ladestatus
def show_loading_spinner(text="Wird geladen..."):
    """
    Zeigt einen verbesserten Ladestatus an.
    Gibt ein Placeholder-Objekt zurück, das später geleert werden kann.
    """
    placeholder = st.empty()
    with placeholder.container():
        st.markdown(f"""
        <div class="loading-container">
            <div class="loading-spinner"></div>
            <div class="loading-text">{text}</div>
        </div>
        """, unsafe_allow_html=True)
    return placeholder


# Verbesserte Funktion zum Anzeigen von Erfolgsmeldungen
def show_success_message(text="Erfolgreich geladen!", icon="✅"):
    """
    Zeigt eine schön formatierte Erfolgsmeldung an.
    """
    st.markdown(f"""
    <div class="success-box">
        <p><strong>{icon} {text}</strong></p>
    </div>
    """, unsafe_allow_html=True)


# Verbesserte Funktion zum Anzeigen von Infomeldungen
def show_info_message(text, icon="ℹ️"):
    """
    Zeigt eine schön formatierte Infomeldung an.
    """
    st.markdown(f"""
    <div class="info-box">
        <p><strong>{icon} {text}</strong></p>
    </div>
    """, unsafe_allow_html=True)


# Verbesserte Funktion zum Anzeigen von Warnmeldungen
def show_warning_message(text, icon="⚠️"):
    """
    Zeigt eine schön formatierte Warnmeldung an.
    """
    st.markdown(f"""
    <div class="warning-box">
        <p><strong>{icon} {text}</strong></p>
    </div>
    """, unsafe_allow_html=True)


# Funktion zum Erstellen von Überschriften mit modernem Styling
def create_header(title, subtitle=None, icon=None):
    """
    Erstellt eine modern gestylte Überschrift.
    """
    icon_html = f'<span class="header-icon">{icon}</span> ' if icon else ''
    subtitle_html = f'<div class="header-subtitle">{subtitle}</div>' if subtitle else ''

    st.markdown(f"""
    <div class="section-header-container">
        <div class="section-header-title">
            {icon_html}{title}
        </div>
        {subtitle_html}
    </div>
    """, unsafe_allow_html=True)


# Verbesserte Erstellung von Karten-Komponenten
def create_card(title, content, footer=None):
    """
    Erstellt eine modern gestylte Karten-Komponente.
    """
    footer_html = f'<div class="card-footer">{footer}</div>' if footer else ''

    st.markdown(f"""
    <div class="card-container">
        <div class="card-header">{title}</div>
        <div class="card-content">
            {content}
        </div>
        {footer_html}
    </div>
    """, unsafe_allow_html=True)


# Funktion für die Erklärung der Visualisierungen (für Verteilungsanalysen)
def get_visualization_explanation(viz_type):
    """
    Gibt eine Erklärung für den ausgewählten Visualisierungstyp zurück.
    """
    explanations = {
        "Einfluss-Histogramm (alle Testinstanzen)": """
        Diese Visualisierung zeigt die Verteilung der Einflusswerte über alle Testinstanzen hinweg.
        Ein hoher Wert bedeutet, dass das Training einen starken positiven Einfluss auf die Vorhersagegenauigkeit hat.
        """,

        "Label-Verteilung": """
        Diese Visualisierung zeigt die Verteilung der Labels im Datensatz.
        Sie gibt einen Überblick über die Klassenverteilung und hilft, Ungleichgewichte zu erkennen.
        """,

        "Label-Einfluss-Verteilung": """
        Diese Visualisierung zeigt die durchschnittlichen Einflusswerte für jedes Label.
        Sie hilft zu verstehen, welche Klassen am stärksten vom Training profitieren.
        """,

        "Durchschnittlicher Einfluss pro Test": """
        Diese Visualisierung zeigt den durchschnittlichen Einfluss für jede Testinstanz.
        Sie zeigt, welche Testinstanzen am meisten vom Training profitieren.
        """,

        "Durchschnittlicher Einfluss pro Training": """
        Diese Visualisierung zeigt den durchschnittlichen Einfluss jeder Trainingsinstanz über alle Testinstanzen.
        Sie hilft zu identifizieren, welche Trainingsbeispiele den größten allgemeinen Einfluss haben.
        """,

        "Einfluss-Histogramm für Test-Index": """
        Diese Visualisierung zeigt die Verteilung der Einflusswerte für eine spezifische Testinstanz.
        Sie zeigt, wie unterschiedliche Trainingsbeispiele die Vorhersage für diese Testinstanz beeinflussen.
        """,

        "Einfluss pro Label für Test-Index": """
        Diese Visualisierung zeigt die Einflusswerte nach Labels für eine spezifische Testinstanz.
        Sie hilft zu verstehen, welche Labelklassen den größten Einfluss auf die Testinstanz haben.
        """,

        "Relative Einflussverteilung für Test-Index": """
        Diese Visualisierung zeigt die relative Verteilung der Einflusswerte für eine spezifische Testinstanz.
        Die Darstellung als Dichte hilft, die Verteilung unabhängig von der absoluten Anzahl zu verstehen.
        """,

        "Durchschnittlicher Einfluss pro Label für Test-Index": """
        Diese Visualisierung zeigt den durchschnittlichen Einfluss jedes Labels auf eine spezifische Testinstanz.
        Sie hilft zu verstehen, welche Labelklassen den konsistentesten Einfluss haben.
        """,

        "Boxplot der Einflusswerte pro Label für Test-Index": """
        Diese Visualisierung zeigt die Verteilung der Einflusswerte für jedes Label für eine spezifische Testinstanz als Boxplot.
        Sie zeigt nicht nur den Durchschnitt, sondern auch die Streuung und Ausreißer.
        """,

        "Boxplot der durchschnittlichen Einflusswerte pro Label": """
        Diese Visualisierung zeigt die Verteilung der durchschnittlichen Einflusswerte für jedes Label als Boxplot.
        Sie gibt einen umfassenden Überblick über die Streuung der Einflusswerte nach Labelklassen.
        """,

        "Durchschnittlicher Einfluss mit Standardabweichung für Test-Index": """
        Diese Visualisierung zeigt den durchschnittlichen Einfluss mit Standardabweichung für eine spezifische Testinstanz.
        Die Fehlerbalken geben Aufschluss über die Variabilität des Einflusses.
        """
    }

    return explanations.get(viz_type, "Keine Erklärung verfügbar für diesen Visualisierungstyp.")


# ------------------ Sidebar ------------------
with st.sidebar:
    # Füge zunächst CSS für verbesserte Navigation hinzu
    st.markdown("""
    <style>
        div.stButton > button {
            width: 100%;
            text-align: left;
            padding: 10px 15px;
            margin: 4px 0;
            border-radius: 8px;
        }
        div.block-container {padding-top: 1rem;}
    </style>
    """, unsafe_allow_html=True)

    # Verbesserte Navigation am Anfang der Sidebar
    st.markdown('<div class="navigation-container">', unsafe_allow_html=True)
    st.markdown('<div class="nav-title">Navigation</div>', unsafe_allow_html=True)

    # Navigationsoptionen definieren
    nav_options = [
        {"icon": "📊", "text": "Baumstruktur", "value": "📊 Baumstruktur"},
        {"icon": "📈", "text": "Verteilungsanalysen", "value": "📈 Verteilungsanalysen"},
        {"icon": "🔍", "text": "Top-Bottom Analyse", "value": "🔍 Top-Bottom Analyse"},
        {"icon": "👕", "text": "Data Attribution nach Fashion-MNIST", "value": "👕 Data Attribution nach Fashion-MNIST"}
    ]

    # Initialisiere beide Session State Variablen, falls nicht vorhanden
    if 'page_selector' not in st.session_state:
        st.session_state['page_selector'] = nav_options[0]["value"]


    # Callback-Funktionen für jeden Button erstellen
    def create_page_callback(page_value):
        def callback():
            st.session_state['page_selector'] = page_value
            st.rerun()

        return callback


    # Buttons für jede Navigationsseite erstellen
    for opt in nav_options:
        is_active = st.session_state['page_selector'] == opt["value"]
        st.button(
            f"{opt['icon']} {opt['text']}",
            key=f"nav_btn_{opt['value']}",
            on_click=create_page_callback(opt["value"]),
            type="primary" if is_active else "secondary",
            use_container_width=True
        )

    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Den aktuellen Seitenzustand aus page_selector holen (für Kompatibilität)
    selected_page = st.session_state['page_selector']

    # Der Rest des Sidebar-Codes mit korrekter Einrückung
    experiment_folders = load_experiment_folders()

    # Falls ein vorheriger Ordner ausgewählt wurde, diesen beibehalten
    if 'selected_folder' not in st.session_state:
        st.session_state['selected_folder'] = experiment_folders[0]

    # Experiment-Dateien basierend auf dem ausgewählten Ordner laden
    experiment_files = load_experiment_files(st.session_state['selected_folder'])

    # Sicherstellen, dass ein gültiger Experiment-Index ausgewählt ist
    if 'selected_experiment_idx' not in st.session_state or st.session_state['selected_experiment_idx'] >= len(
            experiment_files):
        st.session_state['selected_experiment_idx'] = 0

    # Experiment-Pfad aus dem Session State holen
    selected_experiment_path = experiment_files[st.session_state['selected_experiment_idx']]

    # Standard-Layout für die gesamte App festlegen (entfernt die Auswahlmöglichkeit)
    st.session_state['layout_mode'] = 'wide'  # Verwende 'wide' als Standardwert
    st.session_state['is_narrow_mode'] = False  # Deaktiviere schmalen Modus

    # Experiment-Daten laden (wird von allen Seiten benötigt)
    x_train, y_train, x_test, y_test, indices = load_dataset()
    experiment_data = load_experiment(selected_experiment_path)
    tree = experiment_data.get('tree', experiment_data)  # Fallback auf die Daten selbst, wenn kein 'tree' Key

    # Spezifische Optionen basierend auf der ausgewählten Seite anzeigen
    if selected_page == "📊 Baumstruktur":
        st.markdown("---")
        with st.expander("📂 Experiment Auswahl"):
            # 1. Ordner-Auswahl
            selected_folder = st.selectbox(
                "Wähle einen Ordner",
                options=experiment_folders,
                index=experiment_folders.index(st.session_state['selected_folder']),
                key="folder_selector"
            )

            # Session-State für den ausgewählten Ordner aktualisieren
            if selected_folder != st.session_state['selected_folder']:
                st.session_state['selected_folder'] = selected_folder
                # Neu laden der Experiment-Dateien
                experiment_files = load_experiment_files(selected_folder)
                st.session_state['selected_experiment_idx'] = 0
                st.rerun()  # Seite neu laden, um aktualisierte Experiment-Dateien zu zeigen

            # 2. Experiment-Datei-Auswahl basierend auf dem ausgewählten Ordner
            display_names = [os.path.basename(f) for f in experiment_files]

            selected_experiment_idx = st.selectbox(
                "Wähle ein Experiment",
                options=range(len(experiment_files)),
                format_func=lambda x: display_names[x],
                index=st.session_state['selected_experiment_idx']
            )

            # Session-State für den ausgewählten Experiment-Index aktualisieren
            if selected_experiment_idx != st.session_state['selected_experiment_idx']:
                st.session_state['selected_experiment_idx'] = selected_experiment_idx
                # Neu laden des ausgewählten Experiment-Pfads
                selected_experiment_path = experiment_files[selected_experiment_idx]
                st.rerun()  # Seite neu laden, um aktualisiertes Experiment zu zeigen

            # Anzeigen des vollen Pfads als Info mit besserer Formatierung
            st.markdown(
                f"<div class='info-box'><p class='info-text'>Ausgewählt:<br/>{selected_experiment_path}</p></div>",
                unsafe_allow_html=True
            )

            # Datum des Experiments extrahieren, wenn möglich
            try:
                filename = os.path.basename(selected_experiment_path)
                date_str = filename.split('_')[-2] if '_' in filename else None
                if date_str and len(date_str) == 8:  # Format: YYYYMMDD
                    date_obj = datetime.strptime(date_str, "%Y%m%d")
                    st.markdown(f"Datum: {date_obj.strftime('%d.%m.%Y')}")
            except:
                pass  # Wenn Datumserkennung fehlschlägt, nichts anzeigen

        # Visualisierungstyp
        st.markdown("---")
        with st.expander("🎨 Visualisierung"):
            viz_options = ["interactive", "static"]
            viz_labels = ["Interaktiv (Plotly)", "Statisch (Matplotlib)"]

            selected_viz = st.radio(
                "Visualisierungstyp",
                options=viz_options,
                format_func=lambda x: viz_labels[viz_options.index(x)],
                index=viz_options.index(st.session_state.get('viz_type', 'interactive')),
                help="Interaktiv: Zoombare Grafik mit Tooltips, Statisch: Einfache Grafik"
            )

            # NEU: Verbesserte Checkbox-Beschreibungen für p-Wert-Anzeige
            show_p_value_boxes = st.checkbox(
                "p-Wert-Anmerkungen anzeigen",
                value=st.session_state.get('show_p_value_boxes', False),
                help="Zeigt p-Werte als kleine Anmerkungen auf signifikanten Kanten an (* p<0.05, ** p<0.01, *** p<0.001)"
            )

            highlight_edges_by_pvalue = st.checkbox(
                "Kanten nach Signifikanz hervorheben",
                value=st.session_state.get('highlight_edges_by_pvalue', True),
                help="Hebt Kanten basierend auf der Signifikanz des McNemar-Tests hervor (rot: signifikant, grau: nicht signifikant)"
            )

            # Session-States aktualisieren
            if highlight_edges_by_pvalue != st.session_state.get('highlight_edges_by_pvalue', True):
                st.session_state['highlight_edges_by_pvalue'] = highlight_edges_by_pvalue
                st.rerun()  # Seite neu laden, um Änderungen zu übernehmen

            if show_p_value_boxes != st.session_state.get('show_p_value_boxes', False):
                st.session_state['show_p_value_boxes'] = show_p_value_boxes
                st.rerun()  # Seite neu laden, um Änderungen zu übernehmen

        # Debug-Informationsanzeige wurde entfernt

        with st.expander("⚙️ SHAP-Einstellungen"):
            shap_method = st.radio(
                "Interaction SHAP Methode",
                ["Einfach", "Faith-SHAP (komplex)"],
                index=0,
                help="Einfach: Schnellere Berechnung, Faith-SHAP: Genauere Berechnung nach dem Paper"
            )

            # Neue Checkbox für die Einfärbung nach Interaction SHAP
            color_by_shap = st.checkbox(
                "Nach Interaction SHAP einfärben",
                value=st.session_state.get('color_by_shap', False),
                help="Wenn aktiviert, werden die Knoten nach dem Interaction SHAP-Wert eingefärbt statt nach der Sample Accuracy"
            )

            # Session-State aktualisieren
            st.session_state['shap_method'] = 'simple' if shap_method == "Einfach" else 'faith'

            # Neuen Session-State für die Einfärbung nach SHAP speichern
            if 'color_by_shap' not in st.session_state or st.session_state['color_by_shap'] != color_by_shap:
                st.session_state['color_by_shap'] = color_by_shap
                st.rerun()  # Seite neu laden, um Änderungen zu übernehmen

        # Test-Auswahl (falls vorhanden)
        st.markdown("---")
        with st.expander("🔍 Test-Auswahl"):
            # Sicherstellen, dass tree eine Liste ist und Elemente enthält
            if tree and isinstance(tree, list) and len(tree) > 0 and tree[0]:
                test_options = tree[0][0].test_idcs if hasattr(tree[0][0], 'test_idcs') else []
            else:
                test_options = []

            # Initialisierung der Session-State-Variablen für mehrere Test-Indices
            if 'selected_test_indices' not in st.session_state:
                st.session_state['selected_test_indices'] = []

            # Flag, ob bereits eine Auswahl getroffen wurde
            if 'has_selected_test' not in st.session_state:
                st.session_state['has_selected_test'] = False


            # Callback-Funktion für die Aktualisierung der Test-Indices
            def update_test_indices():
                # Setze das Flag, dass eine Auswahl getroffen wurde
                st.session_state['has_selected_test'] = True
                # Begrenze auf maximal 2 Test-Indices
                if len(st.session_state['test_indices_select']) > 2:
                    st.session_state['test_indices_select'] = st.session_state['test_indices_select'][:2]


            if test_options:
                # Multi-Select für Test-Indices
                selected_test_indices = st.multiselect(
                    "Wähle Test-Indices (maximal 2)",
                    options=test_options,
                    default=st.session_state.get('selected_test_indices', []),
                    on_change=update_test_indices,
                    key="test_indices_select",
                    help="Der erste Index bestimmt die Farbe, der zweite die Größe der Knoten. Bei einem Test-Index werden auch McNemar-Tests durchgeführt."
                )

                # Aktualisiere die ausgewählten Test-Indices im Session State
                st.session_state['selected_test_indices'] = selected_test_indices

                # Für Kompatibilität: ersten Index als Hauptindex setzen
                if selected_test_indices:
                    st.session_state['selected_test_idx'] = selected_test_indices[0]
                    selected_test_idx = selected_test_indices[0]  # Für Abwärtskompatibilität
                else:
                    st.session_state['selected_test_idx'] = None
                    selected_test_idx = None

                # Hinweis zur Farbzuordnung wird entfernt
                # (Der Text "Visualisierungszuordnung: Index 3485: Farbe + McNemar-Tests" erscheint nicht mehr)

                # Test-Bilder anzeigen, aber nur wenn bereits eine Auswahl getroffen wurde
                if st.session_state['has_selected_test'] and selected_test_indices:
                    st.markdown("### Ausgewählte Test-Bilder")
                    cols = st.columns(min(len(selected_test_indices), 2))

                    for i, test_idx in enumerate(selected_test_indices[:2]):  # Maximal 2 Bilder
                        with cols[i]:
                            try:
                                test_img_mini = x_test[test_idx].cpu().numpy().reshape(28, 28)
                                test_img_mini_rgb = convert_gray_to_rgb(test_img_mini)

                                # Bild anzeigen ohne jegliche Beschriftung
                                st.image(test_img_mini_rgb, width=60)

                                # Label anzeigen
                                try:
                                    test_label = extract_label(y_test[test_idx])
                                    st.markdown(f"**Label:** {test_label}")
                                except Exception as e:
                                    st.warning(f"Fehler beim Extrahieren des Labels: {str(e)}")
                            except Exception as e:
                                st.warning(f"Fehler beim Laden des Testbildes: {str(e)}")
                elif not selected_test_indices:
                    st.info("Wähle mindestens einen Test-Index aus, um die Visualisierung zu starten.")
            else:
                st.session_state['selected_test_indices'] = []
                selected_test_idx = None
                st.info("Keine Test-Optionen verfügbar.")

        # NEU: Trainingsindizes hervorheben
        st.markdown("---")
        with st.expander("🧩 Trainingsindizes hervorheben"):
            # Alle verfügbaren Trainingsindizes aus dem Baum extrahieren
            train_options = []
            try:
                if isinstance(tree, list) and len(tree) > 1 and tree[1]:
                    train_options = [node.active_train_idcs[0] for node in tree[1] if
                                     hasattr(node, 'active_train_idcs') and node.active_train_idcs]
                else:
                    train_set = set()
                    if isinstance(tree, list):
                        for level in tree:
                            for node in level:
                                if hasattr(node, 'active_train_idcs') and node.active_train_idcs:
                                    train_set.update(node.active_train_idcs)
                    train_options = sorted(list(train_set))
            except Exception as e:
                st.warning(f"Fehler beim Extrahieren der Trainings-IDs: {str(e)}")

            # Multiselect-Box für Trainingsindizes
            if train_options:
                # Sortieren und begrenzen für bessere Benutzererfahrung
                display_train_options = sorted(train_options)[:100] if len(train_options) > 100 else sorted(
                    train_options)

                # Multiselect-Element für Trainingsindizes
                selected_train_indices = st.multiselect(
                    "Wähle Trainingsindizes zum Hervorheben",
                    options=display_train_options,
                    default=[],
                    help="Wähle Trainingsindizes aus, um zugehörige Knoten im Baum hervorzuheben"
                )

                # Session-State für ausgewählte Trainingsindizes
                st.session_state['selected_train_indices'] = selected_train_indices

                # Button zum Zurücksetzen der Auswahl
                if selected_train_indices and st.button("Auswahl zurücksetzen"):
                    st.session_state['selected_train_indices'] = []
                    st.rerun()

                # Info-Text anzeigen, wenn viele Trainingsindizes verfügbar sind
                if len(train_options) > 100:
                    st.info(f"Es werden nur die ersten 100 von {len(train_options)} Trainingsindizes angezeigt.")

                # Info-Box mit ausgewählten Indizes anzeigen
                if selected_train_indices:
                    st.markdown(
                        f"""
                        <div class='highlight-train-box'>
                            <strong>Ausgewählte Indizes:</strong> {', '.join(map(str, selected_train_indices))}
                            <br><small>Diese Indizes werden im Baum schwarz hervorgehoben.</small>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            else:
                st.info("Keine Trainingsindizes verfügbar.")
                selected_train_indices = []
                st.session_state['selected_train_indices'] = []

        # Trainingsbilder anzeigen, die dem ausgewählten Test-Index zugeordnet sind
        if 'selected_test_idx' in st.session_state and st.session_state['selected_test_idx'] is not None and tree:
            selected_test_idx = st.session_state['selected_test_idx']
            # Finde alle Trainings-Indizes, die mit diesem Test-Index verbunden sind
            related_train_indices = set()
            try:
                for level in tree:
                    for node in level:
                        if hasattr(node, 'test_idcs') and node.test_idcs and selected_test_idx in node.test_idcs:
                            if hasattr(node, 'active_train_idcs') and node.active_train_idcs:
                                related_train_indices.update(node.active_train_idcs)

                related_train_indices = sorted(list(related_train_indices))

                # Trainingsbilder anzeigen, die dem ausgewählten Test-Index zugeordnet sind
                if related_train_indices:
                    st.markdown("---")
                    st.markdown("### Zugehörige Trainingsbilder")

                    # Begrenze Anzahl der angezeigten Bilder
                    max_sidebar_train = min(12, len(related_train_indices))

                    # Für jede Dreiergruppe von Bildern
                    for i in range(0, max_sidebar_train, 3):
                        # Erstelle drei Spalten
                        cols = st.columns(3)

                        # Füge Bilder in jede Spalte ein
                        for j in range(3):
                            idx = i + j
                            if idx < max_sidebar_train:
                                train_idx = related_train_indices[idx]
                                try:
                                    train_img = x_train[train_idx].cpu().numpy().reshape(28, 28)
                                    train_img_rgb = convert_gray_to_rgb(train_img)
                                    train_label = extract_label(y_train[train_idx])

                                    with cols[j]:
                                        st.image(
                                            train_img_rgb,
                                            width=60,  # Breite anpassen
                                            caption=f"{train_idx}|L:{train_label}"
                                        )
                                except Exception as e:
                                    with cols[j]:
                                        st.warning(f"Fehler beim Laden des Trainingsbildes {train_idx}: {str(e)}")

                    # Hinweis anzeigen, wenn es weitere Bilder gibt
                    if len(related_train_indices) > max_sidebar_train:
                        remaining = len(related_train_indices) - max_sidebar_train
                        st.markdown(f"*...und {remaining} weitere Trainingsbilder*")
                else:
                    st.info("Keine zugehörigen Trainingsbilder gefunden.")
            except Exception as e:
                st.warning(f"Fehler beim Laden der zugehörigen Trainingsbilder: {str(e)}")

    elif selected_page == "📈 Verteilungsanalysen":
        # Engine für Visualisierungen
        st.markdown("---")
        with st.expander("🛠️ Visualisierungs-Engine"):
            engine_options = ["plotly", "echarts"]
            engine_labels = ["Plotly", "ECharts"]

            selected_engine = st.radio(
                "Engine für Verteilungsanalysen",
                options=engine_options,
                format_func=lambda x: engine_labels[engine_options.index(x)],
                index=engine_options.index(st.session_state.get('viz_engine', 'plotly')),
                help="Plotly: Bisherige Visualisierungen, ECharts: Neue interaktive Visualisierungen"
            )

            if selected_engine != st.session_state.get('viz_engine', 'plotly'):
                st.session_state['viz_engine'] = selected_engine
                st.rerun()  # Seite neu laden, um Änderungen zu übernehmen

    elif selected_page == "🔍 Top-Bottom Analyse":
        # Hier keine speziellen Sidebar-Optionen, nur die generischen Anzeigeoptionen werden angezeigt
        pass

# ENDE DES SIDEBAR-BLOCKS - WICHTIG: ALLES NACH DIESER ZEILE IST AUSSERHALB DER SIDEBAR

# Extrahiere Trainings-IDs aus Level 1 oder als Fallback alle
train_options = []
try:
    if isinstance(tree, list) and len(tree) > 1 and tree[1]:
        train_options = [node.active_train_idcs[0] for node in tree[1] if
                         hasattr(node, 'active_train_idcs') and node.active_train_idcs]
    else:
        train_set = set()
        if isinstance(tree, list):
            for level in tree:
                for node in level:
                    if hasattr(node, 'active_train_idcs') and node.active_train_idcs:
                        train_set.update(node.active_train_idcs)
        train_options = sorted(list(train_set))
except Exception as e:
    st.warning(f"Fehler beim Extrahieren der Trainings-IDs: {str(e)}")

# Responsive Einstellungen basierend auf Bildschirmgröße
resp_settings = get_responsive_settings()

# Ausgewählte Seite aus dem Session State abrufen
selected_page = st.session_state['page_selector']

# Inhalte basierend auf ausgewählter Seite anzeigen
if selected_page == "📊 Baumstruktur":
    # ------------------ Baumvisualisierung ------------------
    st.markdown("---")
    create_header(title="Baum-Visualisierung", icon="🌳")
    # Fortschritt-Info anzeigen mit verbessertem Styling
    progress_info = show_loading_spinner("Visualisierung wird geladen...")

    # Je nach Auswahl entweder interaktiven oder statischen Graph anzeigen
    viz_type = st.session_state.get('viz_type', 'interactive')

    try:
        if viz_type == 'interactive':
            # Ausgewählte Trainingsindizes aus dem Session-State holen
            highlight_train_indices = st.session_state.get('selected_train_indices', [])

            # Info-Box für das Test-Bild im Root-Knoten anzeigen
            if 'selected_test_idx' in st.session_state and st.session_state['selected_test_idx'] is not None:
                selected_test_idx = st.session_state['selected_test_idx']
                show_info_message(
                    f"Das Test-Bild (Index: {selected_test_idx}) wird im Root-Knoten angezeigt. Zoomen Sie ggf. näher heran, um es deutlicher zu sehen."
                )

                    # Interaktiver Graph mittels Plotly, jetzt mit Test-Bildern und dualer Visualisierung
            fig = plot_tree_with_plotly_tree(
                tree,
                selected_test_indices=st.session_state.get('selected_test_indices', []),
                highlight_train_indices=highlight_train_indices,  # Trainingsindizes übergeben
                x_test=x_test,  # Test-Daten übergeben für Root-Knoten-Bild
                x_train=x_train,  # Trainingsdaten für die Knoten
                y_train=y_train  # Labels für die Anzeige
            )

            # Zeige die Plotly-Figur innerhalb einer Karte an
            st.markdown('<div class="plotly-container">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True, config={
                'displayModeBar': True,
                'scrollZoom': True,
                'responsive': True
            })
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            # Statischer Graph mittels Matplotlib
            plt.rcParams.update({
                'font.size': 10,
                'axes.labelsize': 12,
                'axes.titlesize': 14
                # Dark Mode-spezifische Einstellungen entfernt
            })

            fig = plot_tree_with_networkx(
                tree= tree,
                selected_test_idx=st.session_state.get('selected_test_idx'),
                plot=False
            )

            if resp_settings['layout_mode'] == 'vertical':
                fig.set_size_inches(10, 8)
            else:
                fig.set_size_inches(18, 12)

            st.pyplot(fig)
    except Exception as e:
        st.error(f"Fehler beim Erstellen des Graphen: {str(e)}")
        st.exception(e)  # Details für Entwickler anzeigen

    # Fortschrittsinfo ausblenden und Erfolgsmeldung anzeigen
    progress_info.empty()
    show_success_message("Visualisierung erfolgreich geladen!")

    st.markdown("### Legende und Erklärungen", unsafe_allow_html=True)

    # 1. Knotenbezeichnungen
    with st.expander("📌 Knotenbezeichnungen und Notation"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Knotenbezeichnungen</div>', unsafe_allow_html=True)

        st.markdown("""
            **Knotenbezeichnungen:**
            - **T123**: Train-Index 123
            - **T123+5**: Train-Index 123 plus 5 weitere Indizes
            - **S1:0.87**: Sample Accuracy für den ersten Test-Index 0.87 (87%)
            - **S2:0.85**: Sample Accuracy für den zweiten Test-Index 0.85 (85%)
            - **O:0.92**: Overall Accuracy 0.92 (92%)
            - **I:0.15**: Interaction SHAP 0.15
        """)

        st.markdown("""
            **Beispiele:**
            - T45 = Knoten mit nur Train-Index 45
            - T45,67 = Knoten mit Train-Indizes 45 und 67
            - T100+3 = Knoten mit Train-Index 100 und 3 weiteren Indizes
            - S1:0.95 = Sample Accuracy von 95% für den ersten Test-Index
            - I:0.21 = Interaction SHAP Wert von 0.21
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    # 2. Farbkodierung
    with st.expander("🎨 Farbkodierung und visuelle Elemente"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Farbkodierung und visuelle Elemente</div>', unsafe_allow_html=True)

        # Prüfen, ob nach SHAP oder Sample Accuracy eingefärbt wird
        if st.session_state.get('color_by_shap', False):
            st.markdown("""
                **Knoten-Einfärbung (nach Interaction SHAP):**
                - **Blau**: Positive Interaction SHAP-Werte (synergetische Interaktionen)
                - **Weiß**: Neutrale Interaction SHAP-Werte (nahe Null)
                - **Rot**: Negative Interaction SHAP-Werte (antagonistische Interaktionen)
            """)
        else:
            st.markdown("""
                **Knoten-Einfärbung (nach Sample Accuracy):**
                - **Dunkelblau bis Hellblau**: Hohe bis niedrige Sample Accuracy (blauer = besser)
            """)

        st.markdown("""
            **Kanten-Darstellung:**
            - **Rote Kanten**: Signifikante Unterschiede im McNemar-Test
            - **Dunkelrot, durchgezogen**: Hochsignifikant (p < 0.001) ***
            - **Mittelrot, gestrichelt**: Sehr signifikant (p < 0.01) **
            - **Hellrot, durchgezogen**: Signifikant (p < 0.05) *
            - **Grau, dünn**: Nicht signifikant (p ≥ 0.05)
            - **Kantendicke**: Dicker = signifikanter
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    # 3. Der McNemar-Test - verbesserte präsentationstaugliche Erklärung mit mathematischer Berechnung
    with st.expander("📊 Der McNemar-Test"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Der McNemar-Test im Kontext der Baumanalyse</div>',
                    unsafe_allow_html=True)

        st.markdown("""
            ### Was zeigt der McNemar-Test in unserer Visualisierung?

            Der McNemar-Test vergleicht die Leistung von **benachbarten Knoten im Baum** und prüft, ob das **Hinzufügen eines Trainingsbeispiels** 
            einen statistisch signifikanten Einfluss auf die Modellgenauigkeit hat. Die Kanten zwischen den Knoten visualisieren diese Veränderung:

            - **Rote Kanten** zeigen statistisch signifikante Veränderungen
            - **Graue Kanten** zeigen nicht-signifikante Veränderungen
        """)

        st.markdown("### Die McNemar-Kontingenztabelle verstehen:")
        st.latex(
            r"\begin{array}{|c|c|c|} \hline & \text{Knoten 2 richtig} & \text{Knoten 2 falsch} \\ \hline \text{Knoten 1 richtig} & a & b \\ \hline \text{Knoten 1 falsch} & c & d \\ \hline \end{array}")

        st.markdown("""
            Diese Tabelle zählt, wie die beiden Knoten bei Vorhersagen auf Testdaten abschneiden:
            - **a**: Beide Knoten richtig → Beide Knoten stimmen überein (nicht entscheidend für die Teststatistik)
            - **b**: Knoten 1 richtig, Knoten 2 falsch → Verschlechterung durch Hinzufügen des Trainingsbeispiels
            - **c**: Knoten 1 falsch, Knoten 2 richtig → Verbesserung durch Hinzufügen des Trainingsbeispiels
            - **d**: Beide Knoten falsch → Beide Knoten stimmen überein (nicht entscheidend für die Teststatistik)

            **Wichtig für die Präsentation:** Der McNemar-Test betrachtet nur die diskordanten Paare (b und c), also die Fälle, 
            in denen sich die Knoten unterscheiden. Die Werte werden beim Hovern über die Kante als "McNemar-Tabelle: b:c" angezeigt.
        """)

        st.markdown("### Mathematische Berechnung des McNemar-Tests:")
        st.markdown("""
            Die Berechnung des McNemar-Tests erfolgt in zwei Schritten:
        """)

        st.markdown("**1. Teststatistik mit Kontinuitätskorrektur:**")
        st.latex(r"\chi^2 = \frac{(|b - c| - 1)^2}{b + c}")

        st.markdown("""
            Hierbei ist:
            - |b - c| der absolute Unterschied zwischen den diskordanten Paaren
            - Die Subtraktion von 1 ist die Kontinuitätskorrektur nach Yates (verhindert Überschätzung der Signifikanz)
            - Die Division durch (b + c) normalisiert den Unterschied relativ zur Gesamtzahl der diskordanten Paare
        """)

        st.markdown("**2. Berechnung des p-Werts:**")
        st.latex(r"p\text{-Wert} = 1 - F_{\chi^2_1}(\chi^2)")
        st.markdown(
            "wobei F<sub>χ²<sub>1</sub></sub> die kumulative Verteilungsfunktion der Chi-Quadrat-Verteilung mit 1 Freiheitsgrad ist",
            unsafe_allow_html=True)

        st.markdown("""
            **Erklärung für die Präsentation:** 
            - Der p-Wert gibt die Wahrscheinlichkeit an, den beobachteten Unterschied zwischen b und c (oder einen extremeren) 
              zu sehen, wenn es in Wirklichkeit keinen Unterschied zwischen den Knoten gibt
            - Je kleiner der p-Wert, desto unwahrscheinlicher ist es, dass der Unterschied zufällig auftritt
        """)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Beispielinterpretation: 12:0")
            st.markdown("""
                Eine Kante mit "McNemar-Tabelle: 12:0" bedeutet:
                - 12 Testfälle, die im Elternknoten richtig klassifiziert wurden, werden nach Hinzufügen des Trainingsbeispiels falsch klassifiziert
                - 0 Testfälle, die im Elternknoten falsch klassifiziert wurden, werden nach Hinzufügen des Trainingsbeispiels richtig klassifiziert

                **Berechnung:**
                χ² = ((|12-0|-1)²)/(12+0) = 11²/12 = 10.08

                **→ Sehr signifikantes Ergebnis (p < 0.01) mit eindeutig negativem Einfluss**
            """)

        with col2:
            st.markdown("### Beispielinterpretation: 1:8")
            st.markdown("""
                Eine Kante mit "McNemar-Tabelle: 1:8" bedeutet:
                - 1 Testfall, der im Elternknoten richtig klassifiziert wurde, wird nach Hinzufügen des Trainingsbeispiels falsch klassifiziert
                - 8 Testfälle, die im Elternknoten falsch klassifiziert wurden, werden nach Hinzufügen des Trainingsbeispiels richtig klassifiziert

                **Berechnung:**
                χ² = ((|1-8|-1)²)/(1+8) = 6²/9 = 4.0

                **→ Signifikantes Ergebnis (p < 0.05) mit positivem Einfluss**
            """)

        st.markdown("### Visuelle Darstellung der Ergebnisse:")
        st.markdown("""
            Die statistische Signifikanz wird in der Visualisierung durch folgende Elemente dargestellt:

            | Signifikanzniveau | p-Wert | Wissenschaftliche Notation | Kantenfarbe | Kantenstil | Bedeutung |
            |-------------------|--------|----------------------------|-------------|------------|-----------|
            | Hochsignifikant | p < 0.001 | *** | Dunkelrot | Durchgezogen | Sehr starker Unterschied zwischen Knoten |
            | Sehr signifikant | p < 0.01 | ** | Mittelrot | Gestrichelt | Starker Unterschied zwischen Knoten |
            | Signifikant | p < 0.05 | * | Hellrot | Durchgezogen | Bedeutsamer Unterschied zwischen Knoten |
            | Nicht signifikant | p ≥ 0.05 | - | Grau | Durchgezogen | Kein bedeutsamer Unterschied zwischen Knoten |

            **Tipp für die Präsentation:** Hover mit der Maus über die Mitte einer Kante, um die genauen Werte des McNemar-Tests zu sehen.
        """)

        st.markdown("""
            ### Praktische Interpretation für die Analyse:

            - **Rote Kanten mit p < 0.05:** Hier hat das Hinzufügen des Trainingsbeispiels einen statistisch bedeutsamen Einfluss
            - Bei **b > c** (mehr Verschlechterungen als Verbesserungen): negativer Einfluss des Trainingsbeispiels
            - Bei **c > b** (mehr Verbesserungen als Verschlechterungen): positiver Einfluss des Trainingsbeispiels
            - **Je kleiner der p-Wert**, desto sicherer können wir sein, dass der beobachtete Unterschied nicht zufällig ist
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    # 4. Kombinierte SHAP-Methoden
    with st.expander("📐 Interaction SHAP-Methoden"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Interaction SHAP-Methoden</div>', unsafe_allow_html=True)

        # Einfache Methode
        st.markdown("### Einfache Methode")
        st.markdown("""
            Die einfache Methode zur Berechnung von Interaction SHAP-Werten ist ein effizienter Ansatz für große Baumstrukturen:

            - Schnelle Berechnung basierend auf Differenz zwischen tatsächlicher und erwarteter Accuracy
            - Berechnet die Stärke der Interaktion zwischen verschiedenen Trainingsbeispielen
        """)
        st.latex(r"I_{SHAP}(S) = ACC_{tatsächlich}(S) - ACC_{erwartet}(S)")
        st.markdown("wobei ACC_erwartet der Durchschnitt der einzelnen Beiträge ist:")
        st.latex(r"ACC_{erwartet}(S) = \frac{\sum_{i \in S} ACC(i)}{|S|}")
        st.markdown("""
            - Effizient für große Baumstrukturen und Echtzeit-Berechnungen
            - Normalisierung auf den Bereich [-1, 1]
            - Positive Werte zeigen synergetische Interaktionen (Trainingsbeispiele arbeiten gut zusammen)
            - Negative Werte zeigen antagonistische Interaktionen (Trainingsbeispiele behindern sich gegenseitig)
        """)

        st.markdown("---")

        # Faith-SHAP Methode
        st.markdown("### Faith-SHAP (komplexe Methode)")
        st.markdown("""
            **Faith-SHAP** ist eine komplexere, aber mathematisch präzisere Methode:
            - Basiert auf dem Paper "Faith-SHAP: The Faithful Shapley Interaction Index"
            - Verwendet zwei Hauptkomponenten:
        """)

        st.markdown("1. **Möbius-Transformation**:")
        st.latex(r"a(v,S) = \sum_{T \subseteq S} (-1)^{|S|-|T|} \times v(T)")
        st.markdown("wobei v(T) die Accuracy für die Teilmenge T ist")

        st.markdown("2. **Diskrete Ableitungen**:")
        st.latex(r"\Delta_S v(T) = \sum_{L \subseteq S} (-1)^{|S|-|L|} \times v(T \cup L)")

        st.markdown("Die Faith-SHAP Formel selbst hat zwei Varianten:")
        st.markdown("- Für niedrigere Ordnungen (|S| < ℓ):")
        st.latex(
            r"EF\text{-}Shap_S(v) = a(v,S) + (-1)^{|S|} \times \frac{|S|}{(\ell+|S|-|S|)} \times \sum \text{ Koeffizienten}")

        st.markdown("- Für höchste Ordnung (|S| = ℓ):")
        st.latex(r"EF\text{-}Shap_S(v) = \frac{(2\ell-1)!}{((\ell-1)!)^2} \times \sum \text{ Gewichtete Ableitungen}")

        st.markdown("""
            **Vorteile:**
            - Mathematisch präziser, aber rechenintensiver
            - Berücksichtigt komplexe Interaktionen zwischen Features
            - Liefert konsistentere Werte für Interaktionen höherer Ordnung
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    # 6. Interaktion mit der Visualisierung
    with st.expander("🖱️ Interaktion mit der Visualisierung"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Interaktion mit der Visualisierung</div>', unsafe_allow_html=True)

        st.markdown("""
            **Grundlegende Navigation:**
            - **Ansicht verschieben**: Klicken und ziehen im Graphen
            - **Zoomen**: Mausrad drehen oder Pinch-Geste auf Touchpad/Touchscreen
            - **Reset**: Doppelklick für Reset der Ansicht

            **Spezifische Interaktionen:**
            - **Trainingsindizes hervorheben**: Wählen Sie Trainingsindizes in der Sidebar aus
            - **Hervorhebung zurücksetzen**: Nutzen Sie den "Auswahl zurücksetzen" Button in der Sidebar
            - **McNemar-Test-Details**: Bewegen Sie den Mauszeiger über die Mitte einer Kante
            - **Knotendetails**: Bewegen Sie den Mauszeiger über einen Knoten

            **Anpassungsoptionen:**
            - **Interaction SHAP Methode ändern**: Wählen Sie die Methode in der Sidebar
            - **p-Wert-Infoboxen anzeigen**: Aktivieren Sie die Option in der Sidebar
            - **Kantenhervorhebung nach p-Wert**: Aktivieren/deaktivieren Sie die Option in der Sidebar
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    # Optional: Hinzufügen eines Abschnitts zur Erklärung des Gesamtkonzepts
    with st.expander("🔍 Konzeptüberblick & Forschungsfrage"):
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Konzeptüberblick & Forschungsfrage</div>', unsafe_allow_html=True)

        st.markdown("""
            **Forschungsfrage:**
            Diese Visualisierung unterstützt die Analyse, wie verschiedene Trainingsbeispiele einzeln und in Kombination 
            die Vorhersagegenauigkeit eines Modells für bestimmte Testbeispiele beeinflussen.

            **Kernkonzept:**
            - Der Baum zeigt, wie sich die Hinzunahme einzelner Trainingsbeispiele auf die Accuracy auswirkt
            - Die Interaktionsanalyse (SHAP) quantifiziert, wie stark Trainingsbeispiele zusammenwirken
            - Der McNemar-Test prüft die statistische Signifikanz der beobachteten Unterschiede

            **Anwendungsbeispiele:**
            - Identifikation besonders einflussreicher Trainingsbeispiele
            - Erkennung von Synergien zwischen Trainingsbeispielen
            - Verständnis der Modellentscheidungen für spezifische Testfälle
        """)
        st.markdown('</div>', unsafe_allow_html=True)

elif selected_page == "📈 Verteilungsanalysen":
    # Engine-Auswahl aus Session-State lesen
    selected_engine = st.session_state.get('viz_engine', 'plotly')

    # Lade die entsprechenden Daten
    if selected_engine == 'plotly':
        dist_obj, error_msg = load_distribution_data()
    else:  # echarts
        dist_obj, error_msg = load_echarts_distribution_data()

    # Überprüfe, ob es beim Laden Fehler gab
    if error_msg:
        st.error(f"Fehler beim Laden der Verteilungsdaten: {error_msg}")
    elif not dist_obj:
        st.error("Die Verteilungsdaten konnten nicht geladen werden.")
    else:
        # Hauptseite für Verteilungsanalysen
        create_header(
            title="Interaktive Verteilungsanalysen",
            icon="📈",
            subtitle="Analysen der Datenverteilungen und Einflusswerte"
        )

        # Info zur ausgewählten Engine anzeigen
        st.markdown(
            f'<div class="card-container"><div class="card-header">Visualisierungs-Engine</div><div class="card-content">Ausgewählte Engine: <strong>{selected_engine.capitalize()}</strong> <small>(Änderbar in der Sidebar)</small></div></div>',
            unsafe_allow_html=True
        )

        # Container für die Auswahl der Visualisierung
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Visualisierungsauswahl</div>', unsafe_allow_html=True)

        # Hauptauswahl für die Art der Visualisierung
        dist_type_options = [
            "Einfluss-Histogramm (alle Testinstanzen)",
            "Label-Verteilung",
            "Label-Einfluss-Verteilung",
            "Durchschnittlicher Einfluss pro Test",
            "Durchschnittlicher Einfluss pro Training",
            "Einfluss-Histogramm für Test-Index",
            "Einfluss pro Label für Test-Index",
            "Relative Einflussverteilung für Test-Index",
            "Durchschnittlicher Einfluss pro Label für Test-Index",
            "Boxplot der Einflusswerte pro Label für Test-Index",
            "Boxplot der durchschnittlichen Einflusswerte pro Label",
            "Durchschnittlicher Einfluss mit Standardabweichung für Test-Index"
        ]

        dist_type = st.selectbox(
            "Art der Verteilung auswählen",
            options=dist_type_options,
            index=0
        )

        # Parameter-Einstellungen
        col1, col2 = st.columns(2)

        with col1:
            bins = st.slider("Anzahl der Bins (für Histogramme)", 5, 100, 50)

        with col2:
            if "Test-Index" in dist_type:
                if test_options:
                    test_idx = st.selectbox(
                        "Test-Index für die Visualisierung",
                        options=test_options,
                        index=test_options.index(st.session_state.get('selected_test_idx')) if st.session_state.get(
                            'selected_test_idx') in test_options else 0
                    )
                else:
                    test_idx = None
                    st.warning("Keine Test-Indizes verfügbar")

        st.markdown('</div>', unsafe_allow_html=True)

        # Container für die Visualisierung anhand der gewählten Engine
        container_class = "plotly-container" if selected_engine == "plotly" else "echarts-container"
        st.markdown(f'<div class="{container_class}">', unsafe_allow_html=True)

        # Fortschritt-Info anzeigen mit verbessertem Styling
        progress_info = show_loading_spinner("Visualisierung wird geladen...")

        # Erzeuge und zeige die ausgewählte Visualisierung
        try:
            # Plotly-Variante
            if selected_engine == 'plotly':
                if dist_type == "Einfluss-Histogramm (alle Testinstanzen)":
                    fig = dist_obj.plot_all_influences_histogram(bins=bins)
                elif dist_type == "Label-Verteilung":
                    fig = dist_obj.plot_label_distribution(bins=bins)
                elif dist_type == "Label-Einfluss-Verteilung":
                    fig = dist_obj.plot_label_influence_distribution(bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Test":
                    fig = dist_obj.plot_average_influence_per_test(bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Training":
                    fig = dist_obj.plot_average_influence_per_train(bins=bins)
                elif dist_type == "Einfluss-Histogramm für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_influence_histogram(test_idx, bins=bins)
                elif dist_type == "Einfluss pro Label für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_influence_by_label_for_test(test_idx, bins=bins)
                elif dist_type == "Relative Einflussverteilung für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_influence_histogram_density(test_idx, bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Label für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_average_influence_per_label(test_idx)
                elif dist_type == "Boxplot der Einflusswerte pro Label für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_influence_boxplot_by_label(test_idx)
                elif dist_type == "Boxplot der durchschnittlichen Einflusswerte pro Label":
                    fig = dist_obj.plot_overall_influence_boxplot()
                elif dist_type == "Durchschnittlicher Einfluss mit Standardabweichung für Test-Index" and test_idx is not None:
                    fig = dist_obj.plot_avg_influence_with_std(test_idx)
                else:
                    if "Test-Index" in dist_type and test_idx is None:
                        st.error("Bitte wähle einen Test-Index aus.")
                    else:
                        st.error("Unbekannter Visualisierungstyp oder fehlende Parameter.")

                # Überprüfe, ob ein Fehler zurückgegeben wurde
                if isinstance(fig, dict) and "error" in fig:
                    st.error(fig["error"])
                else:
                    # Zeige die Plotly-Figur
                    st.plotly_chart(fig, use_container_width=True, config={
                        'displayModeBar': True,
                        'scrollZoom': True,
                        'responsive': True
                    })

            # ECharts-Variante
            else:
                # Funktionsname entsprechend des Visualisierungstyps generieren
                # Bei ECharts haben alle Methoden den gleichen Namen, nur ohne den _echarts-Suffix
                method_name = dist_type.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-",
                                                                                                            "_")

                # Methode aufrufen - in ECharts nennen wir alle Methoden gleich, ohne spezielles Suffix
                if dist_type == "Einfluss-Histogramm (alle Testinstanzen)":
                    option = dist_obj.plot_all_influences_histogram(bins=bins)
                elif dist_type == "Label-Verteilung":
                    option = dist_obj.plot_label_distribution(bins=bins)
                elif dist_type == "Label-Einfluss-Verteilung":
                    option = dist_obj.plot_label_influence_distribution(bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Test":
                    option = dist_obj.plot_average_influence_per_test(bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Training":
                    option = dist_obj.plot_average_influence_per_train(bins=bins)
                elif dist_type == "Einfluss-Histogramm für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_influence_histogram(test_idx, bins=bins)
                elif dist_type == "Einfluss pro Label für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_influence_by_label_for_test(test_idx, bins=bins)
                elif dist_type == "Relative Einflussverteilung für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_influence_histogram_density(test_idx, bins=bins)
                elif dist_type == "Durchschnittlicher Einfluss pro Label für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_average_influence_per_label(test_idx)
                elif dist_type == "Boxplot der Einflusswerte pro Label für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_influence_boxplot_by_label(test_idx)
                elif dist_type == "Boxplot der durchschnittlichen Einflusswerte pro Label":
                    option = dist_obj.plot_overall_influence_boxplot()
                elif dist_type == "Durchschnittlicher Einfluss mit Standardabweichung für Test-Index" and test_idx is not None:
                    option = dist_obj.plot_avg_influence_with_std(test_idx)
                else:
                    if "Test-Index" in dist_type and test_idx is None:
                        st.error("Bitte wähle einen Test-Index aus.")
                    else:
                        st.error("Unbekannter Visualisierungstyp oder fehlende Parameter.")
                    option = None

                # Überprüfe, ob ein Fehler zurückgegeben wurde
                if isinstance(option, dict) and "error" in option:
                    st.error(option["error"])
                elif option:
                    # Prüfe, ob es sich um ein Grid-Layout handelt
                    if "charts" in option and isinstance(option["charts"], list):
                        # Multi-Chart-Layout mit unserer Grid-Funktion rendern
                        rows = option.get("rows", 3)
                        cols = option.get("cols", 3)
                        render_echarts_grid(option, rows, cols, height=800)
                    else:
                        # Einzelnes Chart mit st_echarts rendern
                        st_echarts(
                            options=option,
                            height="600px",
                            key=f"echarts_{method_name}"
                        )

            # Leere die Fortschrittsinfo
            progress_info.empty()

            # Erfolgshinweis
            show_success_message("Visualisierung erfolgreich erstellt!")

        except Exception as e:
            st.error(f"Fehler bei der Erstellung der Visualisierung: {str(e)}")
            import traceback

            st.exception(e)

        st.markdown('</div>', unsafe_allow_html=True)

        # Erklärungstexte für die verschiedenen Visualisierungen
        with st.expander("Erklärung der Visualisierung"):
            create_card(
                title="Erklärung: " + dist_type,
                content=get_visualization_explanation(dist_type)
            )

        # Vergleich zwischen Plotly und ECharts
        with st.expander("Vergleich: Plotly vs. ECharts"):
            st.markdown("""
                ### Vergleich der Visualisierungs-Engines

                **Plotly:**
                - Breite Palette an Diagrammtypen und Anpassungsoptionen
                - Vertraute Bedienung und Funktionalität
                - Umfangreiche Dokumentation und Community-Support
                - Bewährte Lösung in der Data-Science-Community

                **ECharts:**
                - Hochperformante Visualisierungen, auch bei großen Datenmengen
                - Eleganteres Design und modernere Ästhetik
                - Sanftere Animationen und Übergänge
                - Bessere Interaktivität und responsive Bedienung
                - Erweiterte Tooltips und Informationsanzeige

                Beide Engines haben ihre Stärken! Du kannst zwischen beiden in der Sidebar wechseln, um die beste Visualisierung für deine Anforderungen zu finden.
                """)

        # Footer
        st.markdown("---")
        st.markdown(
            f"""
                <p style="text-align: center; color: #888; font-size: 0.8rem;">
                Verteilungsanalysen | Erstellt mit {selected_engine.capitalize()} und Streamlit
                </p>
                """,
            unsafe_allow_html=True
        )

elif selected_page == "🔍 Top-Bottom Analyse":
    # Lade die Top-Bottom-Analyse-Klasse
    from top_bottom_analysis import TopBottomAnalysis

    # Hauptseite für Top-Bottom Analyse
    create_header(
        title="Top-Bottom Einflusswert-Analyse",
        icon="🔍",
        subtitle="Analyse der einflussreichsten Trainings- und Testinstanzen"
    )

elif selected_page == "👕 Data Attribution nach Fashion-MNIST":
    st.markdown("---")
    # Rufe die Hauptfunktion für die FashionMNIST-Attributionsanalyse auf
    display_fashion_mnist_attribution()

    # Lade die Top-Bottom Analyse-Daten
    @st.cache_data
    def load_top_bottom_analysis():
        try:
            reduced_data_csv = "data/reduced_dataset_10000.csv"
            attribution_csv = "data_attribution_results/experiment_results_7000_neu_v2_matrix.csv"

            # Überprüfe, ob die Dateien existieren
            if not os.path.exists(reduced_data_csv):
                return None, f"Datei nicht gefunden: {reduced_data_csv}"
            if not os.path.exists(attribution_csv):
                return None, f"Datei nicht gefunden: {attribution_csv}"

            # Erstelle und gib das Objekt zurück
            top_bottom = TopBottomAnalysis(attribution_csv, reduced_data_csv)
            return top_bottom, None
        except Exception as e:
            return None, str(e)


    # Lade Analysedaten
    top_bottom_obj, error_msg = load_top_bottom_analysis()

    if error_msg:
        st.error(f"Fehler beim Laden der Top-Bottom Analysedaten: {error_msg}")
    elif not top_bottom_obj:
        st.error("Die Top-Bottom Analysedaten konnten nicht geladen werden.")
    else:
        # Kartenstil-Container für die Auswahl der anzuzeigenden Daten
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Analyseauswahl</div>', unsafe_allow_html=True)

        analysis_type_options = [
            "Umfassende Übersicht",
            "Top Testinstanzen (höchster Einfluss)",
            "Top Testinstanzen (niedrigster Einfluss)",
            "Top Trainingsinstanzen (höchster Einfluss)",
            "Top Trainingsinstanzen (niedrigster Einfluss)",
            "Top Trainingsinstanzen (durchschnittlicher Einfluss)",
            "Detaillierte Top-Training Analyse"
        ]

        analysis_type = st.selectbox(
            "Auswahl der Analyse",
            options=analysis_type_options,
            index=0
        )

        # Parameter-Einstellungen
        col1, col2 = st.columns(2)

        with col1:
            limit = st.slider("Anzahl anzuzeigender Einträge", 5, 20, 10, 5)

        with col2:
            st.markdown("<br>", unsafe_allow_html=True)  # Vertikaler Abstand
            show_details = st.checkbox("Details anzeigen", value=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # Container für die Visualisierung
        st.markdown('<div class="echarts-container">', unsafe_allow_html=True)

        # Fortschritt-Info anzeigen
        progress_info = show_loading_spinner("Visualisierung wird geladen...")

        # Erzeuge und zeige die ausgewählte Visualisierung
        try:
            if analysis_type == "Umfassende Übersicht":
                option = top_bottom_obj.get_echarts_comprehensive_analysis()
                render_echarts_grid(option, option.get("rows", 3), option.get("cols", 2), height=900)

            elif analysis_type == "Top Testinstanzen (höchster Einfluss)":
                option = top_bottom_obj.get_echarts_top_test_max(limit)
                st_echarts(options=option, height="500px", key="echarts_top_test_max")

                # Detaillierte Daten anzeigen
                if show_details:
                    with st.expander("Detaillierte Daten", expanded=True):
                        data = top_bottom_obj.get_top_test_instances_max(limit)
                        st.dataframe(data)

            elif analysis_type == "Top Testinstanzen (niedrigster Einfluss)":
                option = top_bottom_obj.get_echarts_top_test_min(limit)
                st_echarts(options=option, height="500px", key="echarts_top_test_min")

                # Detaillierte Daten anzeigen
                if show_details:
                    with st.expander("Detaillierte Daten", expanded=True):
                        data = top_bottom_obj.get_top_test_instances_min(limit)
                        st.dataframe(data)

            elif analysis_type == "Top Trainingsinstanzen (höchster Einfluss)":
                option = top_bottom_obj.get_echarts_top_training_max(limit)
                st_echarts(options=option, height="500px", key="echarts_top_training_max")

                # Detaillierte Daten anzeigen
                if show_details:
                    with st.expander("Detaillierte Daten", expanded=True):
                        data = top_bottom_obj.get_top_training_instances_max(limit)
                        st.dataframe(data)

            elif analysis_type == "Top Trainingsinstanzen (niedrigster Einfluss)":
                option = top_bottom_obj.get_echarts_top_training_min(limit)
                st_echarts(options=option, height="500px", key="echarts_top_training_min")

                # Detaillierte Daten anzeigen
                if show_details:
                    with st.expander("Detaillierte Daten", expanded=True):
                        data = top_bottom_obj.get_top_training_instances_min(limit)
                        st.dataframe(data)

            elif analysis_type == "Top Trainingsinstanzen (durchschnittlicher Einfluss)":
                option = top_bottom_obj.get_echarts_top_training_avg(limit)
                st_echarts(options=option, height="500px", key="echarts_top_training_avg")

                # Detaillierte Daten anzeigen
                if show_details:
                    with st.expander("Detaillierte Daten", expanded=True):
                        data = top_bottom_obj.get_top_training_instances_avg(limit)
                        st.dataframe(data)

            elif analysis_type == "Detaillierte Top-Training Analyse":
                option = top_bottom_obj.get_echarts_detailed_analysis(limit)
                render_echarts_grid(option, option.get("rows", 3), option.get("cols", 2), height=800)

            # Leere die Fortschrittsinfo
            progress_info.empty()

            # Erfolgshinweis
            show_success_message("Visualisierung erfolgreich erstellt!")

        except Exception as e:
            st.error(f"Fehler bei der Erstellung der Visualisierung: {str(e)}")
            import traceback

            st.exception(e)

        st.markdown('</div>', unsafe_allow_html=True)

        # Erklärungstexte für die verschiedenen Analysetypen
        with st.expander("Erklärung der Analyse"):
            if analysis_type == "Umfassende Übersicht":
                create_card(
                    title="Umfassende Übersicht",
                    content="""
                    Diese Visualisierung zeigt eine kompakte Übersicht über alle wichtigen Top/Bottom-Analysen:

                    - **Top Tests (Höchster Einfluss):** Testinstanzen mit dem höchsten positiven Einfluss
                    - **Top Tests (Niedrigster Einfluss):** Testinstanzen mit dem niedrigsten (negativsten) Einfluss
                    - **Top Training (Höchster Einfluss):** Trainingsinstanzen mit dem höchsten positiven Einfluss
                    - **Top Training (Niedrigster Einfluss):** Trainingsinstanzen mit dem niedrigsten (negativsten) Einfluss
                    - **Top Training (Durchschnitt):** Trainingsinstanzen mit dem höchsten durchschnittlichen Einfluss

                    Diese Übersicht bietet einen schnellen Überblick über die wichtigsten Instanzen, die den größten Einfluss auf das Modell haben.
                    """
                )
            elif analysis_type == "Top Testinstanzen (höchster Einfluss)":
                create_card(
                    title="Top Testinstanzen (höchster Einfluss)",
                    content="""
                    Diese Visualisierung zeigt die Testinstanzen mit dem höchsten positiven Einfluss. Ein höherer positiver Einflusswert bedeutet, dass diese Testinstanzen am stärksten von den Trainingsdaten positiv beeinflusst werden.

                    **Interpretation:**
                    - **X-Achse:** Test-ID der einzelnen Testinstanzen
                    - **Y-Achse:** Höhe des Einflusswerts
                    - Je höher der Balken, desto stärker der positive Einfluss
                    - Instanzen mit hohem positivem Einfluss profitieren am meisten von den verwendeten Trainingsdaten
                    """
                )
            elif analysis_type == "Top Testinstanzen (niedrigster Einfluss)":
                create_card(
                    title="Top Testinstanzen (niedrigster Einfluss)",
                    content="""
                    Diese Visualisierung zeigt die Testinstanzen mit dem niedrigsten (negativsten) Einfluss. Ein niedrigerer/negativerer Einflusswert bedeutet, dass diese Testinstanzen am stärksten von den Trainingsdaten negativ beeinflusst werden.

                    **Interpretation:**
                    - **X-Achse:** Test-ID der einzelnen Testinstanzen
                    - **Y-Achse:** Höhe des Einflusswerts (negativ)
                    - Je tiefer der Balken, desto stärker der negative Einfluss
                    - Instanzen mit hohem negativem Einfluss werden möglicherweise durch bestimmte Trainingsdaten "verwirrt" oder falsch klassifiziert
                    """
                )
            elif analysis_type == "Top Trainingsinstanzen (höchster Einfluss)":
                create_card(
                    title="Top Trainingsinstanzen (höchster Einfluss)",
                    content="""
                    Diese Visualisierung zeigt die Trainingsinstanzen mit dem höchsten positiven Einfluss auf die Testdaten. Diese Trainingsinstanzen haben den stärksten positiven Einfluss auf die Vorhersagegenauigkeit des Modells.

                    **Interpretation:**
                    - **Blaue Balken:** Maximaler Einfluss der Trainingsinstanz auf eine bestimmte Testinstanz
                    - **Grüne Linie:** Durchschnittlicher Einfluss der Trainingsinstanz über alle Testinstanzen
                    - Trainingsinstanzen mit hohem positivem Einfluss sind besonders wichtig für die korrekte Klassifizierung
                    - Ein großer Unterschied zwischen maximalem und durchschnittlichem Einfluss deutet auf eine spezialisierte Trainingsinstanz hin
                    """
                )
            elif analysis_type == "Top Trainingsinstanzen (niedrigster Einfluss)":
                create_card(
                    title="Top Trainingsinstanzen (niedrigster Einfluss)",
                    content="""
                    Diese Visualisierung zeigt die Trainingsinstanzen mit dem niedrigsten (negativsten) Einfluss auf die Testdaten. Diese Trainingsinstanzen haben den stärksten negativen Einfluss auf die Vorhersagegenauigkeit des Modells.

                    **Interpretation:**
                    - **Rote Balken:** Minimaler (negativster) Einfluss der Trainingsinstanz auf eine bestimmte Testinstanz
                    - **Grüne Linie:** Durchschnittlicher Einfluss der Trainingsinstanz über alle Testinstanzen
                    - Trainingsinstanzen mit hohem negativem Einfluss könnten für bestimmte Testfälle irreführend sein
                    - Diese Instanzen könnten potenzielle Kandidaten für die Entfernung aus dem Trainingssatz sein
                    """
                )
            elif analysis_type == "Top Trainingsinstanzen (durchschnittlicher Einfluss)":
                create_card(
                    title="Top Trainingsinstanzen (durchschnittlicher Einfluss)",
                    content="""
                    Diese Visualisierung zeigt die Trainingsinstanzen mit dem höchsten durchschnittlichen Einfluss über alle Testdaten. Diese Trainingsinstanzen haben den konsistentesten positiven Einfluss auf die Vorhersagegenauigkeit des Modells.

                    **Interpretation:**
                    - **Grüne Balken:** Durchschnittlicher Einfluss der Trainingsinstanz über alle Testinstanzen
                    - **Fehlerbalken:** Standardabweichung des Einflusses, zeigt die Variabilität an
                    - Eine hohe Standardabweichung deutet auf unterschiedliche Einflüsse auf verschiedene Testinstanzen hin
                    - Trainingsinstanzen mit hohem durchschnittlichem Einfluss und niedriger Standardabweichung sind besonders wertvoll
                    """
                )
            elif analysis_type == "Detaillierte Top-Training Analyse":
                create_card(
                    title="Detaillierte Top-Training Analyse",
                    content="""
                    Diese Visualisierung zeigt eine detaillierte Analyse der Top-Trainingsinstanzen mit dem höchsten durchschnittlichen Einfluss. Für jede dieser Trainingsinstanzen werden die jeweiligen Top-10 Testinstanzen angezeigt, auf die sie den größten Einfluss haben.

                    **Interpretation:**
                    - **Jedes Diagramm** repräsentiert eine Trainingsinstanz (mit ID und Label)
                    - **X-Achse:** Test-IDs, auf die diese Trainingsinstanz den größten Einfluss hat
                    - **Y-Achse:** Höhe des Einflusswerts (positiv oder negativ)
                    - **Blaue Balken:** Positiver Einfluss
                    - **Rote Balken:** Negativer Einfluss

                    Diese Detailanalyse hilft zu verstehen, auf welche spezifischen Testinstanzen eine Trainingsinstanz besonders stark wirkt.
                    """
                )

        # Zusätzliche Informationen über die Metriken
        with st.expander("Infos zu den Einflusswert-Metriken"):
            create_card(
                title="Einflusswert-Metriken",
                content="""
                Die Top-Bottom-Analyse basiert auf verschiedenen Einflusswert-Metriken, die die Beziehung zwischen Trainings- und Testdaten quantifizieren:

                #### Grundlegende Metriken:

                - **Positiver Einfluss:** Ein höherer positiver Wert bedeutet, dass ein Trainingsdatum die Vorhersagegenauigkeit für ein bestimmtes Testdatum verbessert.
                - **Negativer Einfluss:** Ein niedrigerer (negativer) Wert bedeutet, dass ein Trainingsdatum die Vorhersagegenauigkeit für ein bestimmtes Testdatum verschlechtert.

                #### Weitere berechnete Metriken:

                - **Maximaler Einfluss:** Der höchste positive Einflusswert einer Trainingsinstanz auf eine beliebige Testinstanz.
                - **Minimaler Einfluss:** Der niedrigste (negativste) Einflusswert einer Trainingsinstanz auf eine beliebige Testinstanz.
                - **Durchschnittlicher Einfluss:** Der mittlere Einflusswert einer Trainingsinstanz über alle Testinstanzen.
                - **Standardabweichung des Einflusses:** Die Variabilität des Einflusses einer Trainingsinstanz über alle Testinstanzen.

                #### Interpretation:

                - **Hoher positiver Einfluss:** Ein Trainingsdatum trägt stark zur korrekten Klassifizierung eines Testdatums bei.
                - **Hoher negativer Einfluss:** Ein Trainingsdatum führt potenziell zu einer falschen Klassifizierung eines Testdatums.
                - **Hoher durchschnittlicher Einfluss mit niedriger Standardabweichung:** Ein Trainingsdatum hat einen konsistent positiven Einfluss auf viele Testdaten.
                - **Hoher durchschnittlicher Einfluss mit hoher Standardabweichung:** Ein Trainingsdatum ist sehr hilfreich für einige Testdaten, aber potenziell schädlich für andere.
                """
            )

        # Methodische Hintergründe
        with st.expander("Methodische Hintergründe"):
            create_card(
                title="Methodik der Top-Bottom-Analyse",
                content="""
                Die Top-Bottom-Analyse verwendet folgende methodische Ansätze:

                1. **Einflusswertberechnung:**
                   - Die Einflusswerte werden durch Vergleich der Modellleistung mit und ohne bestimmte Trainingsinstanzen berechnet
                   - Positive Werte zeigen eine Verbesserung, negative Werte eine Verschlechterung der Leistung an

                2. **Ranking-Systeme:**
                   - Sortierung und Ranking der Trainings- und Testinstanzen nach verschiedenen Metriken
                   - Berücksichtigung von absoluten und relativen Einflusswerten

                3. **Aggregationsmethoden:**
                   - Durchschnittliche Einflusswerte über mehrere Testfälle
                   - Varianzberechnung zur Bestimmung der Konsistenz des Einflusses

                4. **Visualisierungsansätze:**
                   - Verwendung von ECharts für interaktive Darstellungen
                   - Verschiedene Diagrammtypen (Balken, Linien, Heatmaps) je nach Analyseziel
                """
            )

        # Footer
        st.markdown("---")
        st.markdown(
            f"""
            <p style="text-align: center; color: #888; font-size: 0.8rem;">
            Top-Bottom Analyse | Erstellt mit ECharts und Streamlit
            </p>
            """,
            unsafe_allow_html=True
        )