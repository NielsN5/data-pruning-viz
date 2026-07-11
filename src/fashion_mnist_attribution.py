import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from torchvision import datasets, transforms
from TRAK_code_ import DataAttributionPlotter
import base64
from io import BytesIO
from PIL import Image


# Cache für das Laden der Daten und des Plotters
@st.cache_data
def load_fashion_attribution_plotter():
    """
    Lädt den FashionMNIST-Datensatz und initialisiert den DataAttributionPlotter.
    """
    try:
        # Setup für den Datensatz
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        dataset_train = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
        dataset_test = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

        # Dateipfade
        experiment_csv = "experiment_ergebnisse/experiment_results_7000_neu_v2.csv"
        reduced_data_csv = "data/reduced_dataset_10000.csv"
        attribution_csv = "data_attribution_results/experiment_results_7000_neu_v2_matrix.csv"

        # Prüfe, ob Dateien existieren
        missing_files = []
        for file_path in [experiment_csv, reduced_data_csv, attribution_csv]:
            if not os.path.exists(file_path):
                missing_files.append(file_path)

        if missing_files:
            return None, f"Folgende Dateien wurden nicht gefunden: {', '.join(missing_files)}"

        # Erstelle die Plotter-Instanz
        plotter = DataAttributionPlotter(experiment_csv, reduced_data_csv, attribution_csv,
                                         dataset_train, dataset_test)

        return plotter, None
    except Exception as e:
        return None, str(e)


def display_fashion_mnist_attribution():
    """
    Hauptfunktion für die FashionMNIST-Attributionsanalyse UI.
    """
    # Header mit modernem Styling
    st.markdown('<div class="section-header-container">', unsafe_allow_html=True)
    st.markdown('<div class="section-header-title">👕 FashionMNIST Data Attribution Analyse</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="header-subtitle">Analyse der Attributionen mit Top-Bottom Einflüssen</div>',
                unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Lade den Plotter
    with st.spinner("Initialisiere Attribution Plotter..."):
        plotter, error_msg = load_fashion_attribution_plotter()

    if error_msg:
        st.error(f"Fehler beim Laden des Attribution Plotters: {error_msg}")
        st.info(
            "Stelle sicher, dass alle notwendigen Dateien vorhanden sind und das FashionMNIST-Dataset heruntergeladen wurde.")
        return

    if plotter is None:
        st.error("Attribution Plotter konnte nicht initialisiert werden.")
        return

    # Erfolgsmeldung
    st.success("Attribution Plotter erfolgreich geladen!")

    # Container für die Visualisierungsoptionen
    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">Visualisierungsoptionen</div>', unsafe_allow_html=True)

    # Visualisierungstyp auswählen
    viz_options = [
        "Zufällige Test-Instanzen",
        "Top-10 Test-Instanzen (maximaler Einfluss)",
        "Bottom-10 Test-Instanzen (minimaler Einfluss)",
        "Manuelle Test-Instanzen",
        "Test-Instanzen mit hoher Varianz"
    ]

    viz_type = st.selectbox(
        "Art der Visualisierung",
        options=viz_options,
        index=0
    )

    # Anzahl der anzuzeigenden Instanzen (nur relevant für bestimmte Typen)
    if viz_type in ["Zufällige Test-Instanzen"]:
        num_instances = st.slider("Anzahl der anzuzeigenden Instanzen", 1, 20, 5)

    # Manuelle Test-IDs für die manuelle Auswahl
    if viz_type == "Manuelle Test-Instanzen":
        manual_test_ids_input = st.text_input(
            "Test-IDs (durch Komma getrennt)",
            value="5090, 708, 4862, 8288, 1824, 6936, 3183, 6510"
        )
        try:
            manual_test_ids = [int(id.strip()) for id in manual_test_ids_input.split(",") if id.strip()]
        except ValueError:
            st.error("Ungültige Test-IDs. Bitte gib nur Zahlen ein, getrennt durch Kommas.")
            manual_test_ids = []

    # Fortgeschrittene Optionen
    with st.expander("Erweiterte Optionen"):
        top_n = st.slider("Top-N für Auswahl", 5, 20, 10)
        bins = st.slider("Bins für Histogramme", 10, 100, 50)
        show_histograms = st.checkbox("Histogramme anzeigen", value=False)

    st.markdown('</div>', unsafe_allow_html=True)

    # Container für die Visualisierung
    st.markdown('<div class="visualization-container">', unsafe_allow_html=True)

    # Fortschrittsanzeige für die Visualisierung
    progress_info = st.empty()

    # Visualisierungen basierend auf Auswahl
    try:
        if viz_type == "Zufällige Test-Instanzen":
            with progress_info.container():
                st.info(f"Visualisiere {num_instances} zufällige Test-Instanzen...")

            # Hole zufällige Test-IDs
            top_tests, bottom_tests, random_tests = plotter.auto_select_tests(top_n=top_n, random_n=num_instances)
            st.markdown(f"### {num_instances} zufällige Test-IDs: {random_tests}")

            # In St_app speichert die Funktion keine plt-Figuren, sondern zeigt sie direkt an
            # Da wir hier die Figuren in Streamlit anzeigen wollen, müssen wir die Figuren speichern
            for test_idx in random_tests:
                # Erstelle eine Figur
                fig = plt.figure(figsize=(24, 18))

                # Plotte den Einfluss
                # Da plot_top_influences keine Figur zurückgibt, müssen wir plt.gcf() verwenden
                plotter.plot_top_influences(test_idx=test_idx, group_label="Random", top=top_n)
                current_fig = plt.gcf()

                # Zeige die Figur in Streamlit
                st.pyplot(current_fig)

                # Histogramm anzeigen, wenn gewünscht
                if show_histograms:
                    hist_fig = plt.figure(figsize=(10, 6))
                    plotter.plot_influence_histogram(test_idx=test_idx, bins=bins)
                    current_hist_fig = plt.gcf()
                    st.pyplot(current_hist_fig)

                # Trennlinie
                st.markdown("---")

        elif viz_type == "Top-10 Test-Instanzen (maximaler Einfluss)":
            with progress_info.container():
                st.info("Visualisiere Top-10 Test-Instanzen mit maximalem Einfluss...")

            # Hole Top-10 Test-IDs
            top_tests, bottom_tests, random_tests = plotter.auto_select_tests(top_n=top_n, random_n=20)
            st.markdown(f"### Top {top_n} Test-IDs (maximaler Einfluss): {top_tests}")

            for test_idx in top_tests:
                # Erstelle eine Figur
                fig = plt.figure(figsize=(24, 18))

                # Plotte den Einfluss
                plotter.plot_top_influences(test_idx=test_idx, group_label="Top", top=top_n)
                current_fig = plt.gcf()

                # Zeige die Figur in Streamlit
                st.pyplot(current_fig)

                # Histogramm anzeigen, wenn gewünscht
                if show_histograms:
                    hist_fig = plt.figure(figsize=(10, 6))
                    plotter.plot_influence_histogram(test_idx=test_idx, bins=bins)
                    current_hist_fig = plt.gcf()
                    st.pyplot(current_hist_fig)

                # Trennlinie
                st.markdown("---")

        elif viz_type == "Bottom-10 Test-Instanzen (minimaler Einfluss)":
            with progress_info.container():
                st.info("Visualisiere Bottom-10 Test-Instanzen mit minimalem Einfluss...")

            # Hole Bottom-10 Test-IDs
            top_tests, bottom_tests, random_tests = plotter.auto_select_tests(top_n=top_n, random_n=20)
            st.markdown(f"### Bottom {top_n} Test-IDs (minimaler Einfluss): {bottom_tests}")

            for test_idx in bottom_tests:
                # Erstelle eine Figur
                fig = plt.figure(figsize=(24, 18))

                # Plotte den Einfluss
                plotter.plot_top_influences(test_idx=test_idx, group_label="Bottom", top=top_n)
                current_fig = plt.gcf()

                # Zeige die Figur in Streamlit
                st.pyplot(current_fig)

                # Histogramm anzeigen, wenn gewünscht
                if show_histograms:
                    hist_fig = plt.figure(figsize=(10, 6))
                    plotter.plot_influence_histogram(test_idx=test_idx, bins=bins)
                    current_hist_fig = plt.gcf()
                    st.pyplot(current_hist_fig)

                # Trennlinie
                st.markdown("---")

        elif viz_type == "Manuelle Test-Instanzen":
            with progress_info.container():
                st.info(f"Visualisiere {len(manual_test_ids)} manuelle Test-Instanzen...")

            if manual_test_ids:
                st.markdown(f"### Manuelle Test-IDs: {manual_test_ids}")

                # Für jede manuelle ID
                for test_idx in manual_test_ids:
                    # Erstelle eine Figur
                    fig = plt.figure(figsize=(24, 18))

                    # Plotte den Einfluss
                    try:
                        plotter.plot_top_influences(test_idx=test_idx, group_label="Manual", top=top_n)
                        current_fig = plt.gcf()

                        # Zeige die Figur in Streamlit
                        st.pyplot(current_fig)

                        # Histogramm anzeigen, wenn gewünscht
                        if show_histograms:
                            hist_fig = plt.figure(figsize=(10, 6))
                            plotter.plot_influence_histogram(test_idx=test_idx, bins=bins)
                            current_hist_fig = plt.gcf()
                            st.pyplot(current_hist_fig)
                    except Exception as e:
                        st.error(f"Fehler bei Test-ID {test_idx}: {str(e)}")

                    # Trennlinie
                    st.markdown("---")
            else:
                st.warning("Keine manuellen Test-IDs angegeben.")

        elif viz_type == "Test-Instanzen mit hoher Varianz":
            with progress_info.container():
                st.info("Visualisiere Test-Instanzen mit hoher Varianz...")

            # Hole Test-IDs mit hoher Varianz
            high_variance_tests = plotter.select_high_variance_tests(top_n=top_n)
            st.markdown(f"### Top {top_n} Test-IDs mit hoher Varianz: {high_variance_tests}")

            for test_idx in high_variance_tests:
                # Erstelle eine Figur
                fig = plt.figure(figsize=(24, 18))

                # Plotte den Einfluss
                plotter.plot_top_influences(test_idx=test_idx, group_label="High Variance", top=top_n)
                current_fig = plt.gcf()

                # Zeige die Figur in Streamlit
                st.pyplot(current_fig)

                # Histogramm anzeigen, wenn gewünscht
                if show_histograms:
                    hist_fig = plt.figure(figsize=(10, 6))
                    plotter.plot_influence_histogram(test_idx=test_idx, bins=bins)
                    current_hist_fig = plt.gcf()
                    st.pyplot(current_hist_fig)

                # Trennlinie
                st.markdown("---")

        # Leere die Fortschrittsinfo
        progress_info.empty()

        # Erfolgsmeldung
        st.success("Visualisierung erfolgreich erstellt!")

    except Exception as e:
        st.error(f"Fehler bei der Erstellung der Visualisierung: {str(e)}")
        import traceback
        st.exception(e)

    st.markdown('</div>', unsafe_allow_html=True)

    # Erklärung der Visualisierung
    with st.expander("Erklärung der FashionMNIST-Attributionsanalyse"):
        st.markdown("""
        ### FashionMNIST Data Attribution

        Diese Visualisierungen zeigen den Einfluss verschiedener Trainingsbeispiele auf die Vorhersagegenauigkeit für bestimmte Testbeispiele im FashionMNIST-Datensatz.

        #### Aufbau der Visualisierung:

        - **Obere Zeile:** Trainingsbeispiele mit dem höchsten positiven Einfluss (Top 10)
        - **Mittlere Zeile:** Das aktuelle Testbeispiel
        - **Untere Zeile:** Trainingsbeispiele mit dem niedrigsten (negativen) Einfluss (Bottom 10)

        #### Bedeutung der angezeigten Werte:

        Für jedes Trainingsbeispiel werden folgende Werte angezeigt:
        - **Train IDX:** Die ID des Trainingsbeispiels
        - **Label:** Die tatsächliche Klasse des Trainingsbeispiels (0-9 für FashionMNIST)
        - **Einflusswert:** Der Einfluss dieses Trainingsbeispiels auf die Vorhersagegenauigkeit

        #### Analyse von Trainingsbeispielen:

        - **Trainingsbeispiele mit hohem Einfluss** verbessern die Vorhersagegenauigkeit für das Testbeispiel
        - **Trainingsbeispiele mit niedrigem/negativem Einfluss** verschlechtern die Vorhersagegenauigkeit

        #### Histogramme (optional):

        Die Histogramme zeigen die Verteilung der Einflusswerte für eine bestimmte Testinstanz. Sie helfen dabei, die allgemeine Verteilung der Einflüsse zu verstehen und zu sehen, ob die meisten Trainingsbeispiele einen positiven oder negativen Einfluss haben.
        """)

    # Erklärung zur FashionMNIST
    with st.expander("Über den FashionMNIST-Datensatz"):
        st.markdown("""
        ### Der FashionMNIST-Datensatz

        FashionMNIST ist ein Datensatz mit 60.000 Trainings- und 10.000 Testbildern, die 10 verschiedene Kleidungsstückkategorien repräsentieren. Er wurde als direkter Drop-in-Ersatz für den originalen MNIST-Datensatz entwickelt.

        #### Die 10 Klassen sind:

        0. T-shirt/top
        1. Trouser
        2. Pullover
        3. Dress
        4. Coat
        5. Sandal
        6. Shirt
        7. Sneaker
        8. Bag
        9. Ankle boot

        Jedes Bild ist ein 28x28 Graustufenbild, das mit einem Label von 0-9 versehen ist.

        Der FashionMNIST-Datensatz wird häufig für maschinelles Lernen und Computer Vision verwendet, da er komplexer als der ursprüngliche MNIST-Datensatz ist, aber immer noch einfach genug, um schnell mit ihm zu experimentieren.
        """)


def handle_fashion_mnist_button_click():
    """
    Behandelt Klicks auf den Fashion-MNIST-Navigationsbutton.
    Aktualisiert den Session-State und lädt die Seite neu.
    """
    st.session_state['page_selector'] = "👕 Data Attribution nach Fashion-MNIST"
    st.rerun()


# Diese Funktion kann in einer pages-Struktur oder im Hauptmenü verwendet werden
def create_fashion_mnist_page():
    """
    Erstellt die FashionMNIST-Attributionsseite.
    """
    st.markdown("# FashionMNIST Data Attribution")
    display_fashion_mnist_attribution()


# Diese Funktion kann direkt in st_app.py verwendet werden, wenn die ausgewählte Seite
# der Fashion-MNIST-Attributionsanalyse entspricht
def integrate_fashion_mnist_page():
    """
    Integriert die FashionMNIST-Attributionsseite in die Hauptapp basierend auf dem Session-State.
    """
    if st.session_state.get('page_selector') == "👕 Data Attribution nach Fashion-MNIST":
        display_fashion_mnist_attribution()