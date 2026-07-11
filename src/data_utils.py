"""Loading and subsampling of the FashionMNIST dataset used throughout the experiments."""

import numpy as np
import pandas as pd
import datetime
from torchvision import datasets, transforms


class DataUtility:
    """Loads FashionMNIST via torchvision and manages fixed random training subsets."""

    def __init__(self, device="cuda", database_path=None):
        self.device = device
        self.database_path = database_path

    def reduce_dataset(self, n, save_path=None):
        """Draws n random training examples, saves their indices/labels to CSV, and returns them."""
        # Lade den vollständigen Datensatz
        x_train_full, y_train_full, _, _ = self.load_fashion_mnist()

        # Zufällige Auswahl von n Indizes
        indices = np.random.choice(len(x_train_full), n, replace=False)
        x_reduced = x_train_full[indices]
        y_reduced = y_train_full[indices]

        # Zeitstempel hinzufügen und speichern
        timestamp = datetime.datetime.now().isoformat()
        meta_data = {
            "ID": indices,
            "Label": y_reduced.cpu().numpy(),
            "Timestamp": [timestamp] * len(indices)
        }
        df = pd.DataFrame(meta_data)
        file_name = save_path if save_path else f"reduced_dataset_{n}.csv"
        df.to_csv(file_name, index=False)

        print(f"Reduzierter Datensatz ({n} Punkte) gespeichert in: {file_name}")
        return x_reduced, y_reduced, indices

    def load_reduced_dataset(self, indices_path):
        """Loads full FashionMNIST, then restricts the training split to the indices in a CSV."""
        x_train_full, y_train_full, x_test, y_test = self.load_fashion_mnist()
        indices = pd.read_csv(indices_path)["ID"].values

        x_train = x_train_full[indices]
        y_train = y_train_full[indices]

        print(f"Reduzierter Datensatz geladen: {indices_path}")
        return x_train, y_train, x_test, y_test, indices

    def load_fashion_mnist(self):
        """Downloads (if needed) and returns the full FashionMNIST train/test tensors, normalized."""
        # Datenaugmentation und Normalisierung
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # Vollständiger Trainingsdatensatz
        full_train_data = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
        train_images_full = full_train_data.data.unsqueeze(1).float().div(255).to(self.device)
        train_labels_full = full_train_data.targets.to(self.device)

        # Testdatensatz
        test_data = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
        test_images = test_data.data.unsqueeze(1).float().div(255).to(self.device)
        test_labels = test_data.targets.to(self.device)

        return train_images_full, train_labels_full, test_images, test_labels
