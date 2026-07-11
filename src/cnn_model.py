"""CNN classifier used as the base model for all data-attribution and tree experiments."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class EnhancedFashionMNISTModel(nn.Module):
    """4-block convolutional network (with batchnorm + global average pooling) for FashionMNIST."""

    def __init__(self):

        super(EnhancedFashionMNISTModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 10)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        """Runs a batch of (N, 1, 28, 28) images through the conv stack and classifier head."""
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.global_avg_pool(self.relu(self.bn4(self.conv4(x))))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def fit(self, x_train, y_train, x_val, y_val, epochs=20, batch_size=250):
      """Trains the model from scratch with Adam + step LR decay, returning per-epoch loss history."""

      optimizer = optim.Adam(self.parameters(), lr=0.001)

      # Lernraten-Scheduler
      scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

      train_loss_history = []
      val_loss_history = []

      for epoch in range(epochs):
          self.train()
          train_loss = 0.0

          # Shuffle Indizes
          idx_permuted = np.arange(x_train.shape[0])
          np.random.shuffle(idx_permuted)

          for i in range(0, len(x_train), batch_size):
              batch_idx = idx_permuted[i:i + batch_size]
              batch_images = x_train[batch_idx]
              batch_labels = y_train[batch_idx]

              outputs = self(batch_images)
              loss = self.criterion(outputs, batch_labels)

              optimizer.zero_grad()
              loss.backward()
              optimizer.step()

              train_loss += loss.item()
              torch.cuda.empty_cache()

          val_loss, val_acc, _, _ = self.evaluate(x_val, y_val)

          train_loss_history.append(train_loss / (len(x_train) / batch_size))
          val_loss_history.append(val_loss / (len(x_val) / batch_size))

          scheduler.step()

      return train_loss_history, val_loss_history


    def evaluate(self, x_eval, y_eval, batch_size=250):
      """Evaluates the model on a dataset, returning loss, accuracy (%), labels and predictions."""
      self.eval()
      val_loss = 0.0
      correct = 0
      total = 0
      all_predictions = []
      all_labels = []

      with torch.no_grad():
          for i in range(0, len(x_eval), batch_size):
              batch_images = x_eval[i:i + batch_size]
              batch_labels = y_eval[i:i + batch_size]

              val_outputs = self(batch_images)
              val_loss += self.criterion(val_outputs, batch_labels).item()

              _, predicted = torch.max(val_outputs, 1)
              all_predictions.extend(predicted.cpu().numpy())
              all_labels.extend(batch_labels.cpu().numpy())

              correct += (predicted == batch_labels).sum().item()
              total += batch_labels.size(0)

      val_accuracy = correct / total * 100

      return val_loss, val_accuracy, all_labels, all_predictions
