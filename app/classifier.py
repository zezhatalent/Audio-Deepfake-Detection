import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from app.models import create_model
from app.synthetic_data import create_dataloaders
import time


class AudioDeepfakeClassifier:
    def __init__(self, model_type="resnet1d", num_classes=2, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.num_classes = num_classes
        # SimpleCNN is a 2D conv net (expects 4D input); ResNet1D expects 3D.
        self.is_2d_model = (model_type == "simple_cnn")
        self.model = create_model(model_type, num_classes=num_classes)
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=3, factor=0.5)

        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def _to_model_input(self, x):
        """Reshape spectrogram input to the shape expected by the model.

        DataLoader yields batches shaped (B, n_mels, n_time); single predictions
        are usually 2D (n_mels, n_time). SimpleCNN (2D conv) expects
        (B, 1, H, W); ResNet1D expects (B, 1, L) so we flatten the spectrogram
        into a 1-D signal.
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(x)).float()
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (H, W) -> (1, H, W)
        if x.dim() == 4:
            # Already batched with a channel dim (B, C, H, W) / (B, 1, H, W)
            if self.is_2d_model:
                return x
            return x.reshape(x.size(0), 1, -1)
        if self.is_2d_model:
            return x.unsqueeze(1)           # (B, H, W) -> (B, 1, H, W)
        return x.reshape(x.size(0), 1, -1)  # (B, H, W) -> (B, 1, H*W)

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        num_batches = 0

        for batch_idx, (data, target) in enumerate(dataloader):
            data = self._to_model_input(data).to(self.device)
            target = target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            num_batches += 1

        if num_batches == 0:
            return 0.0, 0.0
        avg_loss = total_loss / num_batches
        accuracy = 100. * correct / total if total else 0.0
        return avg_loss, accuracy

    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        num_batches = 0

        with torch.no_grad():
            for data, target in dataloader:
                data = self._to_model_input(data).to(self.device)
                target = target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)

                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                num_batches += 1

        if num_batches == 0:
            return 0.0, 0.0
        avg_loss = total_loss / num_batches
        accuracy = 100. * correct / total if total else 0.0
        return avg_loss, accuracy

    def train(self, train_loader, val_loader, epochs=10):
        print(f"Starting training on {self.device}...")
        for epoch in range(epochs):
            start_time = time.time()

            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)

            self.scheduler.step(val_loss)

            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s): "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        print("Training completed!")

    def predict(self, spectrogram):
        """Predict on single spectrogram (2-D or 3-D tensor or ndarray)."""
        self.model.eval()
        with torch.no_grad():
            spectrogram = self._to_model_input(spectrogram).to(self.device)
            output = self.model(spectrogram)
            probabilities = torch.softmax(output, dim=1)
            pred_class = probabilities.argmax(dim=1).item()
            confidence = probabilities[0, pred_class].item()

        return {
            "class": pred_class,
            "confidence": confidence,
            "probabilities": probabilities[0].cpu().numpy().tolist(),
            "label": "FAKE" if pred_class == 1 else "GENUINE"
        }

    def save_model(self, path):
        torch.save({
            'model_type': self.model_type,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
        }, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        # Recreate model if the checkpoint was saved with a different architecture.
        ckpt_type = checkpoint.get('model_type', self.model_type)
        if ckpt_type != self.model_type:
            self.model_type = ckpt_type
            self.is_2d_model = (ckpt_type == "simple_cnn")
            self.model = create_model(ckpt_type, num_classes=self.num_classes)
            self.model.to(self.device)
            self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_accs = checkpoint.get('train_accs', [])
        self.val_accs = checkpoint.get('val_accs', [])


def train_classifier(epochs=10, batch_size=32, model_type="resnet1d"):
    """Train a new classifier"""
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        num_train=800,
        num_val=200,
        batch_size=batch_size
    )

    print("Initializing classifier...")
    classifier = AudioDeepfakeClassifier(model_type=model_type)

    print("Training...")
    classifier.train(train_loader, val_loader, epochs=epochs)

    return classifier


def evaluate_classifier(classifier, test_loader):
    """Evaluate classifier on test set"""
    classifier.model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in test_loader:
            data = classifier._to_model_input(data).to(classifier.device)
            output = classifier.model(data)
            pred = output.argmax(dim=1).cpu().numpy()
            all_preds.extend(pred)
            all_labels.extend(target.cpu().numpy())

    from sklearn.metrics import classification_report, confusion_matrix

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=["Genuine", "Fake"]))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    return all_preds, all_labels


if __name__ == "__main__":
    # Train classifier (fast: 5 epochs on small dataset)
    clf = train_classifier(epochs=5, batch_size=16)

    # Quick evaluation on a small held-out set
    test_loader, _ = create_dataloaders(num_train=100, num_val=50, batch_size=16)
    evaluate_classifier(clf, test_loader)