"""
Image model for symptoms checker project.
Trains an image classifier on photos of visible symptoms (e.g. skin conditions)
and predicts the probable disease and its cause from a new photo.

Usage:
    python image_model.py train <dataset_folder> [--epochs 10]
    python image_model.py predict <image_file>

The dataset folder must contain one sub-folder per disease, either directly:
    dataset/<disease_name>/*.jpg
or already split into training and test sets:
    dataset/train*/<disease_name>/*.jpg
    dataset/test*/<disease_name>/*.jpg
"""

import argparse
import io
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

IMAGE_SIZE = 224
# Normalisation values expected by the ImageNet-pretrained base network
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageDiseasePredictor:
    """
    Handles training, evaluation, and prediction for image-based disease recognition.
    Uses a MobileNetV2 network pretrained on ImageNet and fine-tunes it on the dataset.
    """

    def __init__(self, artifacts_dir: str = "artifacts", class_info_path: str = "image_class_info.json"):
        """
        Initialize the image predictor.

        Args:
            artifacts_dir: Directory where the trained image model is stored
            class_info_path: JSON file mapping dataset folder names to disease name and cause
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.model_path = self.artifacts_dir / "image_model.pt"
        self.meta_path = self.artifacts_dir / "image_model_meta.json"
        self.class_info = self._load_class_info(Path(class_info_path))

        self.model = None
        self.classes = []
        self.device = None

    def _load_class_info(self, class_info_path: Path) -> Dict[str, Dict[str, Any]]:
        """
        Load the optional mapping from dataset folder names to disease name and cause.

        Args:
            class_info_path: Path to the class info JSON file

        Returns:
            Dictionary keyed by dataset folder name (empty if the file doesn't exist)
        """
        if not class_info_path.exists():
            return {}

        with open(class_info_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def is_trained(self) -> bool:
        """
        Check whether a trained image model has been saved.

        Returns:
            True if the model file exists
        """
        return self.model_path.exists()

    def _get_device(self):
        """
        Pick the GPU if PyTorch can use one, otherwise the CPU.
        """
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(self, num_classes: int, pretrained: bool):
        """
        Create a MobileNetV2 network with an output layer sized for our diseases.

        Args:
            num_classes: Number of disease classes
            pretrained: If True, start from ImageNet weights (downloaded on first use)

        Returns:
            The network
        """
        from torch import nn
        from torchvision import models

        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model

    def _build_transforms(self, training: bool):
        """
        Create the image preprocessing pipeline.

        Args:
            training: If True, add random crops/flips/colour changes to reduce overfitting

        Returns:
            torchvision transform
        """
        from torchvision import transforms

        if training:
            steps = [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        else:
            steps = [
                transforms.Resize(256),
                transforms.CenterCrop(IMAGE_SIZE),
            ]

        steps += [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
        return transforms.Compose(steps)

    def _load_datasets(self, data_dir: Path) -> Tuple[Any, Any, List[str]]:
        """
        Load training and test datasets from a folder of images.
        Uses the dataset's own train/test folders if present, otherwise makes
        a stratified 80/20 split.

        Args:
            data_dir: Dataset folder

        Returns:
            Tuple of (train_dataset, test_dataset, class_names)
        """
        from torch.utils.data import Subset
        from torchvision import datasets
        from sklearn.model_selection import train_test_split

        subfolders = [p for p in data_dir.iterdir() if p.is_dir()]
        train_dirs = [p for p in subfolders if p.name.lower().startswith("train")]
        test_dirs = [p for p in subfolders if p.name.lower().startswith(("test", "val"))]

        if train_dirs and test_dirs:
            print(f"Using existing split: {train_dirs[0].name} / {test_dirs[0].name}")
            train_dataset = datasets.ImageFolder(str(train_dirs[0]), transform=self._build_transforms(training=True))
            test_dataset = datasets.ImageFolder(str(test_dirs[0]), transform=self._build_transforms(training=False))

            if train_dataset.classes != test_dataset.classes:
                raise ValueError("Train and test folders must contain the same disease sub-folders")

            return train_dataset, test_dataset, train_dataset.classes

        # No split provided: same images, two preprocessing pipelines, split by index
        print("Splitting data into train/test sets (80/20)...")
        train_full = datasets.ImageFolder(str(data_dir), transform=self._build_transforms(training=True))
        test_full = datasets.ImageFolder(str(data_dir), transform=self._build_transforms(training=False))

        indices = list(range(len(train_full)))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=train_full.targets
        )

        return Subset(train_full, train_idx), Subset(test_full, test_idx), train_full.classes

    def train_model(self, data_dir: str, epochs: int = 10, batch_size: int = 32) -> Dict[str, Any]:
        """
        Train the image model and evaluate it on the test set.

        Args:
            data_dir: Dataset folder (one sub-folder per disease)
            epochs: Number of passes over the training images
            batch_size: Images per training step

        Returns:
            Dictionary containing evaluation metrics
        """
        import torch
        from torch import nn
        from torch.utils.data import DataLoader

        print("\n" + "="*60)
        print("TRAINING IMAGE MODEL")
        print("="*60)

        data_path = Path(data_dir)
        if not data_path.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {data_path}")

        train_dataset, test_dataset, self.classes = self._load_datasets(data_path)

        print(f"✓ Found {len(self.classes)} diseases: {self.classes}")
        print(f"Train set: {len(train_dataset)} images")
        print(f"Test set: {len(test_dataset)} images")

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.device = self._get_device()
        print(f"Training on: {self.device}")

        self.model = self._build_model(len(self.classes), pretrained=True).to(self.device)

        # Small learning rate for the pretrained layers, larger for the new output layer
        optimizer = torch.optim.Adam([
            {"params": self.model.features.parameters(), "lr": 1e-4},
            {"params": self.model.classifier.parameters(), "lr": 1e-3},
        ])
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                loss = criterion(self.model(images), labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * images.size(0)

            y_true, y_pred = self._predict_loader(test_loader)
            accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, len(y_true))
            print(f"  Epoch {epoch}/{epochs}: train loss {total_loss / len(train_dataset):.4f}, test accuracy {accuracy:.4f}")

        print("✓ Model training completed")

        # Compute evaluation metrics on the test set
        y_true, y_pred = self._predict_loader(test_loader)
        metrics = self._compute_metrics(y_true, y_pred)

        self._save_model(metrics, len(train_dataset), len(test_dataset))

        return metrics

    def _predict_loader(self, loader) -> Tuple[List[int], List[int]]:
        """
        Run the model over a data loader.

        Args:
            loader: DataLoader yielding (images, labels)

        Returns:
            Tuple of (true labels, predicted labels)
        """
        import torch

        self.model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            for images, labels in loader:
                outputs = self.model(images.to(self.device))
                y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
                y_true.extend(labels.tolist())

        return y_true, y_pred

    def _compute_metrics(self, y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
        """
        Compute and print evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary containing all computed metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from tabulate import tabulate

        labels = list(range(len(self.classes)))
        precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

        metrics = {
            "overall": {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0))
            },
            "per_disease": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "f1_score": f1.tolist()
            }
        }

        print("\n" + "="*80)
        print("EVALUATION METRICS")
        print("="*80)
        print(f"Accuracy: {metrics['overall']['accuracy']:.4f}")
        print(f"Macro F1-Score: {metrics['overall']['macro_f1']:.4f}")

        table_data = [
            [name, f"{precision[i]:.3f}", f"{recall[i]:.3f}", f"{f1[i]:.3f}"]
            for i, name in enumerate(self.classes)
        ]
        print(tabulate(table_data, headers=["Disease", "Precision", "Recall", "F1-Score"], tablefmt="grid"))
        print("="*80)

        return metrics

    def _save_model(self, metrics: Dict[str, Any], train_size: int, test_size: int) -> None:
        """
        Save the trained model and its metadata to the artifacts directory.

        Args:
            metrics: Evaluation metrics to record
            train_size: Number of training images
            test_size: Number of test images
        """
        import torch

        print("Saving trained image model...")
        self.artifacts_dir.mkdir(exist_ok=True)

        torch.save({
            "state_dict": self.model.state_dict(),
            "classes": self.classes,
            "image_size": IMAGE_SIZE
        }, self.model_path)
        print(f"✓ Model saved to: {self.model_path}")

        meta_data = {
            "classes": self.classes,
            "architecture": "MobileNetV2 (ImageNet pretrained, fine-tuned)",
            "image_size": IMAGE_SIZE,
            "train_images": train_size,
            "test_images": test_size,
            "training_metrics": metrics["overall"]
        }
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)
        print(f"✓ Metadata saved to: {self.meta_path}")

    def load_model(self) -> None:
        """
        Load a previously trained image model from the artifacts directory.
        """
        import torch

        if not self.is_trained():
            raise FileNotFoundError(f"Image model not found: {self.model_path}")

        self.device = self._get_device()
        saved = torch.load(self.model_path, map_location=self.device, weights_only=True)

        self.classes = saved["classes"]
        self.model = self._build_model(len(self.classes), pretrained=False)
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        print(f"✓ Image model loaded: {len(self.classes)} diseases")

    def predict_from_image(self, image_bytes: bytes, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Predict diseases from an image.

        Args:
            image_bytes: Raw bytes of a JPG/PNG image
            top_k: Number of predictions to return

        Returns:
            List of dictionaries with class_name, disease, cause, and prob,
            sorted by probability (descending)
        """
        import torch
        from PIL import Image

        if self.model is None:
            self.load_model()

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self._build_transforms(training=False)(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()

        ranked = sorted(zip(self.classes, probabilities), key=lambda x: x[1], reverse=True)

        predictions = []
        for class_name, prob in ranked[:top_k]:
            info = self.class_info.get(class_name, {})
            predictions.append({
                "class_name": class_name,
                "disease": info.get("disease", class_name),
                "cause": info.get("cause"),
                "precautions_from": info.get("precautions_from"),
                "prob": float(prob)
            })

        return predictions


def predict_from_image_file(image_path: str, artifacts_dir: str = "artifacts") -> List[Dict[str, Any]]:
    """
    Convenience function to predict diseases from an image file.

    Args:
        image_path: Path to a JPG/PNG image
        artifacts_dir: Directory containing the trained image model

    Returns:
        List of prediction dictionaries
    """
    predictor = ImageDiseasePredictor(artifacts_dir)
    return predictor.predict_from_image(Path(image_path).read_bytes())


if __name__ == "__main__":
    """
    Main execution: train the image model or predict from one image.
    """
    parser = argparse.ArgumentParser(description="Symptom Checker - Image Model")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the image model on a dataset folder")
    train_parser.add_argument("data_dir", help="Dataset folder with one sub-folder per disease")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=32)

    predict_parser = subparsers.add_parser("predict", help="Predict the disease shown in an image")
    predict_parser.add_argument("image_path", help="Path to a JPG/PNG image")

    args = parser.parse_args()

    if args.command == "train":
        predictor = ImageDiseasePredictor()
        predictor.train_model(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
        print("\n✓ Image model training completed successfully!")
    else:
        print(f"Image: {args.image_path}")
        for i, prediction in enumerate(predict_from_image_file(args.image_path), 1):
            cause = f" - cause: {prediction['cause']}" if prediction["cause"] else ""
            print(f"{i}. {prediction['disease']}: {prediction['prob']:.3f}{cause}")
