import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from classification_model import get_classification_model


def train_classification_model(
    data_dir: Path,
    output_path: Path,
    num_classes: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dir = data_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training data directory not found: {train_dir}. "
            "Create data/train/<class_name> folders with images."
        )

    dataset = ImageFolder(train_dir, transform=transform)
    if len(dataset) == 0:
        raise ValueError(f"No training images found in {train_dir}. Add image files to class subfolders.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    model = get_classification_model(num_classes=num_classes)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EfficientNet classifier")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Root dataset folder")
    parser.add_argument("--output_path", type=Path, default=Path("weights/efficientnet_classifier.pt"), help="Path to save model")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of disease labels")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_classification_model(
        args.data_dir,
        args.output_path,
        args.num_classes,
        args.batch_size,
        args.epochs,
        args.lr,
        device,
    )
