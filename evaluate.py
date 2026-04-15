import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report, f1_score
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from classification_model import get_classification_model


def evaluate_model(data_dir: Path, weights_path: Path, num_classes: int, batch_size: int, device: torch.device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_dir = data_dir / "val"
    if not val_dir.exists():
        raise FileNotFoundError(
            f"Validation data directory not found: {val_dir}. "
            "Create data/val/<class_name> folders with images."
        )

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}. Train the model first with python train.py.")

    dataset = ImageFolder(val_dir, transform=transform)
    if len(dataset) == 0:
        raise ValueError(f"No validation images found in {val_dir}. Add image files to class subfolders.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    model = get_classification_model(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())

    print("Classification report:")
    print(classification_report(all_targets, all_preds, digits=4))
    print("Macro F1-score:", f1_score(all_targets, all_preds, average="macro"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EfficientNet classifier")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Root dataset folder")
    parser.add_argument("--weights_path", type=Path, default=Path("weights/efficientnet_classifier.pt"), help="Trained weights path")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_model(args.data_dir, args.weights_path, args.num_classes, args.batch_size, device)
