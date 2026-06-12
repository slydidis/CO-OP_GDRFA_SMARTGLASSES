import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, models, transforms


DATASET_ROOT = os.path.join("Dataset")
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2
MODEL_OUTPUT_PATH = "bag_attendance_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_ATTENDED = "People_with_suitcases"
CLASS_ABANDONED = "Suitcase1"


class _TwoClassBagDataset(Dataset):
    """ImageFolder over Dataset/ but only People_with_suitcases + Suitcase1 (ignores e.g. suitcase/)."""

    def __init__(self, base: datasets.ImageFolder):
        self.base = base
        for name in (CLASS_ATTENDED, CLASS_ABANDONED):
            if name not in base.class_to_idx:
                raise ValueError(
                    f"Missing class folder '{name}' under {DATASET_ROOT}. "
                    f"Found: {base.classes}"
                )
        idx_att = base.class_to_idx[CLASS_ATTENDED]
        idx_ab = base.class_to_idx[CLASS_ABANDONED]
        self._indices = [
            i
            for i, t in enumerate(base.targets)
            if t in (idx_att, idx_ab)
        ]
        self._remap = {idx_att: 0, idx_ab: 1}

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, i: int):
        x, y_old = self.base[self._indices[i]]
        return x, self._remap[y_old]


def get_dataloaders() -> Tuple[DataLoader, DataLoader]:
    if not os.path.isdir(DATASET_ROOT):
        raise FileNotFoundError(
            f"Dataset root '{DATASET_ROOT}' not found. "
            "Expected subfolders 'People_with_suitcases' and 'Suitcase1'."
        )

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    base = datasets.ImageFolder(root=DATASET_ROOT, transform=transform)
    full_dataset = _TwoClassBagDataset(base)

    print(
        f"Training on 2 classes: "
        f"{CLASS_ATTENDED} -> 0 attended (green / no red flag), "
        f"{CLASS_ABANDONED} -> 1 abandoned (red flag) | "
        f"samples={len(full_dataset)} (folder 'suitcase/' ignored if present)"
    )
    dataset_size = len(full_dataset)
    val_size = int(VAL_SPLIT * dataset_size)
    train_size = dataset_size - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    nw = 0 if os.name == "nt" else 2
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=nw
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=nw
    )

    return train_loader, val_loader


def build_model(num_classes: int = 2) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )

    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
) -> float:
    model.train()
    running_loss = 0.0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        if batch_idx % 10 == 0:
            print(f"Epoch [{epoch}] Batch [{batch_idx}] Loss: {loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == targets).item()

    epoch_loss = running_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return epoch_loss, accuracy


def main() -> None:
    train_loader, val_loader = get_dataloaders()

    model = build_model(num_classes=2)
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

    best_val_acc = -1.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(
            f"Epoch [{epoch}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} ({100.0 * val_acc:.2f}%)"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": ["attended", "abandoned"],
                    "dataset_classes": [CLASS_ATTENDED, CLASS_ABANDONED],
                },
                MODEL_OUTPUT_PATH,
            )
            print(f"New best model saved with val_acc={val_acc:.4f}")

    final_val_acc: Optional[float] = None
    final_train_acc: Optional[float] = None
    if os.path.isfile(MODEL_OUTPUT_PATH):
        ckpt = torch.load(MODEL_OUTPUT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        _, final_val_acc = evaluate(model, val_loader, criterion)
        _, final_train_acc = evaluate(model, train_loader, criterion)

    print()
    print("=" * 60)
    print("TRAINING FINISHED - ACCURACY SUMMARY")
    print("=" * 60)
    print(f"  Best validation accuracy:  {best_val_acc:.4f}  ({100.0 * best_val_acc:.2f}%)")
    if final_val_acc is not None and final_train_acc is not None:
        print(f"  Final val (best weights):  {final_val_acc:.4f}  ({100.0 * final_val_acc:.2f}%)")
        print(f"  Train acc (best weights):  {final_train_acc:.4f}  ({100.0 * final_train_acc:.2f}%)")
    else:
        print("  (No checkpoint saved — val accuracy never improved; train longer or check data.)")
    print()
    print("  Labels: People_with_suitcases -> attended (green), Suitcase1 -> red flag")
    print(f"  Model file: {os.path.abspath(MODEL_OUTPUT_PATH)}")
    print("=" * 60)


if __name__ == "__main__":
    main()

