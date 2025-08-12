import os
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from albumentations import Compose, Normalize, Resize
from albumentations import RandomResizedCrop, HorizontalFlip, VerticalFlip, RandomBrightnessContrast
from albumentations.pytorch import ToTensorV2
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import tqdm
import numpy as np
from PIL import Image
import time
import csv
import json
from collections import Counter

DEFAULT_DINO_VARIANT = "dinov2_vitb14"  # Default DINOv2 variant

# ---------------------------
# Utilities (unchanged)
# ---------------------------

def ensure_folder(folder):
    if not os.path.exists(folder):
        print(f"Folder '{folder}' does not exist. Creating...")
        os.makedirs(folder)

def seed_torch(seed=777):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def initialize_csv_logger(file_path):
    header = ["epoch", "time", "val_loss", "val_accuracy", "train_loss", "train_accuracy"]
    with open(file_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)

def log_epoch_to_csv(file_path, epoch, epoch_time, train_loss, train_accuracy, val_loss, val_accuracy):
    with open(file_path, mode='a', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([epoch, epoch_time, val_loss, val_accuracy, train_loss, train_accuracy])

def get_transforms(data):
    width, height = 224, 224
    if data == 'train':
        return Compose([
            RandomResizedCrop(height, width, scale=(0.8, 1.0)),
            HorizontalFlip(p=0.5),
            VerticalFlip(p=0.5),
            RandomBrightnessContrast(p=0.2),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    elif data == 'valid':
        return Compose([
            Resize(height, width),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        raise ValueError("Unknown data mode requested (only 'train' or 'valid' allowed).")

class FungiDataset(Dataset):
    def __init__(self, df, path, transform=None):
        self.df = df
        self.transform = transform
        self.path = path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        file_path = self.df['filename_index'].values[idx]
        label = self.df['taxonID_index'].values[idx]
        if pd.isnull(label):
            label = -1
        else:
            label = int(label)

        with Image.open(os.path.join(self.path, file_path)) as img:
            image = img.convert('RGB')
        image = np.array(image)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, label, file_path

# ---------------------------
# Focal Loss
# ---------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification with logits.
    - alpha: None, float scalar, or 1D tensor of shape [num_classes] (class weights)
    - gamma: focusing parameter (default 2.0)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is None or isinstance(alpha, float):
            self.register_buffer("alpha", torch.tensor(alpha if alpha is not None else 1.0, dtype=torch.float))
            self.alpha_is_tensor = False
        else:
            alpha = torch.as_tensor(alpha, dtype=torch.float)
            self.register_buffer("alpha", alpha)
            self.alpha_is_tensor = True

    def forward(self, logits, target):
        # Cross-entropy per-sample without reduction; pass class weights if alpha is tensor
        if self.alpha_is_tensor:
            ce = F.cross_entropy(logits, target, reduction="none", weight=self.alpha)
            # Note: weight already applied inside CE for class balancing
            pt = torch.exp(-ce)  # pt = softmax(logits)[range(B), target]
            loss = (1 - pt) ** self.gamma * ce
        else:
            ce = F.cross_entropy(logits, target, reduction="none")
            pt = torch.exp(-ce)
            loss = self.alpha * (1 - pt) ** self.gamma * ce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

def make_class_weights_from_counts(train_labels, num_classes):
    """
    Create inverse-frequency class weights sized [num_classes].
    Assumes labels are in [0, num_classes-1]. If that's not guaranteed in your CSV,
    remap labels before training.
    """
    counts = Counter(train_labels)
    # Avoid zero division; add small epsilon
    eps = 1e-6
    weights = torch.zeros(num_classes, dtype=torch.float)
    total = sum(counts.values())
    for c in range(num_classes):
        # inverse freq: total / count
        cnt = counts.get(c, 0)
        weights[c] = total / (cnt + eps)
    # Normalize so mean weight ~ 1.0 (helps optimizer stability)
    weights = weights * (num_classes / weights.sum().clamp(min=eps))
    return weights

# ---------------------------
# DINOv2 backbone + linear head
# ---------------------------

class DinoV2Classifier(nn.Module):
    def __init__(self, num_classes: int, variant: str = DEFAULT_DINO_VARIANT, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', variant)
        embed_dim = getattr(self.backbone, "embed_dim", None)
        if embed_dim is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224)
                out = self._forward_backbone(dummy)
                embed_dim = out.shape[-1]
        self.head = nn.Linear(embed_dim, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        else:
            # only allow last two layers to be trainable
            for name, param in self.backbone.named_parameters():
                if "head" not in name and "norm" not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True

    def _forward_backbone(self, x):
        out = self.backbone(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if isinstance(out, dict):
            for k in ("x", "embedding", "feat", "features"):
                if k in out:
                    out = out[k]
                    break
            if isinstance(out, dict):
                out = next(v for v in out.values() if isinstance(v, torch.Tensor))
        return out

    def forward(self, x):
        feats = self._forward_backbone(x)
        return self.head(feats)

# ---------------------------
# Training
# ---------------------------

def train_fungi_network(data_file, image_path, checkpoint_dir,
                        dinov2_variant=DEFAULT_DINO_VARIANT,
                        freeze_backbone=True,
                        max_epochs=100,
                        batch_size=32,
                        lr_head=1e-3,
                        lr_backbone=5e-6,
                        use_focal_loss=True,
                        focal_gamma=2.0,
                        use_class_balancing=True,
                        alpha_scalar=None):
    """
    Train DINOv2 + linear head with optional Focal Loss (gamma, alpha).
    If use_class_balancing=True, alpha will be inverse-frequency class weights from the train split.
    """
    ensure_folder(checkpoint_dir)
    csv_file_path = os.path.join(checkpoint_dir, 'train.csv')
    initialize_csv_logger(csv_file_path)

    # Load metadata and split
    df = pd.read_csv(data_file)
    train_df = df[df['filename_index'].str.startswith('fungi_train')]
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    print('Training size', len(train_df))
    print('Validation size', len(val_df))

    # Number of classes
    classes_in_train = sorted([int(x) for x in train_df['taxonID_index'].dropna().unique()])
    num_classes = len(classes_in_train)
    print('Num classes:', num_classes)

    # DataLoaders
    train_dataset = FungiDataset(train_df, image_path, transform=get_transforms(data='train'))
    valid_dataset = FungiDataset(val_df, image_path, transform=get_transforms(data='valid'))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DinoV2Classifier(num_classes=num_classes, variant=dinov2_variant, freeze_backbone=freeze_backbone)
    model.to(device)

    # Optimizer
    if freeze_backbone:
        params = [{"params": model.head.parameters(), "lr": lr_head}]
    else:
        params = [
            {"params": (p for n, p in model.named_parameters() if n.startswith("backbone")), "lr": lr_backbone},
            {"params": model.head.parameters(), "lr": lr_head},
        ]
    optimizer = Adam(params)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.9, patience=1, eps=1e-6)

    # ----- Focal loss config -----
    # alpha handling: either scalar, per-class weights, or None
    alpha_tensor = None
    if use_focal_loss and use_class_balancing:
        # Assumes labels are in [0..num_classes-1]. If not, remap before training.
        train_labels = [int(y) for y in train_df['taxonID_index'].dropna().values]
        alpha_tensor = make_class_weights_from_counts(train_labels, num_classes).to(device)
        print("Using class-balanced alpha for Focal Loss.")
    elif use_focal_loss and alpha_scalar is not None:
        print(f"Using scalar alpha={alpha_scalar} for Focal Loss.")

    if use_focal_loss:
        criterion = FocalLoss(alpha=alpha_tensor if alpha_tensor is not None else alpha_scalar,
                              gamma=focal_gamma, reduction="mean")
    else:
        # fallback to standard CE
        weight = alpha_tensor if use_class_balancing else None
        criterion = nn.CrossEntropyLoss(weight=weight)

    # Early stopping
    patience = 10
    patience_counter = 0
    best_loss = np.inf
    best_accuracy = 0.0

    # Save training config
    config_path = os.path.join(checkpoint_dir, "train_config.json")
    with open(config_path, "w") as f:
        json.dump({
            "dinov2_variant": dinov2_variant,
            "freeze_backbone": freeze_backbone,
            "num_classes": num_classes,
            "lr_head": lr_head,
            "lr_backbone": lr_backbone,
            "use_focal_loss": use_focal_loss,
            "focal_gamma": focal_gamma,
            "use_class_balancing": use_class_balancing,
            "alpha_scalar": alpha_scalar
        }, f, indent=2)
    print(f"Saved training config to {config_path}")

    # Training loop
    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        total_correct_train = 0
        total_train_samples = 0
        epoch_start_time = time.time()

        for batch_idx, (images, labels, _) in enumerate(tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}")):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            total_correct_train += (outputs.argmax(1) == labels).sum().item()
            total_train_samples += labels.size(0)

        train_accuracy = total_correct_train / total_train_samples
        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        total_correct_val = 0
        total_val_samples = 0
        with torch.no_grad():
            for images, labels, _ in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                total_correct_val += (outputs.argmax(1) == labels).sum().item()
                total_val_samples += labels.size(0)

        val_accuracy = total_correct_val / total_val_samples
        avg_val_loss = val_loss / len(valid_loader)

        # Step scheduler on val loss
        scheduler.step(avg_val_loss)

        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch + 1} Summary: "
              f"Train Loss = {avg_train_loss:.4f}, Train Accuracy = {train_accuracy:.4f}, "
              f"Val Loss = {avg_val_loss:.4f}, Val Accuracy = {val_accuracy:.4f}, "
              f"Epoch Time = {epoch_time:.2f} seconds")

        # Log CSV
        log_epoch_to_csv(csv_file_path, epoch + 1, epoch_time, avg_train_loss, train_accuracy, avg_val_loss, val_accuracy)

        # Save best by accuracy
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "state_dict": model.state_dict(),
                "dinov2_variant": dinov2_variant,
                "num_classes": num_classes,
                "freeze_backbone": freeze_backbone
            }, os.path.join(checkpoint_dir, "best_accuracy.pth"))
            print(f"Epoch {epoch + 1}: Best accuracy updated to {best_accuracy:.4f}")

        # Save best by loss + early stopping
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save({
                "state_dict": model.state_dict(),
                "dinov2_variant": dinov2_variant,
                "num_classes": num_classes,
                "freeze_backbone": freeze_backbone
            }, os.path.join(checkpoint_dir, "best_loss.pth"))
            print(f"Epoch {epoch + 1}: Best loss updated to {best_loss:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered. No improvement in validation loss for {patience} epochs.")
                break

# ---------------------------
# Evaluation on test (unchanged)
# ---------------------------

def evaluate_network_on_test_set(data_file, image_path, checkpoint_dir, session_name):
    ensure_folder(checkpoint_dir)

    best_trained_model = os.path.join(checkpoint_dir, "best_accuracy.pth")
    output_csv_path = os.path.join(checkpoint_dir, "test_predictions.csv")
    config_path = os.path.join(checkpoint_dir, "train_config.json")

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
        dinov2_variant = cfg.get("dinov2_variant", DEFAULT_DINO_VARIANT)
        num_classes = int(cfg.get("num_classes", 183))
        freeze_backbone = bool(cfg.get("freeze_backbone", True))
    else:
        print("WARNING: train_config.json not found; using defaults.")
        dinov2_variant = DEFAULT_DINO_VARIANT
        num_classes = 183
        freeze_backbone = True

    df = pd.read_csv(data_file)
    test_df = df[df['filename_index'].str.startswith('fungi_test')]
    test_dataset = FungiDataset(test_df, image_path, transform=get_transforms(data='valid'))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DinoV2Classifier(num_classes=num_classes, variant=dinov2_variant, freeze_backbone=freeze_backbone)
    ckpt = torch.load(best_trained_model, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    results = []
    model.eval()
    
    # compute accuracy, precision, recall and f1-score on test set
    print("Evaluating on test set...")

    with torch.no_grad():
        for images, labels, filenames in tqdm.tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images).argmax(1).cpu().numpy()
            results.extend(zip(filenames, outputs))

    # Save results to CSV
    with open(output_csv_path, mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([session_name])
        writer.writerows(results)
    print(f"Results saved to {output_csv_path}")

    # compute accuracy, precision, recall and f1-score
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    true_labels = test_df['taxonID_index'].dropna().astype(int).values
    pred_labels = [r[1] for r in results]

    accuracy = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, average='weighted', zero_division=0)
    recall = recall_score(true_labels, pred_labels, average='weighted', zero_division=0)
    f1 = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)

    print(f"Test set evaluation: Accuracy={accuracy:.4f}, Precision={precision:.4f}, "
          f"Recall={recall:.4f}, F1-score={f1:.4f}")

    # Save evaluation metrics to a JSON file
    eval_metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
    eval_metrics_path = os.path.join(checkpoint_dir, "evaluation_metrics.json")

    with open(eval_metrics_path, "w") as f:
        json.dump(eval_metrics, f)
    print(f"Evaluation metrics saved to {eval_metrics_path}")

# ---------------------------
# Main
# ---------------------------

if __name__ == "__main__":
    seed_torch(777)

    image_path = '/home/joao/workspace/MultimodalDataChallenge2025/FungiImages/'
    data_file  = '/home/joao/workspace/MultimodalDataChallenge2025/FungiImages/metadata.csv'
    session = "DINOv2_focal_frozen"
    checkpoint_dir = os.path.join(f"/home/joao/workspace/MultimodalDataChallenge2025/results/{session}/")

    train_fungi_network(
        data_file=data_file,
        image_path=image_path,
        checkpoint_dir=checkpoint_dir,
        dinov2_variant="dinov2_vitb14",
        freeze_backbone=True,
        max_epochs=100,
        batch_size=32,
        lr_head=1e-3,
        lr_backbone=5e-6,
        use_focal_loss=True,          # <= turn on focal loss
        focal_gamma=2.0,              # common default
        use_class_balancing=True,     # builds per-class alpha from train split
        alpha_scalar=None           # or set a float like 0.25 if you prefer scalar alpha
    )

    evaluate_network_on_test_set(data_file, image_path, checkpoint_dir, session)
