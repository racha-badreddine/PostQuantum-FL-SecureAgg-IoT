import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from model import ECGModel
from dataset import load_mitbih


def build_class_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float()
    counts = torch.clamp(counts, min=1.0)
    weights = counts.sum() / (num_classes * counts)
    # Cap the maximum weight to prevent minority classes from destroying precision
    weights = torch.clamp(weights, max=10.0)
    return weights


def load_class_names(processed_dir: str = "data/processed") -> list[str]:
    class_path = f"{processed_dir}/class_names.npy"
    try:
        names = np.load(class_path)
        return [str(name) for name in names.tolist()]
    except FileNotFoundError:
        return ["N", "S", "V"]

def train():
    X_train, X_test, y_train, y_test = load_mitbih()

    # Ensure the dataset matches our 3-class model.
    class_names = load_class_names()
    if len(class_names) != 3 or y_train.max() >= 3:
        raise RuntimeError(
            "Dataset contains more than 3 classes! You must run 'python src/preprocess.py' first to regenerate the 3-class dataset."
        )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64)

    model = ECGModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    class_weights = build_class_weights(y_train, num_classes=3)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    # Training loop
    for epoch in range(20):
        model.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    # Evaluation
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            all_preds.append(predicted.cpu())
            all_targets.append(y_batch.cpu())

    print(f"Accuracy: {100 * correct / total:.2f}%")

    y_true = torch.cat(all_targets).numpy()
    y_pred = torch.cat(all_preds).numpy()
    class_names = load_class_names()

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))))

if __name__ == "__main__":
    train()