import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from model import ECGModel
from dataset import load_mitbih


def load_class_names(processed_dir: str = "data/processed") -> list[str]:
    class_path = f"{processed_dir}/class_names.npy"
    try:
        names = np.load(class_path)
        return [str(name) for name in names.tolist()]
    except FileNotFoundError:
        return ["N", "S", "V", "F", "Q"]

def train():
    X_train, X_test, y_train, y_test = load_mitbih()

    # Ensure the dataset matches our 5-class model.
    class_names = load_class_names()
    if len(class_names) != 5:
        raise RuntimeError(
            "Dataset does not contain 5 classes! You must run 'python src/preprocess.py' first to regenerate the 5-class dataset."
        )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Calculate smoothed sample weights for oversampling.
    # Pure inverse frequency causes extreme overfitting on rare classes (F, Q).
    # Square root smoothing balances the exposure without blind memorization.
    class_counts = torch.bincount(y_train, minlength=5)
    class_counts = torch.clamp(class_counts, min=1)
    class_weights = 1.0 / torch.sqrt(class_counts.float())
    sample_weights = class_weights[y_train]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, sampler=sampler)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64)

    model = ECGModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # We remove class weights from the loss function because the WeightedRandomSampler 
    # already balances the batches perfectly. Using both would overcompensate.
    criterion = torch.nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    # Training loop
    for epoch in range(30):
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