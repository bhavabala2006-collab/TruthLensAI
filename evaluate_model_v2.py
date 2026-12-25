
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from train_model_v2 import TruthLensCNNv2

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

checkpoint = torch.load(
    "models/truthlens_model_v2.pth",
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

if classes != test_dataset.classes:
    raise ValueError("Class order mismatch!")

model = TruthLensCNNv2().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:

        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.tolist())

accuracy = accuracy_score(y_true, y_pred)

print("\n========== TRUTHLENS AI V2 ==========")
print("Testing Images:", len(test_dataset))
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=classes,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nV2 Evaluation Completed!")
