
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Device
device = torch.device("cpu")

# Same transformations used during training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

# CNN Architecture
class TruthLensCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Load test dataset
test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)

# Load checkpoint
checkpoint = torch.load(
    "models/truthlens_model.pth",
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

if classes != test_dataset.classes:
    raise ValueError("Dataset class order does not match saved model!")

# Load model weights
model = TruthLensCNN().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# Predictions
y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.tolist())

# Evaluation
accuracy = accuracy_score(y_true, y_pred)

print("\n========== TRUTHLENS AI EVALUATION ==========")

print(f"\nTesting Images: {len(test_dataset)}")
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

print("\n========== EVALUATION COMPLETED ==========")

