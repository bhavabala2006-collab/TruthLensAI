
import copy
import os
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

torch.manual_seed(42)

device = torch.device("cpu")

# Image transformations
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load training data
train_aug = datasets.ImageFolder(
    "dataset/train", transform=train_transform
)

train_val = datasets.ImageFolder(
    "dataset/train", transform=val_transform
)

classes = train_aug.classes

# Split training and validation
train_size = int(0.85 * len(train_aug))
val_size = len(train_aug) - train_size

train_indices, val_indices = torch.utils.data.random_split(
    range(len(train_aug)),
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_dataset = Subset(train_aug, train_indices.indices)
val_dataset = Subset(train_val, val_indices.indices)

train_loader = DataLoader(
    train_dataset, batch_size=8, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=8, shuffle=False
)

print("Classes:", classes)
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))

# Load pretrained ResNet18
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze feature extractor
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 2)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# Training
epochs = 10
best_loss = float("inf")
best_weights = None
patience = 3
wait = 0

for epoch in range(epochs):

    model.train()
    train_loss = 0

    for images, labels in train_loader:

        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_train = train_loss / len(train_loader)
    avg_val = val_loss / len(val_loader)
    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Train Loss: {avg_train:.4f} | "
        f"Val Loss: {avg_val:.4f} | "
        f"Val Accuracy: {accuracy:.2f}%"
    )

    if avg_val < best_loss:
        best_loss = avg_val
        best_weights = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if wait >= patience:
        print("Early stopping activated!")
        break

# Save best model
os.makedirs("models", exist_ok=True)

torch.save({
    "model_state_dict": best_weights,
    "classes": classes,
    "architecture": "ResNet18"
}, "models/truthlens_model_v3.pth")

print("\nTruthLensAI V3 training completed!")
print("Model saved successfully!")
