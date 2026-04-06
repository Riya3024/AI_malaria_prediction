# cnn_model.py

import os
from PIL import Image, ImageFile
import torch
import torchvision
from torchvision import transforms
from torch import nn, optim

# Fix for truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset path
dataset_dir = "../uploads"

# Function to check if image is valid
def is_valid_image(path):
    try:
        img = Image.open(path)
        img.verify()
        return True
    except:
        return False

# Step 1: Clean corrupted images
def clean_dataset(dataset_dir):
    deleted_count = 0
    for class_name in os.listdir(dataset_dir):
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            path = os.path.join(class_dir, fname)
            if not is_valid_image(path):
                print(f"Deleting corrupted image: {path}")
                os.remove(path)
                deleted_count += 1
    print(f"Dataset cleanup complete ✅ Deleted {deleted_count} corrupted images.")

# Step 2: Image preprocessing & dataset creation
def get_data_loader(dataset_dir, batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])
    dataset = torchvision.datasets.ImageFolder(dataset_dir, transform=transform)
    print(f"Classes: {dataset.classes}")
    print(f"Total images: {len(dataset)}")
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    return loader, dataset.classes

# Step 3: Build model
def build_model(num_classes=2):
    model = torchvision.models.resnet18(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    return model

# Step 4: Training loop
def train_model(model, loader, epochs=3, lr=0.001):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} Loss: {total_loss:.4f}")
    return model

# Step 5: Save model
def save_model(model, path="malaria_cnn.pth"):
    torch.save(model.state_dict(), path)
    print(f"Training complete ✅ Model saved as '{path}'")

# Main function to run everything
def main():
    clean_dataset(dataset_dir)
    loader, classes = get_data_loader(dataset_dir)
    model = build_model(num_classes=len(classes))
    trained_model = train_model(model, loader)
    save_model(trained_model)

# Ensures the code only runs when executing this file directly
if __name__ == "__main__":
    main()