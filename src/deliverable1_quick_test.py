"""
Quick Test Version: Trains for fewer epochs to verify code works
This helps us test before running the full 100-epoch training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from mytorch import MyConv2D, MyMaxPool2D
import os

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create results directory
os.makedirs("results", exist_ok=True)

# ============================================================================
# 1. DATA LOADING
# ============================================================================

def load_cifar100_data(batch_size=128):
    """Load CIFAR-100 training and test data"""
    print("\nLoading CIFAR-100 dataset...")
    
    # Data normalization transforms
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])
    
    # Download and load datasets (set root to './data')
    try:
        train_dataset = datasets.CIFAR100(
            root='./data', train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR100(
            root='./data', train=False, download=True, transform=transform_test
        )
    except Exception as e:
        print(f"Error downloading CIFAR-100: {e}")
        print("Trying alternative download path...")
        train_dataset = datasets.CIFAR100(
            root='/tmp/cifar100', train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR100(
            root='/tmp/cifar100', train=False, download=True, transform=transform_test
        )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    print(f"✓ Train set size: {len(train_dataset)}")
    print(f"✓ Test set size: {len(test_dataset)}")
    
    return train_loader, test_loader, train_dataset


# ============================================================================
# 2. MODEL DEFINITIONS
# ============================================================================

class FCNN(nn.Module):
    """Fully Connected Neural Network for CIFAR-100 classification"""
    
    def __init__(self, num_classes=100):
        super().__init__()
        # CIFAR-100 images are 3x32x32 = 3072 features
        self.fc1 = nn.Linear(3072, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, num_classes)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.batch_norm1 = nn.BatchNorm1d(1024)
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.batch_norm3 = nn.BatchNorm1d(256)
    
    def forward(self, x):
        # Flatten the image
        x = x.view(x.size(0), -1)
        
        # Pass through fully connected layers with ReLU and dropout
        x = self.relu(self.batch_norm1(self.fc1(x)))
        x = self.dropout(x)
        
        x = self.relu(self.batch_norm2(self.fc2(x)))
        x = self.dropout(x)
        
        x = self.relu(self.batch_norm3(self.fc3(x)))
        x = self.dropout(x)
        
        x = self.fc4(x)
        return x


class CNN(nn.Module):
    """CNN using custom Conv2D and MaxPool2D layers"""
    
    def __init__(self, num_classes=100):
        super().__init__()
        
        # Block 1: 3 -> 32 channels
        self.conv1 = MyConv2D(3, 32, kernel_size=3, stride=1, padding=1)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.pool1 = MyMaxPool2D(kernel_size=2, stride=2)
        
        # Block 2: 32 -> 64 channels
        self.conv2 = MyConv2D(32, 64, kernel_size=3, stride=1, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.pool2 = MyMaxPool2D(kernel_size=2, stride=2)
        
        # Block 3: 64 -> 128 channels
        self.conv3 = MyConv2D(64, 128, kernel_size=3, stride=1, padding=1)
        self.batch_norm3 = nn.BatchNorm2d(128)
        self.pool3 = MyMaxPool2D(kernel_size=2, stride=2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.batch_norm_fc = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, num_classes)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = x.to(device)
        
        # Block 1
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.pool1(x)
        
        # Block 2
        x = self.relu(self.batch_norm2(self.conv2(x)))
        x = self.pool2(x)
        
        # Block 3
        x = self.relu(self.batch_norm3(self.conv3(x)))
        x = self.pool3(x)
        
        # Flatten and fully connected
        x = x.view(x.size(0), -1)
        x = self.relu(self.batch_norm_fc(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


# ============================================================================
# 3. TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        
        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx + 1}: Loss={loss.item():.4f}", end="\r")
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    """Evaluate on test set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, test_loader, model_name, num_epochs=20, lr=0.001):
    """Complete training pipeline"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    best_acc = 0
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | "
              f"Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
    
    print(f"\n✓ {model_name} - Best Test Accuracy: {best_acc:.2f}%")
    
    return model, train_losses, test_losses, train_accs, test_accs, best_acc


# ============================================================================
# 4. VISUALIZATION
# ============================================================================

def plot_losses(train_losses, test_losses, model_name):
    """Plot train and test losses"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', marker='o', markersize=3, alpha=0.7)
    plt.plot(test_losses, label='Test Loss', marker='s', markersize=3, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{model_name}: Train vs Test Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/{model_name.lower()}_losses.png', dpi=150)
    print(f"✓ Saved {model_name} loss plot")
    plt.close()


def plot_accuracies(train_accs, test_accs, model_name):
    """Plot train and test accuracies"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_accs, label='Train Accuracy', marker='o', markersize=3, alpha=0.7)
    plt.plot(test_accs, label='Test Accuracy', marker='s', markersize=3, alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title(f'{model_name}: Train vs Test Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/{model_name.lower()}_accuracies.png', dpi=150)
    print(f"✓ Saved {model_name} accuracy plot")
    plt.close()


def visualize_predictions(model, test_loader, test_dataset, model_name, num_images=5):
    """Visualize predictions on random test images"""
    model.eval()
    
    # Get random indices
    indices = np.random.choice(len(test_dataset), num_images, replace=False)
    
    # Get the images and labels
    images = []
    labels = []
    predictions = []
    
    with torch.no_grad():
        for idx in indices:
            image, label = test_dataset[idx]
            images.append(image)
            labels.append(label)
            
            # Get prediction
            image_batch = image.unsqueeze(0).to(device)
            output = model(image_batch)
            pred = output.argmax(1).item()
            predictions.append(pred)
    
    # Plot
    fig, axes = plt.subplots(1, num_images, figsize=(15, 3))
    
    for i in range(num_images):
        ax = axes[i]
        
        # Denormalize the image for display
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = img * np.array([0.2675, 0.2565, 0.2761]) + np.array([0.5071, 0.4867, 0.4408])
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        ax.set_title(f"GT: {labels[i]}\nPred: {predictions[i]}", fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'results/{model_name.lower()}_predictions.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved {model_name} prediction visualization")
    plt.close()


# ============================================================================
# 5. MAIN EXECUTION
# ============================================================================

def main():
    # Load data
    batch_size = 128
    train_loader, test_loader, test_dataset = load_cifar100_data(batch_size=batch_size)
    
    # Train FCNN
    fcnn = FCNN(num_classes=100).to(device)
    fcnn, fcnn_train_losses, fcnn_test_losses, fcnn_train_accs, fcnn_test_accs, fcnn_best_acc = \
        train_model(fcnn, train_loader, test_loader, "FCNN", num_epochs=20, lr=0.001)
    
    # Plot FCNN results
    plot_losses(fcnn_train_losses, fcnn_test_losses, "FCNN")
    plot_accuracies(fcnn_train_accs, fcnn_test_accs, "FCNN")
    visualize_predictions(fcnn, test_loader, test_dataset, "FCNN", num_images=5)
    
    # Train CNN
    cnn = CNN(num_classes=100).to(device)
    cnn, cnn_train_losses, cnn_test_losses, cnn_train_accs, cnn_test_accs, cnn_best_acc = \
        train_model(cnn, train_loader, test_loader, "CNN", num_epochs=20, lr=0.001)
    
    # Plot CNN results
    plot_losses(cnn_train_losses, cnn_test_losses, "CNN")
    plot_accuracies(cnn_train_accs, cnn_test_accs, "CNN")
    visualize_predictions(cnn, test_loader, test_dataset, "CNN", num_images=5)
    
    # Summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"FCNN - Best Test Accuracy: {fcnn_best_acc:.2f}%")
    print(f"CNN  - Best Test Accuracy: {cnn_best_acc:.2f}%")
    print(f"Improvement: {cnn_best_acc - fcnn_best_acc:.2f}%")
    print(f"{'='*60}\n")
    
    # Save model checkpoints
    torch.save(fcnn.state_dict(), 'results/fcnn_model.pth')
    torch.save(cnn.state_dict(), 'results/cnn_model.pth')
    print("✓ Model checkpoints saved")


if __name__ == "__main__":
    main()
