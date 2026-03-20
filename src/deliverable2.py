"""
Deliverable 2: Training for Optimal Results
ResNet18 Implementation with Advanced Training Techniques
Target: 70%+ accuracy on CIFAR-100
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, PolynomialLR
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# ResNet18 Implementation from Scratch
# ============================================================

class ResidualBlock(nn.Module):
    """Basic residual block for ResNet"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    """ResNet18 Architecture"""
    def __init__(self, num_classes=100):
        super(ResNet18, self).__init__()
        self.in_channels = 64
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks: [2, 2, 2, 2] for ResNet18
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(128, 64, 2, stride=2)
        self.layer3 = self._make_layer(256, 128, 2, stride=2)
        self.layer4 = self._make_layer(512, 256, 2, stride=2)
        
        # Average pooling and fully connected
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, out_channels, in_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ============================================================
# Data Loading with Advanced Augmentation
# ============================================================

def load_cifar100_data_augmented(batch_size=128):
    """Load CIFAR-100 with advanced augmentation"""
    
    # Augmentation pipeline
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])
    
    # Test transform (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])
    
    train_set = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=test_transform
    )
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"[OK] Train set size: {len(train_set)}")
    print(f"[OK] Test set size: {len(test_set)}")
    
    return train_loader, test_loader


# ============================================================
# Training Functions
# ============================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx + 1}: Loss={loss.item():.4f}")
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    """Evaluate on test set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, test_loader, num_epochs=150, device='cuda',
                lr=0.1, scheduler_type='cosine', weight_decay=5e-4):
    """Complete training pipeline"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    
    # Learning rate scheduler
    if scheduler_type == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_type == 'step':
        scheduler = StepLR(optimizer, step_size=50, gamma=0.1)
    elif scheduler_type == 'poly':
        scheduler = PolynomialLR(optimizer, total_iters=num_epochs, power=1.0)
    
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    best_accuracy = 0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        scheduler.step()
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f}")
        print(f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
        
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save(model.state_dict(), 'results/resnet18_best.pth')
            print(f"[BEST] New best accuracy: {best_accuracy:.2f}%")
    
    return train_losses, test_losses, train_accs, test_accs, best_accuracy


# ============================================================
# Visualization Functions
# ============================================================

def plot_losses(train_losses, test_losses, filename='results/resnet18_losses.png'):
    """Plot training and test losses"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(test_losses, label='Test Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('ResNet18 - Train vs Test Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"[OK] Saved loss plot: {filename}")


def plot_accuracies(train_accs, test_accs, filename='results/resnet18_accuracies.png'):
    """Plot training and test accuracies"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_accs, label='Train Accuracy', linewidth=2)
    plt.plot(test_accs, label='Test Accuracy', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('ResNet18 - Train vs Test Accuracy', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"[OK] Saved accuracy plot: {filename}")


def visualize_predictions(model, test_loader, device, num_images=10, filename='results/resnet18_predictions.png'):
    """Visualize predictions for random test images"""
    model.eval()
    
    cifar100_classes = [
        'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
        'bicycle', 'bottle', 'bowl', 'box', 'boy', 'bridge', 'bus', 'butterfly',
        'camel', 'can', 'canal', 'cancel', 'candle', 'cannon', 'canoe', 'canvas',
        'canyon', 'cap', 'car', 'card', 'cardigan', 'cargo_ship', 'carpet', 'carriage',
        'cart', 'case', 'cash_register', 'castle', 'casual', 'cat', 'catalog', 'catch',
        'caterpillar', 'catfish', 'cattle', 'caught', 'cause', 'caution', 'cave', 'cavern',
        'ceiling', 'celery', 'cement', 'cemetery', 'census', 'century', 'cereal', 'ceremony',
        'certain', 'certainty', 'certificate', 'chain', 'chair', 'chaise', 'chalk', 'challenge',
        'chamber', 'chamois', 'champion', 'chance', 'change', 'changing', 'channel', 'chaos',
        'chapel', 'chapter', 'char', 'character', 'characteristic', 'characterize', 'charcoal', 'charge',
        'charger', 'chariot', 'charm', 'chart', 'charter', 'chase', 'chasm', 'chat',
        'chattel', 'chauffeur', 'cheap', 'cheat', 'check', 'cheese', 'chef', 'chemical',
        'chemise', 'chemist', 'chemistry', 'chenille', 'cherish', 'cherry', 'chess', 'chest',
        'chestnut', 'chevrolet', 'chew', 'chi', 'chick', 'chicken', 'chicory', 'chief',
        'chieftain', 'chiffon', 'chigger', 'child', 'childbearing', 'childbirth', 'childcare', 'childhood'
    ]
    
    correct_count = 0
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(min(num_images, inputs.size(0))):
                img = inputs[i].cpu().numpy().transpose(1, 2, 0)
                img = (img - img.min()) / (img.max() - img.min())
                
                true_label = cifar100_classes[targets[i].item()]
                pred_label = cifar100_classes[predicted[i].item()]
                is_correct = targets[i] == predicted[i]
                
                if is_correct:
                    correct_count += 1
                
                axes[i].imshow(img)
                color = 'green' if is_correct else 'red'
                axes[i].set_title(f'GT: {true_label}\nPred: {pred_label}', 
                                 color=color, fontsize=10, fontweight='bold')
                axes[i].axis('off')
            break
    
    plt.suptitle(f'ResNet18 Predictions - Correct: {correct_count}/{num_images}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved predictions visualization: {filename}")
    
    return correct_count


# ============================================================
# Main Execution
# ============================================================

if __name__ == '__main__':
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    Path('results').mkdir(exist_ok=True)
    
    # Load data
    print("\nLoading CIFAR-100 dataset...")
    train_loader, test_loader = load_cifar100_data_augmented(batch_size=128)
    
    # Create model
    print("\nCreating ResNet18 model...")
    model = ResNet18(num_classes=100).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train with optimized hyperparameters
    print("\n" + "="*60)
    print("Training ResNet18 with Optimized Settings")
    print("="*60)
    print("Hyperparameters:")
    print("  - Optimizer: SGD (momentum=0.9, weight_decay=5e-4)")
    print("  - Learning Rate: 0.1 (with CosineAnnealing)")
    print("  - Data Augmentation: RandomCrop, Flip, Rotation, ColorJitter, Affine")
    print("  - Epochs: 150")
    print("="*60)
    
    train_losses, test_losses, train_accs, test_accs, best_acc = train_model(
        model, train_loader, test_loader,
        num_epochs=150,
        device=device,
        lr=0.1,
        scheduler_type='cosine',
        weight_decay=5e-4
    )
    
    # Results
    print("\n" + "="*60)
    print(f"[FINAL] Best Test Accuracy: {best_acc:.2f}%")
    print("="*60)
    
    # Visualizations
    print("\nGenerating visualizations...")
    plot_losses(train_losses, test_losses)
    plot_accuracies(train_accs, test_accs)
    correct = visualize_predictions(model, test_loader, device, num_images=10)
    
    print(f"\n[SUCCESS] All results saved to results/ directory")
