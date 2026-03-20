"""
Ablation Study: Impact Analysis of Different Training Configurations
Tests multiple combinations of architectures, augmentations, and hyperparameters
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import pandas as pd
from pathlib import Path

# ============================================================
# Baseline Model (Simple CNN from D1 for comparison)
# ============================================================

class SimpleCNN(nn.Module):
    """Baseline CNN from Deliverable 1"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 100)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.pool(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = torch.relu(x)
        x = self.pool(x)
        
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.bn4(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ============================================================
# ResNet18 (same as deliverable2.py)
# ============================================================

class ResidualBlock(nn.Module):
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
    def __init__(self, num_classes=100):
        super(ResNet18, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(128, 64, 2, stride=2)
        self.layer3 = self._make_layer(256, 128, 2, stride=2)
        self.layer4 = self._make_layer(512, 256, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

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
# Data Loading with Different Augmentation Levels
# ============================================================

def get_dataloaders(augmentation_level='basic', batch_size=128):
    """Get dataloaders with different augmentation levels"""
    
    if augmentation_level == 'none':
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])
    elif augmentation_level == 'basic':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])
    elif augmentation_level == 'advanced':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])
    else:
        raise ValueError(f"Unknown augmentation level: {augmentation_level}")
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    ])
    
    train_set = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transform)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader


# ============================================================
# Quick 30-Epoch Training for Ablation Study
# ============================================================

def quick_train(model, train_loader, test_loader, epochs=30, device='cuda', 
                lr=0.1, weight_decay=5e-4, optimizer_type='sgd'):
    """Train for quick evaluation (30 epochs)"""
    
    criterion = nn.CrossEntropyLoss()
    
    if optimizer_type == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    best_test_acc = 0
    
    for epoch in range(epochs):
        # Train
        total_loss = 0
        correct = 0
        total = 0
        
        for inputs, targets in train_loader:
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
        
        train_acc = 100.0 * correct / total
        
        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
        
        test_acc = 100.0 * test_correct / test_total
        best_test_acc = max(best_test_acc, test_acc)
        
        model.train()
        scheduler.step()
    
    return best_test_acc


# ============================================================
# Ablation Study Main Execution
# ============================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    Path('results').mkdir(exist_ok=True)
    
    # Configuration grid for ablation
    configs = {
        'Architecture': ['SimpleCNN', 'ResNet18'],
        'Augmentation': ['none', 'basic', 'advanced'],
        'Optimizer': ['sgd', 'adam'],
        'Learning_Rate': [0.01, 0.1],
    }
    
    results = []
    total_configs = 2 * 3 * 2 * 2
    config_num = 0
    
    print("="*80)
    print("ABLATION STUDY: Testing 24 Configurations (30 epochs each)")
    print("="*80)
    
    # Test all combinations (sample)
    for arch in configs['Architecture']:
        for aug in configs['Augmentation']:
            for opt in configs['Optimizer']:
                for lr in configs['Learning_Rate']:
                    config_num += 1
                    config_name = f"{arch} | Aug:{aug} | Opt:{opt} | LR:{lr}"
                    print(f"\n[{config_num}/{total_configs}] {config_name}")
                    
                    # Create model
                    if arch == 'SimpleCNN':
                        model = SimpleCNN().to(device)
                    else:
                        model = ResNet18().to(device)
                    
                    # Load data
                    train_loader, test_loader = get_dataloaders(aug, batch_size=128)
                    
                    # Train
                    test_acc = quick_train(
                        model, train_loader, test_loader, epochs=30, device=device,
                        lr=lr, weight_decay=5e-4, optimizer_type=opt
                    )
                    
                    results.append({
                        'Architecture': arch,
                        'Augmentation': aug,
                        'Optimizer': opt,
                        'LR': lr,
                        'Test_Accuracy': test_acc
                    })
                    
                    print(f"  → Best Test Accuracy (30 epochs): {test_acc:.2f}%")
    
    # Create results table
    df = pd.DataFrame(results)
    df = df.sort_values('Test_Accuracy', ascending=False)
    
    print("\n" + "="*80)
    print("TOP 10 CONFIGURATIONS")
    print("="*80)
    print(df.head(10).to_string(index=False))
    
    # Save detailed results
    df.to_csv('results/ablation_study_results.csv', index=False)
    print("\n✓ Full results saved to results/ablation_study_results.csv")
    
    # Analysis by component
    print("\n" + "="*80)
    print("COMPONENT-WISE IMPACT ANALYSIS")
    print("="*80)
    
    print("\n1. Architecture Impact:")
    print(df.groupby('Architecture')['Test_Accuracy'].agg(['mean', 'max', 'min']).round(2))
    
    print("\n2. Augmentation Impact:")
    print(df.groupby('Augmentation')['Test_Accuracy'].agg(['mean', 'max', 'min']).round(2))
    
    print("\n3. Optimizer Impact:")
    print(df.groupby('Optimizer')['Test_Accuracy'].agg(['mean', 'max', 'min']).round(2))
    
    print("\n4. Learning Rate Impact:")
    print(df.groupby('LR')['Test_Accuracy'].agg(['mean', 'max', 'min']).round(2))
