import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = F.log_softmax(pred, dim=-1)
        
        loss = -log_preds.sum(dim=-1).mean()
        loss = loss * self.smoothing / n_classes
        
        nll = F.nll_loss(log_preds, target, reduction='mean')
        loss = loss + nll * (1 - self.smoothing)
        
        return loss


class AugmentedBirdDataset(Dataset):
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.samples = []
        for class_name in self.classes:
            class_idx = self.class_to_idx[class_name]
            class_dir = self.root_dir / class_name
            images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            
            for img_path in images:
                self.samples.append({
                    'path': img_path,
                    'class': class_name,
                    'label': class_idx
                })
        
        print(f" Found {len(self.samples)} samples across {len(self.classes)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
       
        image = Image.open(sample['path']).convert('RGB')
        
       
        if self.transform:
            image = self.transform(image)
        
        return image, sample['label']


class SingleEfficientNet(nn.Module):
    
    def __init__(self, num_classes=200, pretrained=True):
        super().__init__()
        

        self.backbone = timm.create_model('tf_efficientnetv2_b0', 
                                         pretrained=pretrained, 
                                         num_classes=0, 
                                         global_pool='avg')
        
        feature_dim = 1280
        
       
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
        print(f"\n  Single-Branch EfficientNetV2-B0 Model")
        print(f"   Feature dim: {feature_dim}")
        print(f"   Num classes: {num_classes}")
    
    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print(" Backbone frozen")
    
    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        print(" All layers unfrozen")
    
    def forward(self, x):
        features = self.backbone(x) 
        
        output = self.classifier(features)
        
        return output
    
    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class SingleBranchTrainer:
    def __init__(self, model, device, save_dir):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True, parents=True)
        
        self.history = {
            'phase1': {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []},
            'phase2': {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        }
        
        self.best_val_acc = 0.0
        self.best_model_path = None
        
        total_params, trainable_params = self.model.get_num_params()
        print(f"\n Model Statistics:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
    
    def train_phase1(self, train_loader, val_loader, epochs=15, lr=1e-3, weight_decay=0.01):
        """Phase 1: Frozen backbone, train classifier only"""
        print("\n" + "="*70)
        print("PHASE 1: WARM-UP (Frozen Backbone)")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"Weight Decay: {weight_decay}")
        print(f"Optimizer: AdamW")
        print(f"Loss: CrossEntropy (Label Smoothing: 0.1)")

        self.model.freeze_backbone()
        
        total_params, trainable_params = self.model.get_num_params()
        print(f"\nTrainable Parameters: {trainable_params:,} / {total_params:,}")

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=weight_decay
        )
        
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)

        for epoch in range(1, epochs + 1):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{epochs}")
            print(f"{'='*70}")

            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)

            val_loss, val_acc = self._validate(val_loader, criterion)

            self.history['phase1']['train_loss'].append(train_loss)
            self.history['phase1']['train_acc'].append(train_acc)
            self.history['phase1']['val_loss'].append(val_loss)
            self.history['phase1']['val_acc'].append(val_acc)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.save_dir / f"best_model_phase1_epoch{epoch}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'phase': 1
                }, self.best_model_path)
                print(f"Best model saved: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")
        
        print(f"\nPhase 1 completed! Best Val Acc: {self.best_val_acc:.2f}%")
    
    def train_phase2(self, train_loader, val_loader, epochs=50, lr=5e-6, patience=10):
        """Phase 2: Fine-tune all layers"""
        print("\n" + "="*70)
        print("PHASE 2: FINE-TUNING (All Layers)")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"LR Scheduler: CosineAnnealingLR")
        print(f"Early Stopping: Monitor val_acc, Patience={patience}")

        self.model.unfreeze_all()
        
        total_params, trainable_params = self.model.get_num_params()
        print(f"\nTrainable Parameters: {trainable_params:,} / {total_params:,}")

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6
        )
        
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)

        best_val_acc_for_stopping = 0.0
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{epochs}")
            print(f"{'='*70}")
            print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)

            val_loss, val_acc = self._validate(val_loader, criterion)

            scheduler.step()

            self.history['phase2']['train_loss'].append(train_loss)
            self.history['phase2']['train_acc'].append(train_acc)
            self.history['phase2']['val_loss'].append(val_loss)
            self.history['phase2']['val_acc'].append(val_acc)
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.save_dir / f"best_model_phase2_epoch{epoch}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'phase': 2
                }, self.best_model_path)
                print(f"Best model saved: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")

            if val_acc > best_val_acc_for_stopping:
                best_val_acc_for_stopping = val_acc
                patience_counter = 0
                print(f" Val Acc improved!")
            else:
                patience_counter += 1
                print(f" Early Stopping Counter: {patience_counter}/{patience} (Val Acc did not improve: {best_val_acc_for_stopping:.2f}%)")
                
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered! No improvement for {patience} epochs.")
                    break
        
        print(f"\n Phase 2 completed! Best Val Acc: {self.best_val_acc:.2f}%")
    
    def _train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc="Training")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{running_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def _validate(self, loader, criterion):
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(loader, desc="Validation")
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'loss': f'{running_loss/(pbar.n+1):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def plot_history(self, save_path='training_history.png'):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        if len(self.history['phase1']['train_loss']) > 0:
            axes[0, 0].plot(self.history['phase1']['train_loss'], label='Train Loss', linewidth=2)
            axes[0, 0].plot(self.history['phase1']['val_loss'], label='Val Loss', linewidth=2)
            axes[0, 0].set_title('Phase 1: Loss (Frozen Backbone)', fontsize=13, fontweight='bold')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].plot(self.history['phase1']['train_acc'], label='Train Acc', linewidth=2)
            axes[0, 1].plot(self.history['phase1']['val_acc'], label='Val Acc', linewidth=2)
            axes[0, 1].set_title('Phase 1: Accuracy', fontsize=13, fontweight='bold')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy (%)')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        if len(self.history['phase2']['train_loss']) > 0:
            axes[1, 0].plot(self.history['phase2']['train_loss'], label='Train Loss', linewidth=2)
            axes[1, 0].plot(self.history['phase2']['val_loss'], label='Val Loss', linewidth=2)
            axes[1, 0].set_title('Phase 2: Loss (Full Fine-tuning)', fontsize=13, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].plot(self.history['phase2']['train_acc'], label='Train Acc', linewidth=2)
            axes[1, 1].plot(self.history['phase2']['val_acc'], label='Val Acc', linewidth=2)
            axes[1, 1].set_title('Phase 2: Accuracy', fontsize=13, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nTraining history plot saved: {save_path}")
        plt.close()
    
    def save_history(self, save_path='training_history.json'):
        """Save training history"""
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved: {save_path}")


def main():
    print("="*70)
    print("SINGLE-BRANCH EFFICIENTNETV2-B0 WITH AUGMENTED DATA")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")

    DATA_ROOT = Path(r"D:\DeepLearning\archive\preprocessing_steps\step3_augmented")
    SAVE_DIR = Path(r"D:\DeepLearning\models\single_augmented")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    TRAIN_DIR = DATA_ROOT / "train"
    VAL_DIR = DATA_ROOT / "val"

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

    print("\nLoading datasets...")
    train_dataset = AugmentedBirdDataset(TRAIN_DIR, transform=train_transform)
    val_dataset = AugmentedBirdDataset(VAL_DIR, transform=val_transform)
    
    print(f"\nDataset Statistics:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val: {len(val_dataset)} samples")
    print(f"   Classes: {len(train_dataset.classes)}")

    BATCH_SIZE = 32
    NUM_WORKERS = 0 
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=NUM_WORKERS, 
                             pin_memory=True if torch.cuda.is_available() else False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=NUM_WORKERS,
                           pin_memory=True if torch.cuda.is_available() else False)
    
    print(f"\nDataLoaders:")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    model = SingleEfficientNet(
        num_classes=len(train_dataset.classes),
        pretrained=True
    )

    trainer = SingleBranchTrainer(model, device, SAVE_DIR)

    trainer.train_phase1(train_loader, val_loader, epochs=15, lr=1e-3, weight_decay=0.01)

    trainer.train_phase2(train_loader, val_loader, epochs=50, lr=5e-6, patience=10)

    trainer.plot_history(save_path=str(SAVE_DIR / "training_history.png"))
    trainer.save_history(save_path=str(SAVE_DIR / "training_history.json"))

    print("\n" + "="*70)
    print("TRAINING COMPLETED!")
    print("="*70)
    print(f"Best Validation Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Best Model: {trainer.best_model_path}")
    print(f"Training History: {SAVE_DIR / 'training_history.png'}")
    print("="*70)


if __name__ == "__main__":
    main()
