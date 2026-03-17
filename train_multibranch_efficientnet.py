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


class MultiStreamDataset(Dataset):
 
    def __init__(self, global_root, head_root, body_root, transform=None):
        self.global_root = Path(global_root)
        self.head_root = Path(head_root)
        self.body_root = Path(body_root)
        self.transform = transform

        self.classes = sorted([d.name for d in self.global_root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = []
        for class_name in self.classes:
            class_idx = self.class_to_idx[class_name]

            global_dir = self.global_root / class_name
            global_images = list(global_dir.glob("*.jpg"))
            
            for global_img in global_images:
                img_name = global_img.name

                head_img = self.head_root / class_name / img_name
                body_img = self.body_root / class_name / img_name

                if head_img.exists() and body_img.exists():
                    self.samples.append({
                        'global': global_img,
                        'head': head_img,
                        'body': body_img,
                        'class': class_name,
                        'label': class_idx
                    })
        
        print(f"Found {len(self.samples)} complete samples across {len(self.classes)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        global_img = Image.open(sample['global']).convert('RGB')
        head_img = Image.open(sample['head']).convert('RGB')
        body_img = Image.open(sample['body']).convert('RGB')

        if self.transform:
            global_img = self.transform(global_img)
            head_img = self.transform(head_img)
            body_img = self.transform(body_img)
        
        label = sample['label']
        
        return {
            'global': global_img,
            'head': head_img,
            'body': body_img,
            'label': label
        }


class MultiBranchEfficientNet(nn.Module):
    
    def __init__(self, num_classes=200, pretrained=True, use_attention=False):
        super().__init__()
        
        self.use_attention = use_attention

        self.global_branch = timm.create_model('tf_efficientnetv2_b0', 
                                               pretrained=pretrained, 
                                               num_classes=0, 
                                               global_pool='avg')
        
        self.head_branch = timm.create_model('tf_efficientnetv2_b0', 
                                             pretrained=pretrained, 
                                             num_classes=0,
                                             global_pool='avg')
        
        self.body_branch = timm.create_model('tf_efficientnetv2_b0', 
                                             pretrained=pretrained, 
                                             num_classes=0,
                                             global_pool='avg')

        feature_dim = 1280
        
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(feature_dim * 3, 3),
                nn.Softmax(dim=1)
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(feature_dim * 3, num_classes)
            )
        else:
            self.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(feature_dim * 3, 1024),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(1024, num_classes)
            )
        
        print(f"\n  Multi-Branch EfficientNetV2-B0 Model")
        print(f"   Branches: 3 (Global, Head, Body)")
        print(f"   Feature dim per branch: {feature_dim}")
        print(f"   Combined features: {feature_dim * 3}")
        print(f"   Attention mechanism: {use_attention}")
        print(f"   Num classes: {num_classes}")
    
    def freeze_backbones(self):
        for param in self.global_branch.parameters():
            param.requires_grad = False
        for param in self.head_branch.parameters():
            param.requires_grad = False
        for param in self.body_branch.parameters():
            param.requires_grad = False
        
        print("Backbones frozen")
    
    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        
        print("All layers unfrozen")
    
    def forward(self, global_img, head_img, body_img):
        global_features = self.global_branch(global_img) 
        head_features = self.head_branch(head_img)   
        body_features = self.body_branch(body_img) 

        combined_features = torch.cat([global_features, head_features, body_features], dim=1) 
        
        if self.use_attention:
            attn_weights = self.attention(combined_features)

            weighted_features = torch.cat([
                global_features * attn_weights[:, 0:1],
                head_features * attn_weights[:, 1:2],
                body_features * attn_weights[:, 2:3]
            ], dim=1)

            output = self.classifier(weighted_features)
        else:
            output = self.classifier(combined_features)
        
        return output
    
    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class MultiBranchTrainer:
    def __init__(self, model, device, save_dir):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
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
        """Phase 1: Frozen backbones, train classifier only"""
        print("\n" + "="*70)
        print("PHASE 1: WARM-UP (Frozen Backbones)")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"Weight Decay: {weight_decay}")
        print(f"Optimizer: AdamW")
        print(f"Loss: CrossEntropy (Label Smoothing: 0.1)")

        self.model.freeze_backbones()
        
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
        
        print(f"\nPhase 2 completed! Best Val Acc: {self.best_val_acc:.2f}%")
    
    def _train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc="Training")
        for batch in pbar:
            global_imgs = batch['global'].to(self.device)
            head_imgs = batch['head'].to(self.device)
            body_imgs = batch['body'].to(self.device)
            labels = batch['label'].to(self.device)

            optimizer.zero_grad()
            outputs = self.model(global_imgs, head_imgs, body_imgs)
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
            for batch in pbar:
                global_imgs = batch['global'].to(self.device)
                head_imgs = batch['head'].to(self.device)
                body_imgs = batch['body'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = self.model(global_imgs, head_imgs, body_imgs)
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
            axes[0, 0].set_title('Phase 1: Loss (Frozen Backbones)', fontsize=13, fontweight='bold')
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
    print(" MULTI-BRANCH EFFICIENTNETV2-B0 TRAINING")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")

    DATA_ROOT = Path(r"D:\DeepLearning\archive\fala_preprocessing\augmented_streams")
    SAVE_DIR = Path(r"D:\DeepLearning\models\multibranch")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    GLOBAL_TRAIN = DATA_ROOT / "global" / "train"
    GLOBAL_VAL = DATA_ROOT / "global" / "val"
    HEAD_TRAIN = DATA_ROOT / "head" / "train"
    HEAD_VAL = DATA_ROOT / "head" / "val"
    BODY_TRAIN = DATA_ROOT / "body" / "train"
    BODY_VAL = DATA_ROOT / "body" / "val"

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
    train_dataset = MultiStreamDataset(GLOBAL_TRAIN, HEAD_TRAIN, BODY_TRAIN, 
                                      transform=train_transform)
    val_dataset = MultiStreamDataset(GLOBAL_VAL, HEAD_VAL, BODY_VAL, 
                                    transform=val_transform)
    
    print(f"\n Dataset Statistics:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val: {len(val_dataset)} samples")
    print(f"   Classes: {len(train_dataset.classes)}")

    BATCH_SIZE = 16  
    NUM_WORKERS = 0  
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=NUM_WORKERS, 
                             pin_memory=True if torch.cuda.is_available() else False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=NUM_WORKERS,
                           pin_memory=True if torch.cuda.is_available() else False)
    
    print(f"\n DataLoaders:")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    model = MultiBranchEfficientNet(
        num_classes=len(train_dataset.classes),
        pretrained=True,
        use_attention=False  
    )

    trainer = MultiBranchTrainer(model, device, SAVE_DIR)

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
