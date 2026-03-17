import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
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


class ConvNeXtModel:
    
    def __init__(self, model_name='convnext_tiny', num_classes=200, pretrained=True):
        self.model_name = model_name
        self.num_classes = num_classes
        
        print(f"\n  Creating {model_name.upper()} model...")
        print(f"   Classes: {num_classes}")
        print(f"   Pretrained: {pretrained}")
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        self.print_model_info()
    
    def print_model_info(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\n Model Statistics:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Frozen parameters: {total_params - trainable_params:,}")
    
    def freeze_backbone(self):
        for name, param in self.model.named_parameters():
            if 'head' not in name:
                param.requires_grad = False
        
        print("\n Backbone frozen (only head trainable)")
        self.print_model_info()
    
    def unfreeze_all(self):
        for param in self.model.parameters():
            param.requires_grad = True
        
        print("\n All layers unfrozen")
        self.print_model_info()
    
    def get_model(self):
        return self.model


class ConvNeXtTrainer:
    
    def __init__(self, model, device, save_dir):
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'phase1': {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []},
            'phase2': {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        }
        
        self.best_val_acc = 0.0
        self.best_model_path = None
        
        print(f"\n Save directory: {save_dir}")
    
    def train_phase1(self, train_loader, val_loader, epochs=15, lr=1e-3, weight_decay=0.01):
      
        print("\n" + "="*70)
        print(" PHASE 1: WARM-UP (Frozen Backbone)")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"Weight Decay: {weight_decay}")
        print(f"Optimizer: AdamW")
        print(f"Loss: CrossEntropy (Label Smoothing: 0.1)")
        
        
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
                self.best_model_path = self.save_dir / f"best_convnext_phase1_epoch{epoch}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'phase': 1
                }, self.best_model_path)
                print(f" Best model saved: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")
        
        print(f"\n Phase 1 completed! Best Val Acc: {self.best_val_acc:.2f}%")
    
    def train_phase2(self, train_loader, val_loader, epochs=50, lr_start=1e-5, lr_end=5e-6, patience=10):
       
        print("\n" + "="*70)
        print(" PHASE 2: FINE-TUNING (All Layers)")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {lr_start:.2e} → {lr_end:.2e}")
        print(f"LR Scheduler: CosineAnnealingLR")
        print(f"Early Stopping: Monitor val_acc, Patience={patience}")
        print(f"Optimizer: AdamW")
        
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr_start,
            weight_decay=0.01
        )
        
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=lr_end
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
                self.best_model_path = self.save_dir / f"best_convnext_phase2_epoch{epoch}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'phase': 2
                }, self.best_model_path)
                print(f" Best model saved: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")
            
           
            if val_acc > best_val_acc_for_stopping:
                best_val_acc_for_stopping = val_acc
                patience_counter = 0
                print(f" Val Acc improved!")
            else:
                patience_counter += 1
                print(f"  Early Stopping Counter: {patience_counter}/{patience} (Best: {best_val_acc_for_stopping:.2f}%)")
                
                if patience_counter >= patience:
                    print(f"\n Early stopping triggered! No improvement for {patience} epochs.")
                    break
        
        print(f"\n Phase 2 completed! Best Val Acc: {self.best_val_acc:.2f}%")
    
    def _train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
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
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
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
    
    def evaluate(self, test_loader):
        """Evaluate on test set"""
        print("\n" + "="*70)
        print(" EVALUATING ON TEST SET")
        print("="*70)
        
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({'acc': f'{100.*correct/total:.2f}%'})
        
        test_acc = 100. * correct / total
        print(f"\n Test Accuracy: {test_acc:.2f}%")
        
        return test_acc
    
    def plot_history(self, save_path='convnext_training_history.png'):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        if len(self.history['phase1']['train_loss']) > 0:
            axes[0, 0].plot(self.history['phase1']['train_loss'], label='Train Loss', linewidth=2, color='#FF6B6B')
            axes[0, 0].plot(self.history['phase1']['val_loss'], label='Val Loss', linewidth=2, color='#4ECDC4')
            axes[0, 0].set_title('Phase 1: Loss (Frozen Backbone)', fontsize=13, fontweight='bold')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].plot(self.history['phase1']['train_acc'], label='Train Acc', linewidth=2, color='#FF6B6B')
            axes[0, 1].plot(self.history['phase1']['val_acc'], label='Val Acc', linewidth=2, color='#4ECDC4')
            axes[0, 1].set_title('Phase 1: Accuracy', fontsize=13, fontweight='bold')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy (%)')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        if len(self.history['phase2']['train_loss']) > 0:
            axes[1, 0].plot(self.history['phase2']['train_loss'], label='Train Loss', linewidth=2, color='#FF6B6B')
            axes[1, 0].plot(self.history['phase2']['val_loss'], label='Val Loss', linewidth=2, color='#4ECDC4')
            axes[1, 0].set_title('Phase 2: Loss (Full Fine-tuning)', fontsize=13, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].plot(self.history['phase2']['train_acc'], label='Train Acc', linewidth=2, color='#FF6B6B')
            axes[1, 1].plot(self.history['phase2']['val_acc'], label='Val Acc', linewidth=2, color='#4ECDC4')
            axes[1, 1].set_title('Phase 2: Accuracy', fontsize=13, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n Training history saved: {save_path}")
        plt.close()
    
    def save_history(self, save_path='convnext_training_history.json'):
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"History JSON saved: {save_path}")


def main():
    print("="*70)
    print(" CONVNEXT TRAINING FOR CUB-200-2011")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
    
    BATCH_SIZE = 32 
    NUM_WORKERS = 0  
    MODEL_NAME = 'convnext_tiny'  
    
    DATA_ROOT = Path(r"D:\DeepLearning\archive\preprocessing_steps\step3_augmented")
    SAVE_DIR = Path(r"D:\DeepLearning\models\convnext")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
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
    

    print("\n Loading datasets...")
    train_dataset = ImageFolder(root=str(DATA_ROOT / "train"), transform=train_transform)
    val_dataset = ImageFolder(root=str(DATA_ROOT / "val"), transform=val_transform)
    
    print(f"\n Dataset Statistics:")
    print(f"   Train: {len(train_dataset)} images")
    print(f"   Val: {len(val_dataset)} images")
    print(f"   Classes: {len(train_dataset.classes)}")
    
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
    
    
    convnext_wrapper = ConvNeXtModel(
        model_name=MODEL_NAME,
        num_classes=len(train_dataset.classes),
        pretrained=True
    )
    
    convnext_wrapper.freeze_backbone()
    
    trainer = ConvNeXtTrainer(convnext_wrapper.get_model(), device, SAVE_DIR)
    
    print("\n" + "="*70)
    print(" STARTING PHASE 1: WARM-UP")
    print("="*70)
    trainer.train_phase1(
        train_loader, val_loader,
        epochs=15,
        lr=1e-3,  
        weight_decay=0.01
    )
    
    convnext_wrapper.unfreeze_all()
    
   
    print("\n" + "="*70)
    print(" STARTING PHASE 2: FINE-TUNING")
    print("="*70)
    trainer.train_phase2(
        train_loader, val_loader,
        epochs=50,
        lr_start=1e-5, 
        lr_end=5e-6,
        patience=10
    )
    
    test_acc = trainer.evaluate(val_loader)
    
    trainer.plot_history(save_path=str(SAVE_DIR / "convnext_training_history.png"))
    trainer.save_history(save_path=str(SAVE_DIR / "convnext_training_history.json"))
    
   
    print("\n" + "="*70)
    print(" TRAINING COMPLETED!")
    print("="*70)
    print(f"Model: {MODEL_NAME.upper()}")
    print(f"Best Validation Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Best Model: {trainer.best_model_path}")
    print(f"Training History: {SAVE_DIR / 'convnext_training_history.png'}")
    print("="*70)
   
    summary = {
        'model': MODEL_NAME,
        'dataset': str(DATA_ROOT),
        'best_val_acc': trainer.best_val_acc,
        'test_acc': test_acc,
        'best_model': str(trainer.best_model_path),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(SAVE_DIR / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n Training summary saved: {SAVE_DIR / 'training_summary.json'}")


if __name__ == "__main__":
    main()
