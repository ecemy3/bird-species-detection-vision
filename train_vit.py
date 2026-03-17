import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CUBDataset:
    
    def __init__(self, data_root, train_split=0.8, seed=42):

        self.data_root = Path(data_root)
        self.train_split = train_split
        self.seed = seed

        self.train_aug_path = self.data_root / "train"
        self.val_path = self.data_root / "val"
        
        print(f"Veri yükleniyor")
        print(f"Train (augmented): {self.train_aug_path}")
        print(f"Validation: {self.val_path}")
        
    def get_dataloaders(self, batch_size=32, num_workers=4):
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        transform_val = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

        train_dataset = ImageFolder(root=str(self.train_aug_path), transform=transform_train)
        val_dataset = ImageFolder(root=str(self.val_path), transform=transform_val)

        train_size = int(self.train_split * len(train_dataset)) #%80 e 20 bölünür
        test_size = len(train_dataset) - train_size
        
        torch.manual_seed(self.seed)
        train_subset, test_subset = random_split(train_dataset, [train_size, test_size])
        
        print(f"\n Veri Seti Dağılımı:")
        print(f"Train: {len(train_subset)} görüntü")
        print(f"Test: {len(test_subset)} görüntü")
        print(f"Validation: {len(val_dataset)} görüntü")
        print(f"Toplam Sınıf: {len(train_dataset.classes)}")

        train_loader = DataLoader(train_subset, batch_size=batch_size, 
                                 shuffle=True, num_workers=num_workers, 
                                 pin_memory=True)
        
        test_loader = DataLoader(test_subset, batch_size=batch_size, 
                                shuffle=False, num_workers=num_workers, 
                                pin_memory=True)
        
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=num_workers, 
                               pin_memory=True)
        
        return train_loader, test_loader, val_loader, train_dataset.classes


class VisionTransformerModel:
    
    def __init__(self, num_classes=200, pretrained=True):
        print(f"\n Model oluşturuluyor: Vision Transformer (ViT-Base/16)")
        print(f"Sınıf sayısı: {num_classes}")
        print(f"Ön-eğitimli: {'Evet (ImageNet)' if pretrained else 'Hayır'}")

        self.model = timm.create_model('vit_base_patch16_224', 
                                       pretrained=pretrained,
                                       num_classes=num_classes)
        self._print_model_info()
        
    def _print_model_info(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\n Model İstatistikleri:")
        print(f"Toplam parametre: {total_params:,}")
        print(f"Eğitilebilir parametre: {trainable_params:,}")
        print(f"Dondurulmuş parametre: {total_params - trainable_params:,}")
        
    def freeze_backbone(self):
        print(f"\nBackbone dondruluyor (sadece head eğitilecek)")
        
        for name, param in self.model.named_parameters():
            if 'head' not in name:  # head dışındaki her şeyi dondur
                param.requires_grad = False
            else:
                param.requires_grad = True
        
        self._print_model_info()
        
    def unfreeze_all(self):
        print(f"\nTüm model yeniden eğitime açılıyor")
        
        for param in self.model.parameters():
            param.requires_grad = True
        
        self._print_model_info()
        
    def get_model(self):
        return self.model


class Trainer:
    def __init__(self, model, device, save_dir='./models'):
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
        
    def train_phase1(self, train_loader, val_loader, epochs=15, lr=1e-3):
        print("\n" + "="*70)
        print(" FAZ 1: FROZEN BACKBONE + YENİ HEAD EĞİTİMİ")
        print("="*70)
        print(f"Epochs: {epochs}")
        print(f"Rate: {lr}")
        print(f"Optimizer: AdamW")

        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), 
                               lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        for epoch in range(epochs):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*70}")

            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self._validate(val_loader, criterion)
            scheduler.step()

            self.history['phase1']['train_loss'].append(train_loss)
            self.history['phase1']['train_acc'].append(train_acc)
            self.history['phase1']['val_loss'].append(val_loss)
            self.history['phase1']['val_acc'].append(val_acc)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.save_dir / f"best_model_phase1_epoch{epoch+1}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                }, self.best_model_path)
                print(f"En iyi model kaydedildi: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")
        
        print(f"\n Faz 1 tamamlandı. En iyi Val Acc: {self.best_val_acc:.2f}%")
        
    def train_phase2(self, train_loader, val_loader, epochs=50, lr=5e-6, patience=10):
        print("\n" + "="*70)
        print(" FAZ 2: FULL FINE-TUNING")
        print("="*70)
        print(f"Max Epochs: {epochs}")
        print(f"Learning Rate: {lr}")
        print(f"Optimizer: AdamW")
        print(f"Early Stopping Patience: {patience}")

        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        best_val_acc_for_stopping = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*70}")
            
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self._validate(val_loader, criterion)
            scheduler.step()

            self.history['phase2']['train_loss'].append(train_loss)
            self.history['phase2']['train_acc'].append(train_acc)
            self.history['phase2']['val_loss'].append(val_loss)
            self.history['phase2']['val_acc'].append(val_acc)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.save_dir / f"best_model_phase2_epoch{epoch+1}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                }, self.best_model_path)
                print(f"En iyi model kaydedildi: {self.best_model_path.name}")
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Best Val Acc: {self.best_val_acc:.2f}%")

            if val_acc > best_val_acc_for_stopping:
                best_val_acc_for_stopping = val_acc
                patience_counter = 0
                print(f"Val Acc iyileşti.")
            else:
                patience_counter += 1
                print(f"Early Stopping Counter: {patience_counter}/{patience} (Val Acc iyileşmedi: {best_val_acc_for_stopping:.2f}%)")
                
                if patience_counter >= patience:
                    print(f"\n Early Stopping! {patience} epoch boyunca Val Acc iyileşmedi (En iyi: {best_val_acc_for_stopping:.2f}%).")
                    break
        
        print(f"\n Faz 2 tamamlandı.En iyi Val Acc: {self.best_val_acc:.2f}%")
        
    def _train_epoch(self, train_loader, optimizer, criterion):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def _validate(self, val_loader, criterion):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def evaluate(self, test_loader):
        print("\n" + "="*70)
        print("TEST SETİ DEĞERLENDİRMESİ")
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
        print(f"\nTest Accuracy: {test_acc:.2f}%")
        
        return test_acc
    
    def plot_history(self, save_path='training_history.png'):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        axes[0, 0].plot(self.history['phase1']['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(self.history['phase1']['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Faz 1: Loss (Frozen Backbone)', fontsize=13, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(self.history['phase1']['train_acc'], label='Train Acc', linewidth=2)
        axes[0, 1].plot(self.history['phase1']['val_acc'], label='Val Acc', linewidth=2)
        axes[0, 1].set_title('Faz 1: Accuracy (Frozen Backbone)', fontsize=13, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        if len(self.history['phase2']['train_loss']) > 0:
            axes[1, 0].plot(self.history['phase2']['train_loss'], label='Train Loss', linewidth=2)
            axes[1, 0].plot(self.history['phase2']['val_loss'], label='Val Loss', linewidth=2)
            axes[1, 0].set_title('Faz 2: Loss (Full Fine-tuning)', fontsize=13, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].plot(self.history['phase2']['train_acc'], label='Train Acc', linewidth=2)
            axes[1, 1].plot(self.history['phase2']['val_acc'], label='Val Acc', linewidth=2)
            axes[1, 1].set_title('Faz 2: Accuracy (Full Fine-tuning)', fontsize=13, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nEğitim grafiği kaydedildi: {save_path}")
        plt.close()
    
    def save_history(self, save_path='training_history.json'):
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Eğitim geçmişi kaydedildi: {save_path}")


def main():
    print("="*70)
    print("CUB-200-2011 Vision Transformer Eğitim Pipeline")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")

    BATCH_SIZE = 32
    NUM_WORKERS = 0 
    TRAIN_SPLIT = 0.8
    SEED = 42
    DATA_ROOT = r"D:\DeepLearning\archive\preprocessing_steps\step3_augmented"
    SAVE_DIR = r"D:\DeepLearning\models"

    dataset = CUBDataset(DATA_ROOT, train_split=TRAIN_SPLIT, seed=SEED)
    train_loader, test_loader, val_loader, classes = dataset.get_dataloaders(
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS
    )
    #fonksiyonlar çağırılır
    vit_model = VisionTransformerModel(num_classes=len(classes), pretrained=True)
    trainer = Trainer(vit_model.get_model(), device, save_dir=SAVE_DIR)
    vit_model.freeze_backbone()
    trainer.train_phase1(train_loader, val_loader, epochs=15, lr=1e-3)
    vit_model.unfreeze_all()
    trainer.train_phase2(train_loader, val_loader, epochs=50, lr=5e-6, patience=10)
    test_acc = trainer.evaluate(test_loader)

    trainer.plot_history(save_path=f"{SAVE_DIR}/training_history.png")
    trainer.save_history(save_path=f"{SAVE_DIR}/training_history.json")

    #sonuç
    print("\n" + "="*70)
    print("EĞİTİM TAMAMLANDI!")
    print("="*70)
    print(f"En İyi Validation Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"En İyi Model: {trainer.best_model_path}")
    print("="*70)


if __name__ == "__main__":
    main()
