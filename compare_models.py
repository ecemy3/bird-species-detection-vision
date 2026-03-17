import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm
import seaborn as sns # type: ignore
from sklearn.metrics import confusion_matrix, classification_report # type: ignore
import pandas as pd

class ModelComparator:
    
    def __init__(self, model1_path, model2_path, data_root, device='cuda'):
      
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.data_root = Path(data_root)
        
        print("="*70)
        print(" MODEL KARŞILAŞTIRMA ANALİZİ")
        print("="*70)
        print(f"Device: {self.device}")
        
        print("\n Modeller yükleniyor...")
        self.model1, self.info1 = self._load_model(model1_path, "Model 1 (Val Loss Early Stop)")
        self.model2, self.info2 = self._load_model(model2_path, "Model 2 (Val Acc Early Stop)")
        
        self.test_loader, self.classes = self._create_test_loader()
        
    def _load_model(self, checkpoint_path, name):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        model = timm.create_model('vit_base_patch16_224', 
                                  pretrained=False,
                                  num_classes=200)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f" {name} yüklendi")
        print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"   Val Acc: {checkpoint.get('val_acc', 0):.2f}%")
        
        return model, checkpoint
    
    def _create_test_loader(self):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        test_dataset = ImageFolder(root=str(self.data_root / "val"), 
                                   transform=transform)
        
        test_loader = DataLoader(test_dataset, batch_size=32, 
                                shuffle=False, num_workers=4)
        
        print(f"\n Test Seti: {len(test_dataset)} görüntü")
        print(f"   Sınıf sayısı: {len(test_dataset.classes)}")
        
        return test_loader, test_dataset.classes
    
    def evaluate_model(self, model, model_name):
        print(f"\n {model_name} değerlendiriliyor...")
        
        model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc=f"Testing {model_name}")
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                pbar.set_postfix({'acc': f'{100.*correct/total:.2f}%'})
        
        accuracy = 100. * correct / total
        
        return {
            'accuracy': accuracy,
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probs),
            'total': total,
            'correct': correct
        }
    
    def compare_models(self):
        print("\n" + "="*70)
        print(" MODEL DEĞERLENDİRMESİ")
        print("="*70)
        
        results1 = self.evaluate_model(self.model1, "Model 1")
        results2 = self.evaluate_model(self.model2, "Model 2")
        
        self._print_comparison(results1, results2)
        
        self._visualize_comparison(results1, results2)
        
        self._detailed_analysis(results1, results2)
        
        return results1, results2
    
    def _print_comparison(self, results1, results2):
        print("\n" + "="*70)
        print(" KARŞILAŞTIRMA SONUÇLARI")
        print("="*70)
        
        print(f"\n{'Metrik':<30} {'Model 1 (Loss)':<20} {'Model 2 (Acc)':<20} {'Fark':<15}")
        print("-"*85)
        
        acc1 = results1['accuracy']
        acc2 = results2['accuracy']
        diff = acc2 - acc1
        
        print(f"{'Test Accuracy':<30} {acc1:>18.2f}% {acc2:>18.2f}% {diff:>+13.2f}%")
        print(f"{'Correct Predictions':<30} {results1['correct']:>18} {results2['correct']:>18} {results2['correct']-results1['correct']:>+13}")
        print(f"{'Total Samples':<30} {results1['total']:>18} {results2['total']:>18} {'0':>15}")
        
        print(f"\n{'Training Info':<30} {'Model 1':<20} {'Model 2':<20}")
        print("-"*70)
        print(f"{'Best Val Acc (Training)':<30} {self.info1.get('val_acc', 0):>18.2f}% {self.info2.get('val_acc', 0):>18.2f}%")
        print(f"{'Stopped at Epoch':<30} {self.info1.get('epoch', 'N/A'):>18} {self.info2.get('epoch', 'N/A'):>18}")
        
        print("\n" + "="*70)
        if acc2 > acc1:
            print(f" KAZANAN: Model 2 (Val Acc Early Stop) - +{diff:.2f}% daha iyi!")
        elif acc1 > acc2:
            print(f" KAZANAN: Model 1 (Val Loss Early Stop) - +{abs(diff):.2f}% daha iyi!")
        else:
            print(" BERABERE: Her iki model de aynı performansta")
        print("="*70)
    
    def _visualize_comparison(self, results1, results2):
        print("\n Görselleştirmeler oluşturuluyor...")
        
        fig = plt.figure(figsize=(20, 12))
        
        ax1 = plt.subplot(2, 3, 1)
        models = ['Model 1\n(Val Loss Stop)', 'Model 2\n(Val Acc Stop)']
        accuracies = [results1['accuracy'], results2['accuracy']]
        colors = ['#FF6B6B', '#4ECDC4']
        bars = ax1.bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.2f}%',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Test Accuracy Karşılaştırması', fontsize=14, fontweight='bold')
        ax1.set_ylim([0, 100])
        ax1.grid(True, alpha=0.3, axis='y')
        
        diff = accuracies[1] - accuracies[0]
        ax1.text(0.5, 0.95, f'Fark: {diff:+.2f}%', 
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                fontsize=11, fontweight='bold')
        
        ax2 = plt.subplot(2, 3, 2)
        x = np.arange(2)
        width = 0.35
        
        correct = [results1['correct'], results2['correct']]
        incorrect = [results1['total'] - results1['correct'], 
                    results2['total'] - results2['correct']]
        
        bars1 = ax2.bar(x - width/2, correct, width, label='Correct', 
                       color='#51CF66', alpha=0.7, edgecolor='black')
        bars2 = ax2.bar(x + width/2, incorrect, width, label='Incorrect', 
                       color='#FF6B6B', alpha=0.7, edgecolor='black')
        
        ax2.set_ylabel('Görüntü Sayısı', fontsize=12, fontweight='bold')
        ax2.set_title('Doğru/Yanlış Tahmin Dağılımı', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(['Model 1\n(Val Loss)', 'Model 2\n(Val Acc)'])
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontsize=10)
        
        ax3 = plt.subplot(2, 3, 3)
        
        class_acc1 = []
        class_acc2 = []
        for i in range(len(self.classes)):
            mask = results1['labels'] == i
            if mask.sum() > 0:
                acc1 = (results1['predictions'][mask] == i).sum() / mask.sum() * 100
                acc2 = (results2['predictions'][mask] == i).sum() / mask.sum() * 100
                class_acc1.append(acc1)
                class_acc2.append(acc2)
            else:
                class_acc1.append(0)
                class_acc2.append(0)
        
        diffs = np.array(class_acc2) - np.array(class_acc1)
        top_indices = np.argsort(diffs)[-10:][::-1]  # En büyük fark
        
        y_pos = np.arange(len(top_indices))
        ax3.barh(y_pos, [diffs[i] for i in top_indices], 
                color=['green' if d > 0 else 'red' for d in [diffs[i] for i in top_indices]],
                alpha=0.7, edgecolor='black')
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels([self.classes[i][:25] for i in top_indices], fontsize=8)
        ax3.set_xlabel('Accuracy Farkı (%) [Model 2 - Model 1]', fontsize=10, fontweight='bold')
        ax3.set_title('Sınıf Bazında En Büyük İyileşmeler', fontsize=12, fontweight='bold')
        ax3.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax3.grid(True, alpha=0.3, axis='x')
        
        ax4 = plt.subplot(2, 3, 4)
        
        max_probs1 = results1['probabilities'].max(axis=1)
        max_probs2 = results2['probabilities'].max(axis=1)
        
        ax4.hist(max_probs1, bins=50, alpha=0.6, label='Model 1 (Val Loss)', 
                color='#FF6B6B', edgecolor='black')
        ax4.hist(max_probs2, bins=50, alpha=0.6, label='Model 2 (Val Acc)', 
                color='#4ECDC4', edgecolor='black')
        
        ax4.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Frekans', fontsize=12, fontweight='bold')
        ax4.set_title('Tahmin Güven Skorları Dağılımı', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        ax4.axvline(max_probs1.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'M1 Mean: {max_probs1.mean():.3f}')
        ax4.axvline(max_probs2.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'M2 Mean: {max_probs2.mean():.3f}')
        
        ax5 = plt.subplot(2, 3, 5)
        
        agreement = (results1['predictions'] == results2['predictions']).sum()
        disagreement = len(results1['predictions']) - agreement
        
        labels = ['Aynı Tahmin', 'Farklı Tahmin']
        sizes = [agreement, disagreement]
        colors_pie = ['#51CF66', '#FFD93D']
        explode = (0.1, 0)
        
        wedges, texts, autotexts = ax5.pie(sizes, explode=explode, labels=labels, 
                                           colors=colors_pie, autopct='%1.1f%%',
                                           shadow=True, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('black')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(11)
        
        ax5.set_title('Model Uyumu (Agreement)', fontsize=14, fontweight='bold')
        
        ax6 = plt.subplot(2, 3, 6)
        
        improvements = sum(1 for d in diffs if d > 0)
        degradations = sum(1 for d in diffs if d < 0)
        no_change = sum(1 for d in diffs if d == 0)
        
        categories = ['İyileşme', 'Kötüleşme', 'Değişim Yok']
        values = [improvements, degradations, no_change]
        colors_bar = ['green', 'red', 'gray']
        
        bars = ax6.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(val)}\n({val/len(self.classes)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax6.set_ylabel('Sınıf Sayısı', fontsize=12, fontweight='bold')
        ax6.set_title('Sınıf Bazında Değişim Dağılımı', fontsize=14, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        save_path = Path('models') / 'model_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Karşılaştırma grafiği kaydedildi: {save_path}")
        plt.close()
    
    def _detailed_analysis(self, results1, results2):
        print("\n Detaylı Analiz Raporu oluşturuluyor...")
        
        class_analysis = []
        
        for i, class_name in enumerate(self.classes):
            mask = results1['labels'] == i
            if mask.sum() > 0:
                n_samples = mask.sum()
                
                acc1 = (results1['predictions'][mask] == i).sum() / n_samples * 100
                acc2 = (results2['predictions'][mask] == i).sum() / n_samples * 100
                
                conf1 = results1['probabilities'][mask, i].mean()
                conf2 = results2['probabilities'][mask, i].mean()
                
                class_analysis.append({
                    'Class': class_name,
                    'Samples': int(n_samples),
                    'Model1_Acc': f'{acc1:.2f}%',
                    'Model2_Acc': f'{acc2:.2f}%',
                    'Improvement': f'{acc2-acc1:+.2f}%',
                    'Model1_Conf': f'{conf1:.3f}',
                    'Model2_Conf': f'{conf2:.3f}'
                })
        
        df = pd.DataFrame(class_analysis)
        
        csv_path = Path('models') / 'class_comparison.csv'
        df.to_csv(csv_path, index=False)
        print(f" Sınıf bazında detaylı analiz kaydedildi: {csv_path}")
        
        df['Improvement_Val'] = df['Improvement'].str.rstrip('%').astype(float)
        df_sorted = df.sort_values('Improvement_Val', ascending=False)
        
        print("\n En Çok İyileşen 5 Sınıf:")
        print(df_sorted[['Class', 'Model1_Acc', 'Model2_Acc', 'Improvement']].head(5).to_string(index=False))
        
        print("\n En Çok Kötüleşen 5 Sınıf:")
        print(df_sorted[['Class', 'Model1_Acc', 'Model2_Acc', 'Improvement']].tail(5).to_string(index=False))
        
        print("\n Özet İstatistikler:")
        print(f"   Ortalama İyileşme: {df['Improvement_Val'].mean():+.2f}%")
        print(f"   Medyan İyileşme: {df['Improvement_Val'].median():+.2f}%")
        print(f"   Std Sapma: {df['Improvement_Val'].std():.2f}%")
        print(f"   İyileşen sınıf: {(df['Improvement_Val'] > 0).sum()}/{len(df)}")
        print(f"   Kötüleşen sınıf: {(df['Improvement_Val'] < 0).sum()}/{len(df)}")


def main():
    """Ana fonksiyon"""
    print("="*70)
    print(" CUB-200-2011 MODEL KARŞILAŞTIRMA ANALİZİ")
    print("="*70)
    
    MODEL1_PATH = r"D:\DeepLearning\models\best_model_phase2_old.pth"  # Val Loss ile eğitilmiş
    MODEL2_PATH = r"D:\DeepLearning\models\best_model_phase2_epoch20.pth"  # Val Acc ile eğitilmiş
    DATA_ROOT = r"D:\DeepLearning\archive\preprocessing_steps\step3_augmented"
    
    if not Path(MODEL1_PATH).exists():
        print(f"\n Model 1 bulunamadı: {MODEL1_PATH}")
        print("   Lütfen eski modelin yolunu güncelleyin.")
        return
    
    if not Path(MODEL2_PATH).exists():
        print(f"\n Model 2 bulunamadı: {MODEL2_PATH}")
        print("   Lütfen yeni eğitilmiş modelin yolunu güncelleyin.")
        return
    
    comparator = ModelComparator(MODEL1_PATH, MODEL2_PATH, DATA_ROOT)
    results1, results2 = comparator.compare_models()
    
    print("\n" + "="*70)
    print(" KARŞILAŞTIRMA TAMAMLANDI!")
    print("="*70)
    print(f"   Grafikler: models/model_comparison.png")
    print(f"   Detaylı analiz: models/class_comparison.csv")
    print("="*70)


if __name__ == "__main__":
    main()
