
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import shutil
from tqdm import tqdm
import json
import random
from PIL import Image, ImageEnhance

class CUBPreprocessing:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.data_path = self.base_path / "CUB_200_2011"
        self.images_path = self.data_path / "images"
        
        # Preprocessing adımları için klasörler
        self.preprocessing_root = self.base_path / "preprocessing_steps"
        self.preprocessing_root.mkdir(exist_ok=True)
        
        # Adım 1: Bounding Box Kırpma
        self.step1_path = self.preprocessing_root / "step1_bbox_cropped"
        self.step1_path.mkdir(exist_ok=True)
        
        # Adım 2: Arka Plan Temizleme
        self.step2_path = self.preprocessing_root / "step2_background_removed"
        self.step2_path.mkdir(exist_ok=True)
        
        # Adım 3: Data Augmentation ve Resize
        self.step3_train_path = self.preprocessing_root / "step3_augmented" / "train"
        self.step3_val_path = self.preprocessing_root / "step3_augmented" / "val"
        self.step3_train_path.mkdir(parents=True, exist_ok=True)
        self.step3_val_path.mkdir(parents=True, exist_ok=True)
        
        # Segmentasyon maskeleri
        self.segmentations_path = self.base_path / "segmentations"
        
        # Görselleştirme klasörü
        self.viz_path = self.preprocessing_root / "visualizations"
        self.viz_path.mkdir(exist_ok=True)
        
        # Train/Test split bilgisi
        self.train_test_dict = {}
        
        # Metadata
        self.metadata = {
            "steps": [],
            "statistics": {}
        }
        
    def load_metadata(self):
        """Veri setinin metadata dosyalarını yükle"""
        print("Metadata dosyaları yükleniyor...")
        
        # images.txt - görüntü ID'leri ve yolları
        self.images_dict = {}
        with open(self.data_path / "images.txt", 'r') as f:
            for line in f:
                img_id, img_path = line.strip().split(' ', 1)
                self.images_dict[int(img_id)] = img_path
        
        # bounding_boxes.txt - bounding box koordinatları
        self.bbox_dict = {}
        with open(self.data_path / "bounding_boxes.txt", 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                x, y, width, height = map(float, parts[1:5])
                self.bbox_dict[img_id] = {
                    'x': x, 'y': y, 'width': width, 'height': height
                }
        
        # train_test_split.txt - train/test ayrımı (1=train, 0=test)
        with open(self.data_path / "train_test_split.txt", 'r') as f:
            for line in f:
                img_id, is_train = line.strip().split()
                self.train_test_dict[int(img_id)] = int(is_train)
        
        print(f" {len(self.images_dict)} görüntü bilgisi yüklendi")
        print(f" {len(self.bbox_dict)} bounding box bilgisi yüklendi")
        print(f" {len(self.train_test_dict)} train/test split bilgisi yüklendi")
        
    def step1_bbox_crop(self, visualize_samples=10):
        """
        Adım 1: Sadece kuşu içeren bölgeyi kırp (Bounding Box Crop)
        """
        print("\n" + "="*60)
        print("ADIM 1: BOUNDING BOX İLE KIRPMA (HARD ATTENTION)")
        print("="*60)
        
        step_info = {
            "step_number": 1,
            "name": "Bounding Box Crop",
            "description": "Görüntülerden sadece kuşu içeren bölgeyi kırpma",
            "input": "Orijinal görüntüler",
            "output": "Kırpılmış görüntüler",
            "statistics": {}
        }
        
       
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Klasörler oluşturuluyor"):
            class_folder = img_path.split('/')[0]
            (self.step1_path / class_folder).mkdir(exist_ok=True)
        
        
        sample_ids = np.random.choice(list(self.images_dict.keys()), 
                                     min(visualize_samples, len(self.images_dict)), 
                                     replace=False)
        
        viz_data = []
        crop_stats = {
            'original_sizes': [],
            'cropped_sizes': [],
            'crop_ratios': []
        }
        
       
        success_count = 0
        fail_count = 0
        
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Görüntüler kırpılıyor"):
            try:
                
                original_path = self.images_path / img_path
                img = cv2.imread(str(original_path))
                
                if img is None:
                    fail_count += 1
                    continue
                
                orig_h, orig_w = img.shape[:2]
                
               
                bbox = self.bbox_dict[img_id]
                x, y, w, h = int(bbox['x']), int(bbox['y']), int(bbox['width']), int(bbox['height'])
                
               
                x = max(0, x)
                y = max(0, y)
                w = min(w, orig_w - x)
                h = min(h, orig_h - y)
                
               
                cropped_img = img[y:y+h, x:x+w]
                
               
                output_path = self.step1_path / img_path
                cv2.imwrite(str(output_path), cropped_img)
                
                success_count += 1
                
               
                crop_stats['original_sizes'].append((orig_w, orig_h))
                crop_stats['cropped_sizes'].append((w, h))
                crop_ratio = (w * h) / (orig_w * orig_h)
                crop_stats['crop_ratios'].append(crop_ratio)
                
               
                if img_id in sample_ids:
                  
                    img_with_bbox = img.copy()
                    cv2.rectangle(img_with_bbox, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    viz_data.append({
                        'id': img_id,
                        'path': img_path,
                        'original': cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        'with_bbox': cv2.cvtColor(img_with_bbox, cv2.COLOR_BGR2RGB),
                        'cropped': cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB),
                        'bbox': (x, y, w, h),
                        'crop_ratio': crop_ratio
                    })
                    
            except Exception as e:
                fail_count += 1
                print(f"\n⚠️ Hata (ID: {img_id}): {str(e)}")
        
      
        crop_ratios = np.array(crop_stats['crop_ratios'])
        step_info['statistics'] = {
            'total_images': len(self.images_dict),
            'success': success_count,
            'failed': fail_count,
            'avg_crop_ratio': float(np.mean(crop_ratios)),
            'min_crop_ratio': float(np.min(crop_ratios)),
            'max_crop_ratio': float(np.max(crop_ratios)),
            'std_crop_ratio': float(np.std(crop_ratios))
        }
        
        self.metadata['steps'].append(step_info)
        
       
        print(f"İşlem İstatistikleri:")
        print(f"Başarılı: {success_count}")
        print(f"Başarısız: {fail_count}")
        print(f"Ortalama kırpma oranı: {step_info['statistics']['avg_crop_ratio']:.2%}")
        print(f"Min/Max kırpma oranı: {step_info['statistics']['min_crop_ratio']:.2%} / {step_info['statistics']['max_crop_ratio']:.2%}")
        
        # Görselleştirme
        self._visualize_step1(viz_data, crop_ratios)
        
        # Metadata kaydet
        self._save_metadata()
        
        print(f"\nAdım 1 tamamlandı!")
        print(f"Kırpılmış görüntüler: {self.step1_path}")
        
    def step2_background_removal(self, bg_color='black', visualize_samples=10):
        """
        Adım 2: Arka Plan Temizleme (Background Removal)
        Segmentasyon maskelerini kullanarak arka planı temizle
        
        Args:
            bg_color: 'black' veya 'white' - arka plan rengi
            visualize_samples: Görselleştirilecek örnek sayısı
        """
        print("\n" + "="*60)
        print("ADIM 2: ARKA PLAN TEMİZLEME (BACKGROUND REMOVAL)")
        print("="*60)
        
        step_info = {
            "step_number": 2,
            "name": "Background Removal",
            "description": "Segmentasyon maskeleri ile arka plan temizleme",
            "input": "Kırpılmış görüntüler (Adım 1)",
            "output": "Arka planı temizlenmiş görüntüler",
            "parameters": {
                "background_color": bg_color
            },
            "statistics": {}
        }
        
        bg_value = 0 if bg_color == 'black' else 255
        
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Klasörler oluşturuluyor"):
            class_folder = img_path.split('/')[0]
            (self.step2_path / class_folder).mkdir(exist_ok=True)
        
        sample_ids = np.random.choice(list(self.images_dict.keys()), 
                                     min(visualize_samples, len(self.images_dict)), 
                                     replace=False)
        
        viz_data = []
        removal_stats = {
            'foreground_ratios': [],
            'mask_qualities': []
        }
        
        success_count = 0
        fail_count = 0
        no_mask_count = 0
        
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Arka plan temizleniyor"):
            try:
                cropped_path = self.step1_path / img_path
                img = cv2.imread(str(cropped_path))
                
                if img is None:
                    fail_count += 1
                    continue
                
                mask_path = self.segmentations_path / img_path.replace('.jpg', '.png')
                
                if not mask_path.exists():
                    no_mask_count += 1
                    cv2.imwrite(str(self.step2_path / img_path), img)
                    continue
                
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                
                if mask is None:
                    no_mask_count += 1
                    cv2.imwrite(str(self.step2_path / img_path), img)
                    continue
                
                orig_mask_h, orig_mask_w = mask.shape
                
                bbox = self.bbox_dict[img_id]
                x, y, w, h = int(bbox['x']), int(bbox['y']), int(bbox['width']), int(bbox['height'])
                
                img_h, img_w = img.shape[:2]
                x = max(0, x)
                y = max(0, y)
                
                mask_cropped = mask[y:y+h, x:x+w]
                
                mask_resized = cv2.resize(mask_cropped, (img.shape[1], img.shape[0]), 
                                         interpolation=cv2.INTER_NEAREST)
                
                _, mask_binary = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
                
                mask_3ch = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)
                
                bg_removed = np.where(mask_3ch == 255, img, bg_value).astype(np.uint8)
                
                output_path = self.step2_path / img_path
                cv2.imwrite(str(output_path), bg_removed)
                
                success_count += 1
                
                foreground_ratio = np.sum(mask_binary == 255) / (mask_binary.shape[0] * mask_binary.shape[1])
                removal_stats['foreground_ratios'].append(foreground_ratio)
                
                mask_edges = cv2.Canny(mask_binary, 50, 150)
                edge_density = np.sum(mask_edges > 0) / (mask_edges.shape[0] * mask_edges.shape[1])
                removal_stats['mask_qualities'].append(edge_density)
                
                if img_id in sample_ids:
                    viz_data.append({
                        'id': img_id,
                        'path': img_path,
                        'cropped': cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                        'mask': mask_binary,
                        'removed': cv2.cvtColor(bg_removed, cv2.COLOR_BGR2RGB),
                        'foreground_ratio': foreground_ratio
                    })
                    
            except Exception as e:
                fail_count += 1
                print(f"\nHata (ID: {img_id}): {str(e)}")
        
        fg_ratios = np.array(removal_stats['foreground_ratios'])
        step_info['statistics'] = {
            'total_images': len(self.images_dict),
            'success': success_count,
            'failed': fail_count,
            'no_mask': no_mask_count,
            'avg_foreground_ratio': float(np.mean(fg_ratios)) if len(fg_ratios) > 0 else 0,
            'min_foreground_ratio': float(np.min(fg_ratios)) if len(fg_ratios) > 0 else 0,
            'max_foreground_ratio': float(np.max(fg_ratios)) if len(fg_ratios) > 0 else 0,
            'std_foreground_ratio': float(np.std(fg_ratios)) if len(fg_ratios) > 0 else 0
        }
        
        self.metadata['steps'].append(step_info)
        
        print(f"\nİşlem İstatistikleri:")
        print(f"Başarılı: {success_count}")
        print(f"Başarısız: {fail_count}")
        print(f"Maske bulunamadı: {no_mask_count}")
        if len(fg_ratios) > 0:
            print(f"Ortalama ön plan oranı: {step_info['statistics']['avg_foreground_ratio']:.2%}")
            print(f"Min/Max ön plan oranı: {step_info['statistics']['min_foreground_ratio']:.2%} / {step_info['statistics']['max_foreground_ratio']:.2%}")
        
        if len(viz_data) > 0:
            self._visualize_step2(viz_data, fg_ratios, bg_color)
        
        self._save_metadata()
        
        print(f"\nAdım 2 tamamlandı!")
        print(f"Arka planı temizlenmiş görüntüler: {self.step2_path}")
        
    def step3_augmentation_and_resize(self, target_size=224, augment_train=True, 
                                     augment_multiplier=3, visualize_samples=10):
        """
        Adım 3: Data Augmentation ve Resize
        
        Args:
            target_size: Hedef görüntü boyutu (224 veya 384)
            augment_train: Train setine augmentation uygula mı?
            augment_multiplier: Her train görüntüsünden kaç augmented örnek üret
            visualize_samples: Görselleştirilecek örnek sayısı
        """
        print("\n" + "="*60)
        print("ADIM 3: DATA AUGMENTATION VE RESIZE")
        print("="*60)
        print(f"Hedef boyut: {target_size}x{target_size}")
        print(f"Train augmentation: {augment_train}")
        if augment_train:
            print(f"Augmentation çarpanı: {augment_multiplier}x")
        
        step_info = {
            "step_number": 3,
            "name": "Data Augmentation and Resize",
            "description": "Görüntüleri resize et ve train setine augmentation uygula",
            "input": "Arka planı temizlenmiş görüntüler (Adım 2)",
            "output": "Augmented ve resized görüntüler (train/val ayrı)",
            "parameters": {
                "target_size": target_size,
                "augment_train": augment_train,
                "augment_multiplier": augment_multiplier if augment_train else 1,
                "augmentation_techniques": [
                    "RandomResizedCrop",
                    "RandomHorizontalFlip",
                    "ColorJitter (brightness, contrast, saturation, hue)",
                    "Normalize (ImageNet stats)"
                ]
            },
            "statistics": {}
        }
        
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        
        train_count = sum(1 for v in self.train_test_dict.values() if v == 1)
        val_count = len(self.train_test_dict) - train_count
        
        print(f"\nVeri Seti Dağılımı:")
        print(f"Train: {train_count} görüntü")
        print(f"Validation: {val_count} görüntü")
        
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Klasörler oluşturuluyor"):
            class_folder = img_path.split('/')[0]
            (self.step3_train_path / class_folder).mkdir(exist_ok=True)
            (self.step3_val_path / class_folder).mkdir(exist_ok=True)
        
        train_ids = [k for k, v in self.train_test_dict.items() if v == 1]
        sample_ids = random.sample(train_ids, min(visualize_samples, len(train_ids)))
        
        viz_data = []
        aug_stats = {
            'original_sizes': [],
            'train_augmented': 0,
            'val_processed': 0
        }
        
        success_count = 0
        fail_count = 0
        
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Görüntüler işleniyor"):
            try:
                input_path = self.step2_path / img_path
                img_bgr = cv2.imread(str(input_path))
                
                if img_bgr is None:
                    fail_count += 1
                    continue
                
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                
                orig_w, orig_h = img_pil.size
                aug_stats['original_sizes'].append((orig_w, orig_h))
                
                is_train = self.train_test_dict[img_id] == 1
                output_base_path = self.step3_train_path if is_train else self.step3_val_path
                
                img_name = Path(img_path).stem
                class_name = img_path.split('/')[0]
                
                if is_train and augment_train:
                    augmented_images = []
                    
                    for aug_idx in range(augment_multiplier):
                        aug_img = self._apply_augmentation(img_pil, target_size)
                        
                       
                        norm_img = self._normalize_image(aug_img, imagenet_mean, imagenet_std)
                        
                       
                        output_filename = f"{img_name}_aug{aug_idx}.jpg"
                        output_path = output_base_path / class_name / output_filename
                        
                       
                        save_img = self._denormalize_image(norm_img, imagenet_mean, imagenet_std)
                        save_img_pil = Image.fromarray(save_img.astype(np.uint8))
                        save_img_pil.save(str(output_path), quality=95)
                        
                        augmented_images.append(aug_img)
                        aug_stats['train_augmented'] += 1
                    
                  
                    if img_id in sample_ids:
                        viz_data.append({
                            'id': img_id,
                            'path': img_path,
                            'original': np.array(img_pil),
                            'augmented': augmented_images[:3],  
                            'orig_size': (orig_w, orig_h)
                        })
                    
                else:
                  
                    resized_img = self._resize_image(img_pil, target_size)
                    
                  
                    norm_img = self._normalize_image(resized_img, imagenet_mean, imagenet_std)
                    
                    
                    output_filename = f"{img_name}.jpg"
                    output_path = output_base_path / class_name / output_filename
                    
                   
                    save_img = self._denormalize_image(norm_img, imagenet_mean, imagenet_std)
                    save_img_pil = Image.fromarray(save_img.astype(np.uint8))
                    save_img_pil.save(str(output_path), quality=95)
                    
                    aug_stats['val_processed'] += 1
                
                success_count += 1
                    
            except Exception as e:
                fail_count += 1
                print(f"\n⚠️ Hata (ID: {img_id}): {str(e)}")
        
        # İstatistikleri hesapla
        total_train = aug_stats['train_augmented']
        total_val = aug_stats['val_processed']
        
        step_info['statistics'] = {
            'total_original_images': len(self.images_dict),
            'success': success_count,
            'failed': fail_count,
            'train_images_original': train_count,
            'train_images_augmented': total_train,
            'val_images': total_val,
            'augmentation_ratio': total_train / train_count if train_count > 0 else 0,
            'target_size': f"{target_size}x{target_size}",
            'avg_original_size': {
                'width': int(np.mean([s[0] for s in aug_stats['original_sizes']])),
                'height': int(np.mean([s[1] for s in aug_stats['original_sizes']]))
            }
        }
        
        self.metadata['steps'].append(step_info)
        
       
        print(f"\nİşlem İstatistikleri:")
        print(f"Başarılı: {success_count}")
        print(f"❌ Başarısız: {fail_count}")
        print(f"📈 Train görüntüleri: {train_count} → {total_train} (x{total_train/train_count:.1f})")
        print(f"📊 Validation görüntüleri: {total_val}")
        print(f"📏 Hedef boyut: {target_size}x{target_size}")
        print(f"📏 Ortalama orijinal boyut: {step_info['statistics']['avg_original_size']['width']}x{step_info['statistics']['avg_original_size']['height']}")
        
       
        if len(viz_data) > 0:
            self._visualize_step3(viz_data, target_size)
        
        
        self._save_metadata()
        
        print(f"\nAdım 3 tamamlandı!")
        print(f"Train (augmented): {self.step3_train_path}")
        print(f"Validation: {self.step3_val_path}")
        
    def _apply_augmentation(self, img_pil, target_size):
       
       
        w, h = img_pil.size
        scale = random.uniform(0.8, 1.0)
        aspect_ratio = random.uniform(0.9, 1.1)
        
        new_w = int(w * scale)
        new_h = int(new_w / aspect_ratio)
        new_h = min(new_h, h)
        
       
        left = random.randint(0, max(0, w - new_w))
        top = random.randint(0, max(0, h - new_h))
        
        img_cropped = img_pil.crop((left, top, left + new_w, top + new_h))
        img_resized = img_cropped.resize((target_size, target_size), Image.BILINEAR)
        
        
        if random.random() > 0.5:
            img_resized = img_resized.transpose(Image.FLIP_LEFT_RIGHT)
        
       
        brightness_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(img_resized)
        img_resized = enhancer.enhance(brightness_factor)
        
       
        contrast_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Contrast(img_resized)
        img_resized = enhancer.enhance(contrast_factor)
        
       
        saturation_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Color(img_resized)
        img_resized = enhancer.enhance(saturation_factor)
        
        return np.array(img_resized)
    
    def _resize_image(self, img_pil, target_size):
       
        w, h = img_pil.size
        
       
        if w < h:
            new_w = target_size
            new_h = int(h * target_size / w)
        else:
            new_h = target_size
            new_w = int(w * target_size / h)
        
        img_resized = img_pil.resize((new_w, new_h), Image.BILINEAR)
        
       
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img_cropped = img_resized.crop((left, top, left + target_size, top + target_size))
        
        return np.array(img_cropped)
    
    def _normalize_image(self, img_array, mean, std):
     
        img_float = img_array.astype(np.float32) / 255.0
        
        for i in range(3):
            img_float[:, :, i] = (img_float[:, :, i] - mean[i]) / std[i]
        
        return img_float
    
    def _denormalize_image(self, img_normalized, mean, std):
       
        img_denorm = img_normalized.copy()
        
        for i in range(3):
            img_denorm[:, :, i] = img_denorm[:, :, i] * std[i] + mean[i]
        
        img_denorm = np.clip(img_denorm * 255.0, 0, 255)
        return img_denorm
        
    def _visualize_step3(self, viz_data, target_size):
        
        print("\nGörselleştirmeler oluşturuluyor...")
        
        
        n_samples = min(5, len(viz_data))
        fig, axes = plt.subplots(n_samples, 5, figsize=(20, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx in range(n_samples):
            data = viz_data[idx]
            
           
            axes[idx, 0].imshow(data['original'])
            axes[idx, 0].set_title(f"Orijinal\n{data['orig_size'][0]}x{data['orig_size'][1]}\n{data['path'].split('/')[0][:20]}", 
                                  fontsize=9)
            axes[idx, 0].axis('off')
            
            
            for aug_idx in range(3):
                if aug_idx < len(data['augmented']):
                    axes[idx, aug_idx + 1].imshow(data['augmented'][aug_idx])
                    axes[idx, aug_idx + 1].set_title(f"Augmented {aug_idx+1}\n{target_size}x{target_size}", 
                                                    fontsize=9)
                    axes[idx, aug_idx + 1].axis('off')
            
           
            axes[idx, 4].axis('off')
            info_text = "Augmentation:\n"
            info_text += "• RandomResizedCrop\n"
            info_text += "• RandomHorizontalFlip\n"
            info_text += "• ColorJitter\n"
            info_text += "• Normalize (ImageNet)"
            axes[idx, 4].text(0.1, 0.5, info_text, 
                            transform=axes[idx, 4].transAxes,
                            fontsize=8, verticalalignment='center',
                            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(self.viz_path / "step3_augmentation_samples.png", dpi=150, bbox_inches='tight')
        print(f"Augmentation örnekleri: step3_augmentation_samples.png")
        plt.close()
        
       
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
       
        widths = [d['orig_size'][0] for d in viz_data]
        heights = [d['orig_size'][1] for d in viz_data]
        
        axes[0].scatter(widths, heights, alpha=0.6, s=100, c='steelblue')
        axes[0].axhline(target_size, color='red', linestyle='--', linewidth=2, label=f'Target: {target_size}')
        axes[0].axvline(target_size, color='red', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Genişlik (px)', fontsize=11)
        axes[0].set_ylabel('Yükseklik (px)', fontsize=11)
        axes[0].set_title('Orijinal Görüntü Boyutları', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
       
        techniques = ['RandomResizedCrop', 'RandomHorizontalFlip', 'ColorJitter', 'Normalize']
        descriptions = [
            f'Scale: 0.8-1.0\nTarget: {target_size}x{target_size}',
            'Probability: 50%\nYatay çevirme',
            'Brightness: ±20%\nContrast: ±20%\nSaturation: ±20%',
            'ImageNet stats\nMean & Std'
        ]
        
        axes[1].axis('off')
        table_data = [[tech, desc] for tech, desc in zip(techniques, descriptions)]
        table = axes[1].table(cellText=table_data, 
                             colLabels=['Teknik', 'Parametreler'],
                             cellLoc='left',
                             loc='center',
                             colWidths=[0.4, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        for i in range(len(techniques) + 1):
            if i == 0:
                table[(i, 0)].set_facecolor('#4CAF50')
                table[(i, 1)].set_facecolor('#4CAF50')
                table[(i, 0)].set_text_props(weight='bold', color='white')
                table[(i, 1)].set_text_props(weight='bold', color='white')
            else:
                table[(i, 0)].set_facecolor('#E8F5E9' if i % 2 == 0 else 'white')
                table[(i, 1)].set_facecolor('#E8F5E9' if i % 2 == 0 else 'white')
        
        axes[1].set_title('Data Augmentation Teknikleri', fontsize=13, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.viz_path / "step3_augmentation_info.png", dpi=150, bbox_inches='tight')
        print(f"Augmentation bilgileri: step3_augmentation_info.png")
        plt.close()
        
    def _visualize_step2(self, viz_data, fg_ratios, bg_color):
        print("\nGörselleştirmeler oluşturuluyor...")
        
        n_samples = len(viz_data)
        fig, axes = plt.subplots(n_samples, 4, figsize=(18, 5*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx, data in enumerate(viz_data):
          
            axes[idx, 0].imshow(data['cropped'])
            axes[idx, 0].set_title(f"Kırpılmış (Adım 1)\n{data['path'].split('/')[0]}", fontsize=10)
            axes[idx, 0].axis('off')
            
           
            axes[idx, 1].imshow(data['mask'], cmap='gray')
            axes[idx, 1].set_title(f"Segmentasyon Maskesi\nÖn Plan: {data['foreground_ratio']:.1%}", fontsize=10)
            axes[idx, 1].axis('off')
            
           
            overlay = data['cropped'].copy()
            mask_colored = np.zeros_like(overlay)
            mask_colored[:, :, 1] = data['mask']  # Yeşil kanal
            overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
            axes[idx, 2].imshow(overlay)
            axes[idx, 2].set_title("Maske Overlay", fontsize=10)
            axes[idx, 2].axis('off')
            
           
            axes[idx, 3].imshow(data['removed'])
            axes[idx, 3].set_title(f"Arka Plan Temizlenmiş\nRenk: {bg_color}", fontsize=10)
            axes[idx, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.viz_path / "step2_background_removal_samples.png", dpi=150, bbox_inches='tight')
        print(f"   ✅ Örnek karşılaştırma: step2_background_removal_samples.png")
        plt.close()
        
       
        if len(fg_ratios) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
           
            axes[0].hist(fg_ratios, bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
            axes[0].axvline(np.mean(fg_ratios), color='red', linestyle='--', linewidth=2, 
                          label=f'Ortalama: {np.mean(fg_ratios):.2%}')
            axes[0].set_xlabel('Ön Plan Oranı (Kuş Alanı / Toplam Alan)', fontsize=11)
            axes[0].set_ylabel('Görüntü Sayısı', fontsize=11)
            axes[0].set_title('Ön Plan Oranı Dağılımı', fontsize=13, fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
          
            axes[1].boxplot(fg_ratios, vert=True)
            axes[1].set_ylabel('Ön Plan Oranı', fontsize=11)
            axes[1].set_title('Ön Plan Oranı İstatistikleri', fontsize=13, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            
            stats_text = f'Min: {np.min(fg_ratios):.2%}\n'
            stats_text += f'Q1: {np.percentile(fg_ratios, 25):.2%}\n'
            stats_text += f'Median: {np.median(fg_ratios):.2%}\n'
            stats_text += f'Q3: {np.percentile(fg_ratios, 75):.2%}\n'
            stats_text += f'Max: {np.max(fg_ratios):.2%}\n'
            stats_text += f'Std: {np.std(fg_ratios):.2%}'
            
            axes[1].text(1.15, 0.5, stats_text, transform=axes[1].transAxes,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                        verticalalignment='center', fontsize=10, family='monospace')
            
            plt.tight_layout()
            plt.savefig(self.viz_path / "step2_foreground_ratio_distribution.png", dpi=150, bbox_inches='tight')
            print(f"İstatistik grafikleri: step2_foreground_ratio_distribution.png")
            plt.close()
        
    def _visualize_step1(self, viz_data, crop_ratios):
        print("\nGörselleştirmeler oluşturuluyor...")
        
       
        n_samples = len(viz_data)
        fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx, data in enumerate(viz_data):
            
            axes[idx, 0].imshow(data['original'])
            axes[idx, 0].set_title(f"Orijinal\n{data['path'].split('/')[0]}", fontsize=10)
            axes[idx, 0].axis('off')
            
          
            axes[idx, 1].imshow(data['with_bbox'])
            axes[idx, 1].set_title(f"Bounding Box\n(x:{data['bbox'][0]}, y:{data['bbox'][1]}, w:{data['bbox'][2]}, h:{data['bbox'][3]})", fontsize=9)
            axes[idx, 1].axis('off')
            
           
            axes[idx, 2].imshow(data['cropped'])
            axes[idx, 2].set_title(f"Kırpılmış\nOran: {data['crop_ratio']:.2%}", fontsize=10)
            axes[idx, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.viz_path / "step1_bbox_crop_samples.png", dpi=150, bbox_inches='tight')
        print(f"Örnek karşılaştırma: step1_bbox_crop_samples.png")
        plt.close()
        
       
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        
        axes[0].hist(crop_ratios, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        axes[0].axvline(np.mean(crop_ratios), color='red', linestyle='--', linewidth=2, label=f'Ortalama: {np.mean(crop_ratios):.2%}')
        axes[0].set_xlabel('Kırpma Oranı (Kırpılan Alan / Orijinal Alan)', fontsize=11)
        axes[0].set_ylabel('Görüntü Sayısı', fontsize=11)
        axes[0].set_title('Kırpma Oranı Dağılımı', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
       
        axes[1].boxplot(crop_ratios, vert=True)
        axes[1].set_ylabel('Kırpma Oranı', fontsize=11)
        axes[1].set_title('Kırpma Oranı İstatistikleri', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        
        stats_text = f'Min: {np.min(crop_ratios):.2%}\n'
        stats_text += f'Q1: {np.percentile(crop_ratios, 25):.2%}\n'
        stats_text += f'Median: {np.median(crop_ratios):.2%}\n'
        stats_text += f'Q3: {np.percentile(crop_ratios, 75):.2%}\n'
        stats_text += f'Max: {np.max(crop_ratios):.2%}\n'
        stats_text += f'Std: {np.std(crop_ratios):.2%}'
        
        axes[1].text(1.15, 0.5, stats_text, transform=axes[1].transAxes,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    verticalalignment='center', fontsize=10, family='monospace')
        
        plt.tight_layout()
        plt.savefig(self.viz_path / "step1_crop_ratio_distribution.png", dpi=150, bbox_inches='tight')
        print(f"İstatistik grafikleri: step1_crop_ratio_distribution.png")
        plt.close()
        
    def _save_metadata(self):
      
        metadata_path = self.preprocessing_root / "preprocessing_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        print(f"Metadata kaydedildi: {metadata_path}")


def main():
    print("CUB-200-2011 Dataset Preprocessing Pipeline")
    print("="*60)
    
   
    base_path = r"D:\DeepLearning\archive"
    
    
    pipeline = CUBPreprocessing(base_path)
    
    
    pipeline.load_metadata()
    
    
    pipeline.step1_bbox_crop(visualize_samples=10)
    
    
    pipeline.step2_background_removal(bg_color='black', visualize_samples=10)
    
    print("\n" + "="*60)
    print("Preprocessing tamamlandı!")
    print("="*60)


if __name__ == "__main__":
    main()
