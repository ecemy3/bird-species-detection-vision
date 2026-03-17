import torch
from PIL import Image, ImageOps, ImageEnhance
import random
from pathlib import Path
from tqdm import tqdm
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import shutil


class RandAugment:
    def __init__(self, n=2, m=9):
        self.n = n
        self.m = m
        
    def __call__(self, img):
        ops = [
            self.auto_contrast,
            self.equalize,
            self.rotate,
            self.solarize,
            self.color,
            self.contrast,
            self.brightness,
            self.sharpness,
            self.posterize,
        ]
        
        ops_subset = random.sample(ops, self.n)
        for op in ops_subset:
            img = op(img)
        return img
    
    def auto_contrast(self, img):
        return ImageOps.autocontrast(img)
    
    def equalize(self, img):
        return ImageOps.equalize(img)
    
    def rotate(self, img):
        degrees = (self.m / 10) * 30
        angle = random.uniform(-degrees, degrees)
        return img.rotate(angle, fillcolor=(128, 128, 128))
    
    def solarize(self, img):
        threshold = int((self.m / 10) * 256)
        return ImageOps.solarize(img, threshold)
    
    def color(self, img):
        factor = 1 + (self.m / 10) * 0.9 * random.choice([-1, 1])
        factor = max(0.1, min(2.0, factor))
        return ImageEnhance.Color(img).enhance(factor)
    
    def contrast(self, img):
        factor = 1 + (self.m / 10) * 0.9 * random.choice([-1, 1])
        factor = max(0.1, min(2.0, factor))
        return ImageEnhance.Contrast(img).enhance(factor)
    
    def brightness(self, img):
        factor = 1 + (self.m / 10) * 0.9 * random.choice([-1, 1])
        factor = max(0.1, min(2.0, factor))
        return ImageEnhance.Brightness(img).enhance(factor)
    
    def sharpness(self, img):
        factor = 1 + (self.m / 10) * 0.9 * random.choice([-1, 1])
        factor = max(0.1, min(2.0, factor))
        return ImageEnhance.Sharpness(img).enhance(factor)
    
    def posterize(self, img):
        bits = int(8 - (self.m / 10) * 4)
        bits = max(1, min(8, bits))
        return ImageOps.posterize(img, bits)


def split_and_augment_dataset(step2_dir, step4_dir, train_ratio=0.8, 
                               augmentations_per_image=2, randaugment_n=2, randaugment_m=9):
  
    
    step2_path = Path(step2_dir)
    step4_path = Path(step4_dir)
    
    print("="*80)
    print(" STEP 4: SPLIT + AUGMENT FROM STEP 2")
    print("="*80)
    print(f"Source: {step2_path}")
    print(f"Target: {step4_path}")
    print(f"Train/Val Split: {train_ratio*100:.0f}% / {(1-train_ratio)*100:.0f}%")
    print(f"Augmentations per train image: {augmentations_per_image}")
    print(f"RandAugment: n={randaugment_n}, m={randaugment_m}")
    print("="*80)
    
    rand_augment = RandAugment(n=randaugment_n, m=randaugment_m)
    
    random.seed(42)
    np.random.seed(42)
    
    stats = {
        'source_dir': str(step2_path),
        'target_dir': str(step4_path),
        'train_ratio': train_ratio,
        'augmentations_per_image': augmentations_per_image,
        'randaugment_n': randaugment_n,
        'randaugment_m': randaugment_m,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train': {'classes': 0, 'original': 0, 'augmented': 0, 'total': 0},
        'val': {'classes': 0, 'original': 0, 'total': 0}
    }
    
    classes = sorted([d for d in step2_path.iterdir() if d.is_dir()])
    print(f"\nFound {len(classes)} classes")
    
    print("\n Processing classes...")
    for class_dir in tqdm(classes, desc="Classes"):
        class_name = class_dir.name
        
        image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        
        if len(image_files) == 0:
            continue
        
        random.shuffle(image_files)
        
        train_size = int(len(image_files) * train_ratio)
        train_images = image_files[:train_size]
        val_images = image_files[train_size:]
        
        train_class_dir = step4_path / 'train' / class_name
        val_class_dir = step4_path / 'val' / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)
        
        for img_file in train_images:
            try:
                original_img = Image.open(img_file).convert('RGB')
                
                original_target = train_class_dir / f"{img_file.stem}_original{img_file.suffix}"
                original_img.save(original_target, quality=95)
                stats['train']['original'] += 1
                
                for aug_idx in range(augmentations_per_image):
                    augmented_img = rand_augment(original_img.copy())
                    
                    if random.random() > 0.5:
                        augmented_img = augmented_img.transpose(Image.FLIP_LEFT_RIGHT)
                    
                    aug_target = train_class_dir / f"{img_file.stem}_aug{aug_idx}{img_file.suffix}"
                    augmented_img.save(aug_target, quality=95)
                    stats['train']['augmented'] += 1
                
            except Exception as e:
                print(f"\n Error processing {img_file}: {e}")
                continue
        
        for img_file in val_images:
            try:
                val_target = val_class_dir / img_file.name
                shutil.copy2(img_file, val_target)
                stats['val']['original'] += 1
                
            except Exception as e:
                print(f"\n Error processing {img_file}: {e}")
                continue
    
    stats['train']['classes'] = len(list((step4_path / 'train').iterdir()))
    stats['val']['classes'] = len(list((step4_path / 'val').iterdir()))
    stats['train']['total'] = stats['train']['original'] + stats['train']['augmented']
    stats['val']['total'] = stats['val']['original']
    
    stats_file = step4_path / 'augmentation_statistics.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n" + "="*80)
    print(" DATASET CREATION COMPLETED!")
    print("="*80)
    print(f"\n TRAIN SET:")
    print(f"   Classes: {stats['train']['classes']}")
    print(f"   Original images: {stats['train']['original']:,}")
    print(f"   Augmented images: {stats['train']['augmented']:,}")
    print(f"   Total images: {stats['train']['total']:,}")
    print(f"   Expansion factor: {stats['train']['total'] / stats['train']['original']:.2f}x")
    
    print(f"\n VALIDATION SET:")
    print(f"   Classes: {stats['val']['classes']}")
    print(f"   Original images: {stats['val']['original']:,}")
    print(f"   Total images: {stats['val']['total']:,}")
    
    print(f"\n Statistics saved: {stats_file}")
    
    return stats


def visualize_augmentations(step4_dir, num_samples=8, save_path=None):
    
    print("\n" + "="*80)
    print(" VISUALIZING AUGMENTATIONS")
    print("="*80)
    
    train_path = Path(step4_dir) / 'train'
    
    classes = sorted([d for d in train_path.iterdir() if d.is_dir()])
    random_classes = random.sample(classes, min(num_samples, len(classes)))
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, class_dir in enumerate(random_classes):
        class_name = class_dir.name
        
        original_imgs = list(class_dir.glob('*_original.*'))
        augmented_imgs = list(class_dir.glob('*_aug*'))
        
        if not original_imgs:
            continue
        
        original_img = Image.open(original_imgs[0]).convert('RGB')
        axes[idx, 0].imshow(original_img)
        axes[idx, 0].set_title(f'Original\n{class_name[:25]}', fontsize=9)
        axes[idx, 0].axis('off')
        
        for aug_idx in range(3):
            if aug_idx < len(augmented_imgs):
                aug_img = Image.open(augmented_imgs[aug_idx]).convert('RGB')
                axes[idx, aug_idx + 1].imshow(aug_img)
                axes[idx, aug_idx + 1].set_title(f'RandAugment {aug_idx+1}', fontsize=9)
            axes[idx, aug_idx + 1].axis('off')
    
    plt.suptitle('Step 4: Train Set Augmentation (Original → RandAugment)', 
                 fontsize=14, fontweight='bold', y=0.998)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Visualization saved: {save_path}")
    
    plt.show()
    plt.close()


def visualize_train_val_split(step4_dir, num_classes=6, save_path=None):
    
    print("\n" + "="*80)
    print(" VISUALIZING TRAIN/VAL SPLIT")
    print("="*80)
    
    train_path = Path(step4_dir) / 'train'
    val_path = Path(step4_dir) / 'val'
    
    train_classes = [d for d in train_path.iterdir() if d.is_dir()]
    random_classes = random.sample(train_classes, min(num_classes, len(train_classes)))
    
    fig, axes = plt.subplots(num_classes, 3, figsize=(12, 4*num_classes))
    if num_classes == 1:
        axes = axes.reshape(1, -1)
    
    for idx, train_class in enumerate(random_classes):
        class_name = train_class.name
        val_class = val_path / class_name
        
        train_originals = list(train_class.glob('*_original.*'))
        if train_originals:
            img = Image.open(train_originals[0]).convert('RGB')
            axes[idx, 0].imshow(img)
            axes[idx, 0].set_title(f'TRAIN - Original\n{class_name[:20]}', fontsize=9)
        axes[idx, 0].axis('off')
        
        train_augs = list(train_class.glob('*_aug0.*'))
        if train_augs:
            img = Image.open(train_augs[0]).convert('RGB')
            axes[idx, 1].imshow(img)
            axes[idx, 1].set_title(f'TRAIN - Augmented', fontsize=9)
        axes[idx, 1].axis('off')
        
        if val_class.exists():
            val_imgs = list(val_class.glob('*.jpg')) + list(val_class.glob('*.png'))
            if val_imgs:
                img = Image.open(val_imgs[0]).convert('RGB')
                axes[idx, 2].imshow(img)
                axes[idx, 2].set_title(f'VAL - Original', fontsize=9)
        axes[idx, 2].axis('off')
    
    plt.suptitle('Step 4: Train (with Aug) vs Validation (no Aug)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Split visualization saved: {save_path}")
    
    plt.show()
    plt.close()


def main():
    print("="*80)
    print("🦅 CREATE STEP 4 FROM STEP 2")
    print("="*80)
    
    STEP2_DIR = Path(r"D:\DeepLearning\archive\preprocessing_steps\step2_background_removed")
    STEP4_DIR = Path(r"D:\DeepLearning\archive\preprocessing_steps\step4_new_augmented")
    VIZ_DIR = Path(r"D:\DeepLearning\archive\preprocessing_steps\visualizations")
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    
    if not STEP2_DIR.exists():
        print(f" Error: {STEP2_DIR} does not exist!")
        return
    
    TRAIN_RATIO = 0.8  # 80% train, 20% val
    AUGMENTATIONS_PER_IMAGE = 2  # 2 augmented versions per original (3x total with original)
    RANDAUGMENT_N = 2
    RANDAUGMENT_M = 9
    
    print(f"\n  Configuration:")
    print(f"   Train/Val Split: {TRAIN_RATIO*100:.0f}% / {(1-TRAIN_RATIO)*100:.0f}%")
    print(f"   Augmentations per train image: {AUGMENTATIONS_PER_IMAGE} (+ 1 original = 3x total)")
    print(f"   RandAugment: n={RANDAUGMENT_N}, m={RANDAUGMENT_M}")
    print(f"   Random Horizontal Flip: 50%")
    print(f"\n Starting process...\n")
    
    stats = split_and_augment_dataset(
        step2_dir=STEP2_DIR,
        step4_dir=STEP4_DIR,
        train_ratio=TRAIN_RATIO,
        augmentations_per_image=AUGMENTATIONS_PER_IMAGE,
        randaugment_n=RANDAUGMENT_N,
        randaugment_m=RANDAUGMENT_M
    )
    
    print("\n" + "="*80)
    print("Creating visualizations...")
    print("="*80)
    
    visualize_augmentations(
        step4_dir=STEP4_DIR,
        num_samples=8,
        save_path=VIZ_DIR / 'step4_augmentation_samples.png'
    )
    
    visualize_train_val_split(
        step4_dir=STEP4_DIR,
        num_classes=6,
        save_path=VIZ_DIR / 'step4_train_val_split.png'
    )
    
    print("\n" + "="*80)
    print(" ALL DONE!")
    print("="*80)
    print(f" New dataset: {STEP4_DIR}")
    print(f" Visualizations: {VIZ_DIR}")
    print(f" Ready for training with train_convnext_optimized.py!")
    print("="*80)


if __name__ == "__main__":
    main()
