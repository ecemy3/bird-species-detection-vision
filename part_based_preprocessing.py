import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import shutil
from tqdm import tqdm
import json
import pandas as pd
from PIL import Image, ImageEnhance
import random

class PartBasedPreprocessing:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.data_path = self.base_path / "CUB_200_2011"
        self.images_path = self.data_path / "images"
        self.parts_path = self.data_path / "parts"
        
        self.fala_root = self.base_path / "fala_preprocessing"
        self.fala_root.mkdir(exist_ok=True)
        
        self.coords_data_path = self.fala_root / "coordinates_dataset"
        self.coords_data_path.mkdir(exist_ok=True)
        
        self.viz_path = self.fala_root / "visualizations"
        self.viz_path.mkdir(exist_ok=True)
        
        self.PART_IDS = {
            'Back': 1,
            'Beak': 2,
            'Belly': 3,
            'Breast': 4,
            'Crown': 5,
            'Forehead': 6,
            'Left Eye': 7,
            'Left Leg': 8,
            'Left Wing': 9,
            'Nape': 10,
            'Right Eye': 11,
            'Right Leg': 12,
            'Right Wing': 13,
            'Tail': 14,
            'Throat': 15
        }
        
        self.HEAD_PARTS = ['Beak', 'Left Eye', 'Right Eye', 'Forehead']  # 2, 7, 11, 6
        self.BODY_PARTS = ['Breast', 'Belly', 'Back']  # 4, 3, 1
        
        print("="*70)
        print(" CUB-200-2011 PART-BASED PREPROCESSING PIPELINE")
        print("="*70)
        print(f"Base Path: {self.base_path}")
        print(f"Output Path: {self.fala_root}")
        print(f"\n Head Parts: {', '.join(self.HEAD_PARTS)}")
        print(f" Body Parts: {', '.join(self.BODY_PARTS)}")
        print("="*70)
        
    def load_metadata(self):
        print("\n Metadata yükleniyor...")
        
        self.images_dict = {}
        with open(self.data_path / "images.txt", 'r') as f:
            for line in f:
                img_id, img_path = line.strip().split(' ', 1)
                self.images_dict[int(img_id)] = img_path
        
        self.bbox_dict = {}
        with open(self.data_path / "bounding_boxes.txt", 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                x, y, width, height = map(float, parts[1:5])
                self.bbox_dict[img_id] = {
                    'x': x, 'y': y, 'width': width, 'height': height
                }
        
        self.train_test_dict = {}
        with open(self.data_path / "train_test_split.txt", 'r') as f:
            for line in f:
                img_id, is_train = line.strip().split()
                self.train_test_dict[int(img_id)] = int(is_train)
        
        print(" Part locations yükleniyor...")
        self.part_locs = {}
        with open(self.parts_path / "part_locs.txt", 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                part_id = int(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                visible = int(parts[4])
                
                if img_id not in self.part_locs:
                    self.part_locs[img_id] = {}
                
                self.part_locs[img_id][part_id] = {
                    'x': x,
                    'y': y,
                    'visible': visible
                }
        
        print(f" {len(self.images_dict)} görüntü")
        print(f" {len(self.bbox_dict)} bounding box")
        print(f" {len(self.train_test_dict)} train/test split")
        print(f" {len(self.part_locs)} görüntü için part locations")
        
    def step1_extract_coordinates(self, visualize_samples=15):
        
        print("\n" + "="*70)
        print(" ADIM 1: PART KOORDİNATLARINI BELİRLEME")
        print("="*70)
        
        head_part_ids = [self.PART_IDS[name] for name in self.HEAD_PARTS]
        body_part_ids = [self.PART_IDS[name] for name in self.BODY_PARTS]
        
        print(f"\n Head Part IDs: {head_part_ids} ({self.HEAD_PARTS})")
        print(f" Body Part IDs: {body_part_ids} ({self.BODY_PARTS})")
        
        coords_data = []
        stats = {
            'total_images': 0,
            'head_complete': 0,
            'body_complete': 0,
            'both_complete': 0,
            'head_partial': 0,
            'body_partial': 0,
            'missing_parts': 0
        }
        
        sample_ids = np.random.choice(list(self.images_dict.keys()), 
                                     min(visualize_samples, len(self.images_dict)), 
                                     replace=False)
        viz_data = []
        
        print("\n Koordinatlar işleniyor...")
        for img_id, img_path in tqdm(self.images_dict.items(), desc="Processing"):
            stats['total_images'] += 1
            
            class_name = img_path.split('/')[0]
            is_train = self.train_test_dict.get(img_id, 0)
            bbox = self.bbox_dict.get(img_id, {})
            
            parts = self.part_locs.get(img_id, {})
            
            head_coords = {}
            head_visible_count = 0
            for part_name in self.HEAD_PARTS:
                part_id = self.PART_IDS[part_name]
                if part_id in parts:
                    head_coords[part_name] = {
                        'x': parts[part_id]['x'],
                        'y': parts[part_id]['y'],
                        'visible': parts[part_id]['visible']
                    }
                    if parts[part_id]['visible'] == 1:
                        head_visible_count += 1
                else:
                    head_coords[part_name] = {'x': -1, 'y': -1, 'visible': 0}
            
            body_coords = {}
            body_visible_count = 0
            for part_name in self.BODY_PARTS:
                part_id = self.PART_IDS[part_name]
                if part_id in parts:
                    body_coords[part_name] = {
                        'x': parts[part_id]['x'],
                        'y': parts[part_id]['y'],
                        'visible': parts[part_id]['visible']
                    }
                    if parts[part_id]['visible'] == 1:
                        body_visible_count += 1
                else:
                    body_coords[part_name] = {'x': -1, 'y': -1, 'visible': 0}
            
            
            if head_visible_count == len(self.HEAD_PARTS):
                stats['head_complete'] += 1
            elif head_visible_count > 0:
                stats['head_partial'] += 1
            
            if body_visible_count == len(self.BODY_PARTS):
                stats['body_complete'] += 1
            elif body_visible_count > 0:
                stats['body_partial'] += 1
            
            if head_visible_count == len(self.HEAD_PARTS) and body_visible_count == len(self.BODY_PARTS):
                stats['both_complete'] += 1
            
            if head_visible_count == 0 and body_visible_count == 0:
                stats['missing_parts'] += 1
            
            img_data = {
                'image_id': img_id,
                'image_path': img_path,
                'class_name': class_name,
                'is_train': is_train,
                'bbox': bbox,
                'head_parts': head_coords,
                'body_parts': body_coords,
                'head_visible_count': head_visible_count,
                'body_visible_count': body_visible_count
            }
            coords_data.append(img_data)
            
            if img_id in sample_ids:
                img = cv2.imread(str(self.images_path / img_path))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    viz_data.append({
                        'id': img_id,
                        'path': img_path,
                        'class': class_name,
                        'image': img_rgb,
                        'bbox': bbox,
                        'head_coords': head_coords,
                        'body_coords': body_coords,
                        'head_visible': head_visible_count,
                        'body_visible': body_visible_count
                    })
        
        coords_json_path = self.coords_data_path / "part_coordinates.json"
        with open(coords_json_path, 'w') as f:
            json.dump(coords_data, f, indent=2)
        
        csv_data = []
        for data in coords_data:
            row = {
                'image_id': data['image_id'],
                'image_path': data['image_path'],
                'class_name': data['class_name'],
                'is_train': data['is_train'],
                'bbox_x': data['bbox'].get('x', -1),
                'bbox_y': data['bbox'].get('y', -1),
                'bbox_width': data['bbox'].get('width', -1),
                'bbox_height': data['bbox'].get('height', -1),
                'head_visible_count': data['head_visible_count'],
                'body_visible_count': data['body_visible_count']
            }
            
            for part_name in self.HEAD_PARTS:
                row[f'head_{part_name}_x'] = data['head_parts'][part_name]['x']
                row[f'head_{part_name}_y'] = data['head_parts'][part_name]['y']
                row[f'head_{part_name}_visible'] = data['head_parts'][part_name]['visible']
            
            for part_name in self.BODY_PARTS:
                row[f'body_{part_name}_x'] = data['body_parts'][part_name]['x']
                row[f'body_{part_name}_y'] = data['body_parts'][part_name]['y']
                row[f'body_{part_name}_visible'] = data['body_parts'][part_name]['visible']
            
            csv_data.append(row)
        
        df = pd.DataFrame(csv_data)
        csv_path = self.coords_data_path / "part_coordinates.csv"
        df.to_csv(csv_path, index=False)
        
        stats_path = self.coords_data_path / "coordinates_statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
       
        print("\n" + "="*70)
        print(" KOORDİNAT İSTATİSTİKLERİ")
        print("="*70)
        print(f"Toplam Görüntü: {stats['total_images']}")
        print(f"\n Head Parts (Kafa):")
        print(f"    Tüm head parts görünür: {stats['head_complete']} ({stats['head_complete']/stats['total_images']*100:.1f}%)")
        print(f"     Kısmi head parts: {stats['head_partial']} ({stats['head_partial']/stats['total_images']*100:.1f}%)")
        print(f"\n Body Parts (Gövde):")
        print(f"    Tüm body parts görünür: {stats['body_complete']} ({stats['body_complete']/stats['total_images']*100:.1f}%)")
        print(f"     Kısmi body parts: {stats['body_partial']} ({stats['body_partial']/stats['total_images']*100:.1f}%)")
        print(f"\n Her İki Grup Tam: {stats['both_complete']} ({stats['both_complete']/stats['total_images']*100:.1f}%)")
        print(f" Part Eksik: {stats['missing_parts']} ({stats['missing_parts']/stats['total_images']*100:.1f}%)")
        print("="*70)
        
        print(f"\n Koordinat verisi kaydedildi:")
        print(f"   JSON: {coords_json_path}")
        print(f"   CSV: {csv_path}")
        print(f"   Stats: {stats_path}")
        
        if len(viz_data) > 0:
            self._visualize_coordinates(viz_data, stats)
        
        return coords_data, stats
    
    def _visualize_coordinates(self, viz_data, stats):
       
        print("\n Görselleştirmeler oluşturuluyor...")
        
        HEAD_COLOR = (255, 0, 0)      # Kırmızı
        BODY_COLOR = (0, 255, 0)      # Yeşil
        BBOX_COLOR = (255, 255, 0)    # Sarı
        
        n_samples = min(9, len(viz_data))
        fig = plt.figure(figsize=(20, 15))
        
        for idx in range(n_samples):
            data = viz_data[idx]
            img = data['image'].copy()
            h, w = img.shape[:2]
            
            bbox = data['bbox']
            if bbox:
                x, y = int(bbox['x']), int(bbox['y'])
                bw, bh = int(bbox['width']), int(bbox['height'])
                cv2.rectangle(img, (x, y), (x+bw, y+bh), BBOX_COLOR, 2)
            
            head_points = []
            for part_name, coords in data['head_coords'].items():
                if coords['visible'] == 1:
                    px, py = int(coords['x']), int(coords['y'])
                    cv2.circle(img, (px, py), 5, HEAD_COLOR, -1)
                    cv2.putText(img, part_name[:4], (px+8, py+5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, HEAD_COLOR, 1)
                    head_points.append((px, py))
            
            if len(head_points) >= 3:
                head_points_np = np.array(head_points, dtype=np.int32)
                overlay = img.copy()
                cv2.fillPoly(overlay, [head_points_np], HEAD_COLOR)
                img = cv2.addWeighted(img, 0.9, overlay, 0.1, 0)
            
            body_points = []
            for part_name, coords in data['body_coords'].items():
                if coords['visible'] == 1:
                    px, py = int(coords['x']), int(coords['y'])
                    cv2.circle(img, (px, py), 5, BODY_COLOR, -1)
                    cv2.putText(img, part_name[:4], (px+8, py+5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, BODY_COLOR, 1)
                    body_points.append((px, py))
            
            if len(body_points) >= 3:
                body_points_np = np.array(body_points, dtype=np.int32)
                overlay = img.copy()
                cv2.fillPoly(overlay, [body_points_np], BODY_COLOR)
                img = cv2.addWeighted(img, 0.9, overlay, 0.1, 0)
            
            ax = plt.subplot(3, 3, idx + 1)
            ax.imshow(img)
            ax.set_title(f"{data['class'][:30]}\nHead: {data['head_visible']}/{len(self.HEAD_PARTS)} | Body: {data['body_visible']}/{len(self.BODY_PARTS)}", 
                        fontsize=9)
            ax.axis('off')
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=np.array(HEAD_COLOR)/255, label='Head Parts (Kafa)'),
            Patch(facecolor=np.array(BODY_COLOR)/255, label='Body Parts (Gövde)'),
            Patch(facecolor=np.array(BBOX_COLOR)/255, label='Bounding Box', alpha=0.3)
        ]
        fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=12, 
                  bbox_to_anchor=(0.5, 0.98))
        
        plt.suptitle('Part-Based Coordinate Visualization', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        
        viz_path1 = self.viz_path / "step1_part_coordinates_samples.png"
        plt.savefig(viz_path1, dpi=150, bbox_inches='tight')
        print(f" Koordinat örnekleri: {viz_path1}")
        plt.close()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax = axes[0, 0]
        categories = ['Head\nComplete', 'Head\nPartial', 'Body\nComplete', 'Body\nPartial', 'Both\nComplete', 'Missing\nParts']
        values = [
            stats['head_complete'],
            stats['head_partial'],
            stats['body_complete'],
            stats['body_partial'],
            stats['both_complete'],
            stats['missing_parts']
        ]
        colors = ['#FF6B6B', '#FFA07A', '#90EE90', '#98FB98', '#4CAF50', '#FF4444']
        bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(val)}\n({val/stats["total_images"]*100:.1f}%)',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_ylabel('Görüntü Sayısı', fontsize=12, fontweight='bold')
        ax.set_title('Part Visibility Dağılımı', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax = axes[0, 1]
        x = np.arange(2)
        width = 0.35
        
        complete_counts = [stats['head_complete'], stats['body_complete']]
        partial_counts = [stats['head_partial'], stats['body_partial']]
        
        bars1 = ax.bar(x - width/2, complete_counts, width, label='Complete (Tam)', 
                      color='#4CAF50', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, partial_counts, width, label='Partial (Kısmi)', 
                      color='#FFA726', alpha=0.8, edgecolor='black')
        
        ax.set_ylabel('Görüntü Sayısı', fontsize=12, fontweight='bold')
        ax.set_title('Head vs Body Part Karşılaştırması', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Head Parts', 'Body Parts'], fontsize=11, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax = axes[1, 0]
        ax.axis('off')
        
        table_data = []
        table_data.append(['HEAD PARTS (KAFA)', '', ''])
        for part_name in self.HEAD_PARTS:
            part_id = self.PART_IDS[part_name]
            table_data.append([part_name, f'ID: {part_id}', '🔴'])
        
        table_data.append(['', '', ''])
        table_data.append(['BODY PARTS (GÖVDE)', '', ''])
        for part_name in self.BODY_PARTS:
            part_id = self.PART_IDS[part_name]
            table_data.append([part_name, f'ID: {part_id}', '🟢'])
        
        table = ax.table(cellText=table_data, cellLoc='left', loc='center', 
                        colWidths=[0.5, 0.3, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        for i in range(len(table_data)):
            for j in range(3):
                cell = table[(i, j)]
                if 'HEAD PARTS' in str(table_data[i][0]):
                    cell.set_facecolor('#FFE4E1')
                    cell.set_text_props(weight='bold', size=12)
                elif 'BODY PARTS' in str(table_data[i][0]):
                    cell.set_facecolor('#E8F5E9')
                    cell.set_text_props(weight='bold', size=12)
                elif table_data[i][0] in self.HEAD_PARTS:
                    cell.set_facecolor('#FFF0F0')
                elif table_data[i][0] in self.BODY_PARTS:
                    cell.set_facecolor('#F0FFF0')
        
        ax.set_title('Part Definitions', fontsize=14, fontweight='bold', pad=20)
        
        ax = axes[1, 1]
        
        usable_head = stats['head_complete'] + stats['head_partial']
        usable_body = stats['body_complete'] + stats['body_partial']
        both_usable = stats['both_complete']
        
        labels = [
            f'Both Complete\n{both_usable}',
            f'Head Only\n{usable_head - both_usable}',
            f'Body Only\n{usable_body - both_usable}',
            f'Missing\n{stats["missing_parts"]}'
        ]
        sizes = [
            both_usable,
            usable_head - both_usable,
            usable_body - both_usable,
            stats['missing_parts']
        ]
        colors_pie = ['#4CAF50', '#FF6B6B', '#90EE90', '#FFCDD2']
        explode = (0.1, 0, 0, 0)
        
        wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels,
                                          colors=colors_pie, autopct='%1.1f%%',
                                          shadow=True, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('black')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)
        
        ax.set_title('Part Coverage Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        viz_path2 = self.viz_path / "step1_statistics.png"
        plt.savefig(viz_path2, dpi=150, bbox_inches='tight')
        print(f" İstatistik grafikleri: {viz_path2}")
        plt.close()
        
        print(f"\n Tüm görselleştirmeler başarıyla oluşturuldu!")
    
    def step2_crop_regions(self, coords_data, head_scale=0.3, body_scale=0.5, visualize_samples=12):
       
        print("\n" + "="*70)
        print("  ADIM 2: ÜÇ BÖLGE KIRPMA (THREE-STREAM CROPPING)")
        print("="*70)
        print(f" Head Scale: {head_scale} (bbox boyutunun %{head_scale*100:.0f}'i)")
        print(f" Body Scale: {body_scale} (bbox boyutunun %{body_scale*100:.0f}'i)")
        
        self.stream_global_path = self.fala_root / "stream_global"
        self.stream_head_path = self.fala_root / "stream_head"
        self.stream_body_path = self.fala_root / "stream_body"
        
        for stream_path in [self.stream_global_path, self.stream_head_path, self.stream_body_path]:
            stream_path.mkdir(exist_ok=True)
        
        print("\n Klasör yapısı oluşturuluyor...")
        unique_classes = set()
        for data in coords_data:
            unique_classes.add(data['class_name'])
        
        for class_name in tqdm(unique_classes, desc="Classes"):
            (self.stream_global_path / class_name).mkdir(exist_ok=True)
            (self.stream_head_path / class_name).mkdir(exist_ok=True)
            (self.stream_body_path / class_name).mkdir(exist_ok=True)
        
        stats = {
            'total_processed': 0,
            'global_success': 0,
            'head_success': 0,
            'body_success': 0,
            'head_failed': 0,
            'body_failed': 0,
            'head_crop_sizes': [],
            'body_crop_sizes': [],
            'global_crop_sizes': []
        }
        
        sample_indices = np.random.choice(len(coords_data), 
                                         min(visualize_samples, len(coords_data)), 
                                         replace=False)
        viz_data = []
        
        print("\n  Bölgeler kırpılıyor...")
        for idx, data in enumerate(tqdm(coords_data, desc="Cropping")):
            try:
                img_id = data['image_id']
                img_path = data['image_path']
                class_name = data['class_name']
                bbox = data['bbox']
                head_coords = data['head_parts']
                body_coords = data['body_parts']
                
                img = cv2.imread(str(self.images_path / img_path))
                if img is None:
                    continue
                
                img_h, img_w = img.shape[:2]
                stats['total_processed'] += 1
                
                x, y = int(bbox['x']), int(bbox['y'])
                w, h = int(bbox['width']), int(bbox['height'])
                
                x = max(0, x)
                y = max(0, y)
                w = min(w, img_w - x)
                h = min(h, img_h - y)
                
                global_crop = img[y:y+h, x:x+w]
                
                if global_crop.size > 0:
                    output_path = self.stream_global_path / class_name / Path(img_path).name
                    cv2.imwrite(str(output_path), global_crop)
                    stats['global_success'] += 1
                    stats['global_crop_sizes'].append((w, h))
                
               
                head_points = []
                for part_name in self.HEAD_PARTS:
                    if head_coords[part_name]['visible'] == 1:
                        head_points.append([
                            head_coords[part_name]['x'],
                            head_coords[part_name]['y']
                        ])
                
                if len(head_points) >= 2:  
                    head_points = np.array(head_points)
                    head_center_x = int(np.mean(head_points[:, 0]))
                    head_center_y = int(np.mean(head_points[:, 1]))
                    
                    crop_size = int(min(w, h) * head_scale)
                    
                    head_x1 = max(0, head_center_x - crop_size // 2)
                    head_y1 = max(0, head_center_y - crop_size // 2)
                    head_x2 = min(img_w, head_x1 + crop_size)
                    head_y2 = min(img_h, head_y1 + crop_size)
                    
                    if head_x2 - head_x1 < crop_size:
                        head_x1 = max(0, head_x2 - crop_size)
                    if head_y2 - head_y1 < crop_size:
                        head_y1 = max(0, head_y2 - crop_size)
                    
                    head_crop = img[head_y1:head_y2, head_x1:head_x2]
                    
                    if head_crop.size > 0:
                        output_path = self.stream_head_path / class_name / Path(img_path).name
                        cv2.imwrite(str(output_path), head_crop)
                        stats['head_success'] += 1
                        stats['head_crop_sizes'].append((head_x2 - head_x1, head_y2 - head_y1))
                    else:
                        stats['head_failed'] += 1
                else:
                    stats['head_failed'] += 1
                
                body_points = []
                for part_name in self.BODY_PARTS:
                    if body_coords[part_name]['visible'] == 1:
                        body_points.append([
                            body_coords[part_name]['x'],
                            body_coords[part_name]['y']
                        ])
                
                if len(body_points) >= 2:  
                    body_points = np.array(body_points)
                    body_center_x = int(np.mean(body_points[:, 0]))
                    body_center_y = int(np.mean(body_points[:, 1]))
                    
                    crop_size = int(min(w, h) * body_scale)
                    
                    body_x1 = max(0, body_center_x - crop_size // 2)
                    body_y1 = max(0, body_center_y - crop_size // 2)
                    body_x2 = min(img_w, body_x1 + crop_size)
                    body_y2 = min(img_h, body_y1 + crop_size)
                    
                    if body_x2 - body_x1 < crop_size:
                        body_x1 = max(0, body_x2 - crop_size)
                    if body_y2 - body_y1 < crop_size:
                        body_y1 = max(0, body_y2 - crop_size)
                    
                    body_crop = img[body_y1:body_y2, body_x1:body_x2]
                    
                    if body_crop.size > 0:
                        output_path = self.stream_body_path / class_name / Path(img_path).name
                        cv2.imwrite(str(output_path), body_crop)
                        stats['body_success'] += 1
                        stats['body_crop_sizes'].append((body_x2 - body_x1, body_y2 - body_y1))
                    else:
                        stats['body_failed'] += 1
                else:
                    stats['body_failed'] += 1
                
                if idx in sample_indices:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    viz_sample = {
                        'id': img_id,
                        'path': img_path,
                        'class': class_name,
                        'original': img_rgb,
                        'bbox': (x, y, w, h),
                        'global_crop': cv2.cvtColor(global_crop, cv2.COLOR_BGR2RGB) if global_crop.size > 0 else None,
                        'head_crop': cv2.cvtColor(head_crop, cv2.COLOR_BGR2RGB) if len(head_points) >= 2 and head_crop.size > 0 else None,
                        'body_crop': cv2.cvtColor(body_crop, cv2.COLOR_BGR2RGB) if len(body_points) >= 2 and body_crop.size > 0 else None,
                        'head_center': (head_center_x, head_center_y) if len(head_points) >= 2 else None,
                        'body_center': (body_center_x, body_center_y) if len(body_points) >= 2 else None,
                        'head_box': (head_x1, head_y1, head_x2, head_y2) if len(head_points) >= 2 else None,
                        'body_box': (body_x1, body_y1, body_x2, body_y2) if len(body_points) >= 2 else None
                    }
                    viz_data.append(viz_sample)
                    
            except Exception as e:
                print(f"\n Hata (ID: {img_id}): {str(e)}")
                continue
        
        stats_summary = {
            'total_processed': stats['total_processed'],
            'global_stream': {
                'success': stats['global_success'],
                'success_rate': stats['global_success'] / stats['total_processed'] * 100,
                'avg_size': {
                    'width': int(np.mean([s[0] for s in stats['global_crop_sizes']])) if stats['global_crop_sizes'] else 0,
                    'height': int(np.mean([s[1] for s in stats['global_crop_sizes']])) if stats['global_crop_sizes'] else 0
                }
            },
            'head_stream': {
                'success': stats['head_success'],
                'failed': stats['head_failed'],
                'success_rate': stats['head_success'] / stats['total_processed'] * 100,
                'avg_size': {
                    'width': int(np.mean([s[0] for s in stats['head_crop_sizes']])) if stats['head_crop_sizes'] else 0,
                    'height': int(np.mean([s[1] for s in stats['head_crop_sizes']])) if stats['head_crop_sizes'] else 0
                }
            },
            'body_stream': {
                'success': stats['body_success'],
                'failed': stats['body_failed'],
                'success_rate': stats['body_success'] / stats['total_processed'] * 100,
                'avg_size': {
                    'width': int(np.mean([s[0] for s in stats['body_crop_sizes']])) if stats['body_crop_sizes'] else 0,
                    'height': int(np.mean([s[1] for s in stats['body_crop_sizes']])) if stats['body_crop_sizes'] else 0
                }
            }
        }
        
        stats_path = self.fala_root / "stream_cropping_statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats_summary, f, indent=2)
        
        print("\n" + "="*70)
        print(" KIRPMA İSTATİSTİKLERİ")
        print("="*70)
        print(f"Toplam İşlenen: {stats['total_processed']}")
        print(f"\n GLOBAL STREAM (Full Bird):")
        print(f"    Başarılı: {stats['global_success']} ({stats_summary['global_stream']['success_rate']:.1f}%)")
        print(f"    Ortalama boyut: {stats_summary['global_stream']['avg_size']['width']}x{stats_summary['global_stream']['avg_size']['height']}")
        
        print(f"\n HEAD STREAM (Kafa Bölgesi):")
        print(f"    Başarılı: {stats['head_success']} ({stats_summary['head_stream']['success_rate']:.1f}%)")
        print(f"    Başarısız: {stats['head_failed']}")
        print(f"    Ortalama boyut: {stats_summary['head_stream']['avg_size']['width']}x{stats_summary['head_stream']['avg_size']['height']}")
        
        print(f"\n BODY STREAM (Gövde Bölgesi):")
        print(f"    Başarılı: {stats['body_success']} ({stats_summary['body_stream']['success_rate']:.1f}%)")
        print(f"    Başarısız: {stats['body_failed']}")
        print(f"    Ortalama boyut: {stats_summary['body_stream']['avg_size']['width']}x{stats_summary['body_stream']['avg_size']['height']}")
        print("="*70)
        
        print(f"\n İstatistikler kaydedildi: {stats_path}")
        
        if len(viz_data) > 0:
            self._visualize_streams(viz_data, stats_summary)
        
        return stats_summary
    
    def _visualize_streams(self, viz_data, stats):
       
        print("\n Stream görselleştirmeleri oluşturuluyor...")
        
        n_samples = min(8, len(viz_data))
        fig, axes = plt.subplots(n_samples, 5, figsize=(22, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx in range(n_samples):
            data = viz_data[idx]
            
            img_marked = data['original'].copy()
            
            x, y, w, h = data['bbox']
            cv2.rectangle(img_marked, (x, y), (x+w, y+h), (255, 255, 0), 3)
            
            if data['head_box'] is not None:
                hx1, hy1, hx2, hy2 = data['head_box']
                cv2.rectangle(img_marked, (hx1, hy1), (hx2, hy2), (255, 0, 0), 2)
                if data['head_center'] is not None:
                    cv2.circle(img_marked, data['head_center'], 5, (255, 0, 0), -1)
            
            if data['body_box'] is not None:
                bx1, by1, bx2, by2 = data['body_box']
                cv2.rectangle(img_marked, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                if data['body_center'] is not None:
                    cv2.circle(img_marked, data['body_center'], 5, (0, 255, 0), -1)
            
            axes[idx, 0].imshow(img_marked)
            axes[idx, 0].set_title(f"Original + Regions\n{data['class'][:25]}", fontsize=9, fontweight='bold')
            axes[idx, 0].axis('off')
            
            if data['global_crop'] is not None:
                axes[idx, 1].imshow(data['global_crop'])
                axes[idx, 1].set_title(f"Global Stream\n{data['global_crop'].shape[1]}x{data['global_crop'].shape[0]}", 
                                      fontsize=9)
            else:
                axes[idx, 1].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[idx, 1].transAxes)
            axes[idx, 1].axis('off')
            
            if data['head_crop'] is not None:
                axes[idx, 2].imshow(data['head_crop'])
                axes[idx, 2].set_title(f"Head Stream\n{data['head_crop'].shape[1]}x{data['head_crop'].shape[0]}", 
                                      fontsize=9, color='red')
            else:
                axes[idx, 2].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[idx, 2].transAxes)
            axes[idx, 2].axis('off')
            
            if data['body_crop'] is not None:
                axes[idx, 3].imshow(data['body_crop'])
                axes[idx, 3].set_title(f"Body Stream\n{data['body_crop'].shape[1]}x{data['body_crop'].shape[0]}", 
                                      fontsize=9, color='green')
            else:
                axes[idx, 3].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[idx, 3].transAxes)
            axes[idx, 3].axis('off')
            
            axes[idx, 4].axis('off')
            info_text = f"Image ID: {data['id']}\n\n"
            info_text += " Regions:\n"
            info_text += " Global (Full Bird)\n"
            info_text += " Head (Kafa)\n"
            info_text += " Body (Gövde)\n\n"
            info_text += f"Bbox: {data['bbox'][2]}x{data['bbox'][3]}"
            
            axes[idx, 4].text(0.1, 0.5, info_text,
                            transform=axes[idx, 4].transAxes,
                            fontsize=8, verticalalignment='center',
                            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        plt.suptitle('Three-Stream Cropping Visualization', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        viz_path1 = self.viz_path / "step2_three_stream_samples.png"
        plt.savefig(viz_path1, dpi=150, bbox_inches='tight')
        print(f" Stream örnekleri: {viz_path1}")
        plt.close()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax = axes[0, 0]
        streams = ['Global\nStream', 'Head\nStream', 'Body\nStream']
        success_rates = [
            stats['global_stream']['success_rate'],
            stats['head_stream']['success_rate'],
            stats['body_stream']['success_rate']
        ]
        colors = ['#FFC107', '#F44336', '#4CAF50']
        
        bars = ax.bar(streams, success_rates, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, rate in zip(bars, success_rates):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{rate:.1f}%',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title('Stream Success Rates', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.grid(True, alpha=0.3, axis='y')
        
        ax = axes[0, 1]
        x = np.arange(3)
        widths = [
            stats['global_stream']['avg_size']['width'],
            stats['head_stream']['avg_size']['width'],
            stats['body_stream']['avg_size']['width']
        ]
        heights = [
            stats['global_stream']['avg_size']['height'],
            stats['head_stream']['avg_size']['height'],
            stats['body_stream']['avg_size']['height']
        ]
        
        width_bar = 0.35
        bars1 = ax.bar(x - width_bar/2, widths, width_bar, label='Width', 
                      color='steelblue', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width_bar/2, heights, width_bar, label='Height', 
                      color='coral', alpha=0.8, edgecolor='black')
        
        ax.set_ylabel('Pixels', fontsize=12, fontweight='bold')
        ax.set_title('Average Crop Sizes', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Global', 'Head', 'Body'], fontsize=11, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=9)
        
        ax = axes[1, 0]
        
        categories = ['Global\nSuccess', 'Head\nSuccess', 'Head\nFailed', 'Body\nSuccess', 'Body\nFailed']
        values = [
            stats['global_stream']['success'],
            stats['head_stream']['success'],
            stats['head_stream']['failed'],
            stats['body_stream']['success'],
            stats['body_stream']['failed']
        ]
        colors_bar = ['#FFC107', '#4CAF50', '#FF5252', '#66BB6A', '#EF5350']
        
        bars = ax.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(val)}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel('Image Count', fontsize=12, fontweight='bold')
        ax.set_title('Stream Processing Results', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax = axes[1, 1]
        ax.axis('off')
        
        table_data = [
            ['Stream', 'Success', 'Rate', 'Avg Size'],
            [' Global', f"{stats['global_stream']['success']}", 
             f"{stats['global_stream']['success_rate']:.1f}%",
             f"{stats['global_stream']['avg_size']['width']}x{stats['global_stream']['avg_size']['height']}"],
            [' Head', f"{stats['head_stream']['success']}", 
             f"{stats['head_stream']['success_rate']:.1f}%",
             f"{stats['head_stream']['avg_size']['width']}x{stats['head_stream']['avg_size']['height']}"],
            [' Body', f"{stats['body_stream']['success']}", 
             f"{stats['body_stream']['success_rate']:.1f}%",
             f"{stats['body_stream']['avg_size']['width']}x{stats['body_stream']['avg_size']['height']}"]
        ]
        
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.25, 0.25, 0.25, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 3)
        
        for i in range(len(table_data)):
            for j in range(4):
                cell = table[(i, j)]
                if i == 0:
                    cell.set_facecolor('#2196F3')
                    cell.set_text_props(weight='bold', color='white', size=12)
                elif i == 1:
                    cell.set_facecolor('#FFF9C4')
                elif i == 2:
                    cell.set_facecolor('#FFCDD2')
                elif i == 3:
                    cell.set_facecolor('#C8E6C9')
        
        ax.set_title('Stream Statistics Summary', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        viz_path2 = self.viz_path / "step2_stream_statistics.png"
        plt.savefig(viz_path2, dpi=150, bbox_inches='tight')
        print(f" İstatistik grafikleri: {viz_path2}")
        plt.close()
        
        print(f"\n Tüm görselleştirmeler başarıyla oluşturuldu!")
    
    def step3_stream_specific_augmentation(self, target_size=224, augment_multiplier=3, 
                                          train_split=0.8, seed=42, visualize_samples=12):
        
        print("\n" + "="*70)
        print(" ADIM 3: STREAM-SPECIFIC AUGMENTATION")
        print("="*70)
        print(f"Hedef boyut: {target_size}x{target_size}")
        print(f"Augmentation çarpanı: {augment_multiplier}x (sadece train)")
        print(f"Train/Val split: {train_split:.1%} / {1-train_split:.1%}")
        
        random.seed(seed)
        np.random.seed(seed)
        
        self.aug_global_train = self.fala_root / "augmented_streams" / "global" / "train"
        self.aug_global_val = self.fala_root / "augmented_streams" / "global" / "val"
        self.aug_head_train = self.fala_root / "augmented_streams" / "head" / "train"
        self.aug_head_val = self.fala_root / "augmented_streams" / "head" / "val"
        self.aug_body_train = self.fala_root / "augmented_streams" / "body" / "train"
        self.aug_body_val = self.fala_root / "augmented_streams" / "body" / "val"
        
        for path in [self.aug_global_train, self.aug_global_val, 
                    self.aug_head_train, self.aug_head_val,
                    self.aug_body_train, self.aug_body_val]:
            path.mkdir(parents=True, exist_ok=True)
        
        print("\n Klasör yapısı oluşturuluyor...")
        class_dirs = [d for d in self.stream_global_path.iterdir() if d.is_dir()]
        
        for class_dir in tqdm(class_dirs, desc="Classes"):
            class_name = class_dir.name
            (self.aug_global_train / class_name).mkdir(exist_ok=True)
            (self.aug_global_val / class_name).mkdir(exist_ok=True)
            (self.aug_head_train / class_name).mkdir(exist_ok=True)
            (self.aug_head_val / class_name).mkdir(exist_ok=True)
            (self.aug_body_train / class_name).mkdir(exist_ok=True)
            (self.aug_body_val / class_name).mkdir(exist_ok=True)
        
        print("\n Train/Val split yapılıyor...")
        train_val_split = {}
        
        for class_dir in class_dirs:
            class_name = class_dir.name
            global_images = list((self.stream_global_path / class_name).glob("*.jpg"))
            
            n_train = int(len(global_images) * train_split)
            random.shuffle(global_images)
            
            train_images = [img.name for img in global_images[:n_train]]
            val_images = [img.name for img in global_images[n_train:]]
            
            train_val_split[class_name] = {
                'train': train_images,
                'val': val_images
            }
        
        stats = {
            'total_classes': len(class_dirs),
            'global': {'train_original': 0, 'train_augmented': 0, 'val': 0},
            'head': {'train_original': 0, 'train_augmented': 0, 'val': 0},
            'body': {'train_original': 0, 'train_augmented': 0, 'val': 0},
            'augmentation_techniques': {
                'global': ['RandomRotation (±15°)', 'HorizontalFlip', 'ColorJitter', 'RandomResizedCrop'],
                'head': ['Small Rotation (±10°)', 'HorizontalFlip', 'ColorJitter', 'Crop Jitter (±5-10%)'],
                'body': ['Small Rotation (±10°)', 'HorizontalFlip', 'ColorJitter', 'Cutout/Random Erasing']
            }
        }
        
        viz_data = {'global': [], 'head': [], 'body': []}
        viz_sample_count = 0
        
        print("\n Augmentation uygulanıyor...")
        
        for class_dir in tqdm(class_dirs, desc="Classes"):
            class_name = class_dir.name
            train_imgs = train_val_split[class_name]['train']
            val_imgs = train_val_split[class_name]['val']
            
            for img_name in train_imgs:
                global_path = self.stream_global_path / class_name / img_name
                if not global_path.exists():
                    continue
                
                img_pil = Image.open(global_path).convert('RGB')
                stats['global']['train_original'] += 1
                
                for aug_idx in range(augment_multiplier):
                    aug_img = self._augment_global(img_pil, target_size)
                    
                    output_name = f"{Path(img_name).stem}_aug{aug_idx}.jpg"
                    output_path = self.aug_global_train / class_name / output_name
                    aug_img.save(str(output_path), quality=95)
                    stats['global']['train_augmented'] += 1
                    
                    if viz_sample_count < visualize_samples and aug_idx == 0:
                        viz_data['global'].append({
                            'class': class_name,
                            'original': np.array(img_pil),
                            'augmented': np.array(aug_img)
                        })
            
            for img_name in val_imgs:
                global_path = self.stream_global_path / class_name / img_name
                if not global_path.exists():
                    continue
                
                img_pil = Image.open(global_path).convert('RGB')
                val_img = self._resize_center_crop(img_pil, target_size)
                
                output_path = self.aug_global_val / class_name / img_name
                val_img.save(str(output_path), quality=95)
                stats['global']['val'] += 1
            
            for img_name in train_imgs:
                head_path = self.stream_head_path / class_name / img_name
                if not head_path.exists():
                    continue
                
                img_pil = Image.open(head_path).convert('RGB')
                stats['head']['train_original'] += 1
                
                for aug_idx in range(augment_multiplier):
                    aug_img = self._augment_head(img_pil, target_size)
                    
                    output_name = f"{Path(img_name).stem}_aug{aug_idx}.jpg"
                    output_path = self.aug_head_train / class_name / output_name
                    aug_img.save(str(output_path), quality=95)
                    stats['head']['train_augmented'] += 1
                    
                    if viz_sample_count < visualize_samples and aug_idx == 0:
                        viz_data['head'].append({
                            'class': class_name,
                            'original': np.array(img_pil),
                            'augmented': np.array(aug_img)
                        })
            
            for img_name in val_imgs:
                head_path = self.stream_head_path / class_name / img_name
                if not head_path.exists():
                    continue
                
                img_pil = Image.open(head_path).convert('RGB')
                val_img = self._resize_center_crop(img_pil, target_size)
                
                output_path = self.aug_head_val / class_name / img_name
                val_img.save(str(output_path), quality=95)
                stats['head']['val'] += 1
            
            for img_name in train_imgs:
                body_path = self.stream_body_path / class_name / img_name
                if not body_path.exists():
                    continue
                
                img_pil = Image.open(body_path).convert('RGB')
                stats['body']['train_original'] += 1
                
                for aug_idx in range(augment_multiplier):
                    aug_img = self._augment_body(img_pil, target_size)
                    
                    output_name = f"{Path(img_name).stem}_aug{aug_idx}.jpg"
                    output_path = self.aug_body_train / class_name / output_name
                    aug_img.save(str(output_path), quality=95)
                    stats['body']['train_augmented'] += 1
                    
                    if viz_sample_count < visualize_samples and aug_idx == 0:
                        viz_data['body'].append({
                            'class': class_name,
                            'original': np.array(img_pil),
                            'augmented': np.array(aug_img)
                        })
                        viz_sample_count += 1
            
            for img_name in val_imgs:
                body_path = self.stream_body_path / class_name / img_name
                if not body_path.exists():
                    continue
                
                img_pil = Image.open(body_path).convert('RGB')
                val_img = self._resize_center_crop(img_pil, target_size)
                
                output_path = self.aug_body_val / class_name / img_name
                val_img.save(str(output_path), quality=95)
                stats['body']['val'] += 1
        
        stats_path = self.fala_root / "augmentation_statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("\n" + "="*70)
        print(" AUGMENTATION İSTATİSTİKLERİ")
        print("="*70)
        print(f"Toplam Sınıf: {stats['total_classes']}")
        
        print(f"\n GLOBAL STREAM:")
        print(f"   Train Original: {stats['global']['train_original']}")
        print(f"   Train Augmented: {stats['global']['train_augmented']} (x{augment_multiplier})")
        print(f"   Validation: {stats['global']['val']}")
        print(f"   Techniques: {', '.join(stats['augmentation_techniques']['global'])}")
        
        print(f"\n HEAD STREAM:")
        print(f"   Train Original: {stats['head']['train_original']}")
        print(f"   Train Augmented: {stats['head']['train_augmented']} (x{augment_multiplier})")
        print(f"   Validation: {stats['head']['val']}")
        print(f"   Techniques: {', '.join(stats['augmentation_techniques']['head'])}")
        
        print(f"\n BODY STREAM:")
        print(f"   Train Original: {stats['body']['train_original']}")
        print(f"   Train Augmented: {stats['body']['train_augmented']} (x{augment_multiplier})")
        print(f"   Validation: {stats['body']['val']}")
        print(f"   Techniques: {', '.join(stats['augmentation_techniques']['body'])}")
        print("="*70)
        
        print(f"\n💾 İstatistikler kaydedildi: {stats_path}")
        
        if any(len(v) > 0 for v in viz_data.values()):
            self._visualize_augmentations(viz_data, stats)
        
        return stats
    
    def _augment_global(self, img_pil, target_size):
        w, h = img_pil.size
        scale = random.uniform(0.8, 1.0)
        aspect_ratio = random.uniform(0.9, 1.1)
        
        new_w = int(w * scale)
        new_h = int(new_w / aspect_ratio)
        new_h = min(new_h, h)
        
        left = random.randint(0, max(0, w - new_w))
        top = random.randint(0, max(0, h - new_h))
        
        img = img_pil.crop((left, top, left + new_w, top + new_h))
        img = img.resize((target_size, target_size), Image.BILINEAR)
        
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            img = img.rotate(angle, expand=False, fillcolor=(0, 0, 0))
        
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        img = self._apply_color_jitter(img)
        
        return img
    
    def _augment_head(self, img_pil, target_size):
        w, h = img_pil.size
        jitter_ratio = random.uniform(0.05, 0.10)
        
        max_shift_x = int(w * jitter_ratio)
        max_shift_y = int(h * jitter_ratio)
        
        shift_x = random.randint(-max_shift_x, max_shift_x)
        shift_y = random.randint(-max_shift_y, max_shift_y)
        
        crop_size = min(w, h)
        left = max(0, (w - crop_size) // 2 + shift_x)
        top = max(0, (h - crop_size) // 2 + shift_y)
        
        if left + crop_size > w:
            left = w - crop_size
        if top + crop_size > h:
            top = h - crop_size
        
        img = img_pil.crop((left, top, left + crop_size, top + crop_size))
        img = img.resize((target_size, target_size), Image.BILINEAR)
        
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            img = img.rotate(angle, expand=False, fillcolor=(0, 0, 0))
        
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        img = self._apply_color_jitter(img)
        
        return img
    
    def _augment_body(self, img_pil, target_size):
        w, h = img_pil.size
        crop_size = min(w, h)
        left = (w - crop_size) // 2
        top = (h - crop_size) // 2
        
        img = img_pil.crop((left, top, left + crop_size, top + crop_size))
        img = img.resize((target_size, target_size), Image.BILINEAR)
        
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            img = img.rotate(angle, expand=False, fillcolor=(0, 0, 0))
        
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        img = self._apply_color_jitter(img)
        
        if random.random() > 0.5:
            img = self._apply_cutout(img, n_holes=1, length=int(target_size * 0.15))
        
        return img
    
    def _resize_center_crop(self, img_pil, target_size):
        w, h = img_pil.size
        
        if w != h:
            crop_size = min(w, h)
            left = (w - crop_size) // 2
            top = (h - crop_size) // 2
            img_pil = img_pil.crop((left, top, left + crop_size, top + crop_size))
        
        img_pil = img_pil.resize((target_size, target_size), Image.BILINEAR)
        
        return img_pil
    
    def _apply_color_jitter(self, img_pil):
        if random.random() > 0.3:
            factor = random.uniform(0.8, 1.2)
            enhancer = ImageEnhance.Brightness(img_pil)
            img_pil = enhancer.enhance(factor)
        
        if random.random() > 0.3:
            factor = random.uniform(0.8, 1.2)
            enhancer = ImageEnhance.Contrast(img_pil)
            img_pil = enhancer.enhance(factor)
        
        
        if random.random() > 0.3:
            factor = random.uniform(0.8, 1.2)
            enhancer = ImageEnhance.Color(img_pil)
            img_pil = enhancer.enhance(factor)
        
        return img_pil
    
    def _apply_cutout(self, img_pil, n_holes=1, length=30):
        img = np.array(img_pil)
        h, w, c = img.shape
        
        for _ in range(n_holes):
            y = random.randint(0, h - length)
            x = random.randint(0, w - length)
            
            img[y:y+length, x:x+length, :] = 0
        
        return Image.fromarray(img)
    
    def _visualize_augmentations(self, viz_data, stats):
       
        print("\n Augmentation görselleştirmeleri oluşturuluyor...")
        
        n_samples = min(4, min(len(viz_data['global']), len(viz_data['head']), len(viz_data['body'])))
        
        fig, axes = plt.subplots(n_samples, 6, figsize=(24, 4*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx in range(n_samples):
            
            axes[idx, 0].imshow(viz_data['global'][idx]['original'])
            axes[idx, 0].set_title(f"Global Original\n{viz_data['global'][idx]['class'][:20]}", fontsize=9)
            axes[idx, 0].axis('off')
            
            axes[idx, 1].imshow(viz_data['global'][idx]['augmented'])
            axes[idx, 1].set_title("Global Augmented\n(Rotation+Flip+Color)", fontsize=9, color='orange')
            axes[idx, 1].axis('off')
            
            
            axes[idx, 2].imshow(viz_data['head'][idx]['original'])
            axes[idx, 2].set_title(f"Head Original\n{viz_data['head'][idx]['class'][:20]}", fontsize=9)
            axes[idx, 2].axis('off')
            
            axes[idx, 3].imshow(viz_data['head'][idx]['augmented'])
            axes[idx, 3].set_title("Head Augmented\n(Crop Jitter+Flip+Color)", fontsize=9, color='red')
            axes[idx, 3].axis('off')
            
            axes[idx, 4].imshow(viz_data['body'][idx]['original'])
            axes[idx, 4].set_title(f"Body Original\n{viz_data['body'][idx]['class'][:20]}", fontsize=9)
            axes[idx, 4].axis('off')
            
            axes[idx, 5].imshow(viz_data['body'][idx]['augmented'])
            axes[idx, 5].set_title("Body Augmented\n(Flip+Color+Cutout)", fontsize=9, color='green')
            axes[idx, 5].axis('off')
        
        plt.suptitle('Stream-Specific Augmentation Examples', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        
        viz_path1 = self.viz_path / "step3_augmentation_examples.png"
        plt.savefig(viz_path1, dpi=150, bbox_inches='tight')
        print(f" Augmentation örnekleri: {viz_path1}")
        plt.close()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax = axes[0, 0]
        streams = ['Global', 'Head', 'Body']
        train_counts = [
            stats['global']['train_augmented'],
            stats['head']['train_augmented'],
            stats['body']['train_augmented']
        ]
        val_counts = [
            stats['global']['val'],
            stats['head']['val'],
            stats['body']['val']
        ]
        
        x = np.arange(len(streams))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, train_counts, width, label='Train (Augmented)', 
                      color='#4CAF50', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, val_counts, width, label='Validation', 
                      color='#2196F3', alpha=0.8, edgecolor='black')
        
        ax.set_ylabel('Image Count', fontsize=12, fontweight='bold')
        ax.set_title('Dataset Sizes After Augmentation', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(streams, fontsize=11, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=9)
        
        ax = axes[0, 1]
        
        original_counts = [
            stats['global']['train_original'],
            stats['head']['train_original'],
            stats['body']['train_original']
        ]
        
        bars = ax.bar(streams, original_counts, color='#FFB74D', alpha=0.6, 
                     label='Original', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(streams, train_counts, color='#66BB6A', alpha=0.8, 
                      label='After Augmentation', edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('Image Count', fontsize=12, fontweight='bold')
        ax.set_title('Augmentation Effect (Train Set)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        for i, (orig, aug) in enumerate(zip(original_counts, train_counts)):
            ax.text(i, aug, f'x{aug/orig:.1f}', ha='center', va='bottom', 
                   fontsize=11, fontweight='bold', color='darkgreen')
        
        ax = axes[1, 0]
        ax.axis('off')
        
        table_data = [
            ['Stream', 'Techniques'],
            [' Global', '\n'.join(stats['augmentation_techniques']['global'])],
            [' Head', '\n'.join(stats['augmentation_techniques']['head'])],
            [' Body', '\n'.join(stats['augmentation_techniques']['body'])]
        ]
        
        table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                        colWidths=[0.2, 0.8])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 3)
        
        for i in range(len(table_data)):
            for j in range(2):
                cell = table[(i, j)]
                if i == 0:
                    cell.set_facecolor('#2196F3')
                    cell.set_text_props(weight='bold', color='white', size=11)
                elif i == 1:
                    cell.set_facecolor('#FFF9C4')
                elif i == 2:
                    cell.set_facecolor('#FFCDD2')
                elif i == 3:
                    cell.set_facecolor('#C8E6C9')
        
        ax.set_title('Stream-Specific Augmentation Techniques', fontsize=14, fontweight='bold', pad=20)
        
        ax = axes[1, 1]
        
        total_train = sum(train_counts)
        total_val = sum(val_counts)
        
        labels = [f'Train\n{total_train}', f'Val\n{total_val}']
        sizes = [total_train, total_val]
        colors_pie = ['#4CAF50', '#2196F3']
        explode = (0.1, 0)
        
        wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels,
                                          colors=colors_pie, autopct='%1.1f%%',
                                          shadow=True, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        for text in texts:
            text.set_fontsize(11)
            text.set_fontweight('bold')
        
        ax.set_title('Total Dataset Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        viz_path2 = self.viz_path / "step3_augmentation_statistics.png"
        plt.savefig(viz_path2, dpi=150, bbox_inches='tight')
        print(f" İstatistik grafikleri: {viz_path2}")
        plt.close()
        
        print(f"\n✨ Tüm görselleştirmeler başarıyla oluşturuldu!")


def main():
    print("="*70)
    print(" CUB-200-2011 PART-BASED PREPROCESSING")
    print("="*70)
    
    base_path = r"D:\DeepLearning\archive"
    
    pipeline = PartBasedPreprocessing(base_path)
    
    pipeline.load_metadata()
    
    coords_data, stats = pipeline.step1_extract_coordinates(visualize_samples=15)
    
    print("\n" + "="*70)
    print(" ADIM 1 TAMAMLANDI!")
    print("="*70)
    print(f" Koordinat dataset: {pipeline.coords_data_path}")
    print(f" Görselleştirmeler: {pipeline.viz_path}")
    print("="*70)
    
    stream_stats = pipeline.step2_crop_regions(coords_data, head_scale=0.3, body_scale=0.5, visualize_samples=12)
    
    print("\n" + "="*70)
    print(" ADIM 2 TAMAMLANDI!")
    print("="*70)
    print(f" Global Stream: {pipeline.stream_global_path}")
    print(f" Head Stream: {pipeline.stream_head_path}")
    print(f" Body Stream: {pipeline.stream_body_path}")
    print(f" Görselleştirmeler: {pipeline.viz_path}")
    print("="*70)
    
    aug_stats = pipeline.step3_stream_specific_augmentation(
        target_size=224, 
        augment_multiplier=3, 
        train_split=0.8, 
        seed=42,
        visualize_samples=12
    )
    
    print("\n" + "="*70)
    print(" ADIM 3 TAMAMLANDI!")
    print("="*70)
    print(f" Augmented Global: {pipeline.aug_global_train} / {pipeline.aug_global_val}")
    print(f" Augmented Head: {pipeline.aug_head_train} / {pipeline.aug_head_val}")
    print(f" Augmented Body: {pipeline.aug_body_train} / {pipeline.aug_body_val}")
    print("="*70)
    
    print("\n" + "="*70)
    print(" TÜM ÖN İŞLEME TAMAMLANDI!")
    print("="*70)
    print(f"Toplam işlenen görüntü: {stream_stats['total_processed']}")
    print(f"\n FINAL DATASET:")
    print(f"   Global Stream: {aug_stats['global']['train_augmented']} train + {aug_stats['global']['val']} val")
    print(f"   Head Stream: {aug_stats['head']['train_augmented']} train + {aug_stats['head']['val']} val")
    print(f"   Body Stream: {aug_stats['body']['train_augmented']} train + {aug_stats['body']['val']} val")
    print("="*70)


if __name__ == "__main__":
    main()
