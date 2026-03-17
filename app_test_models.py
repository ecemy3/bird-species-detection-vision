import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import io

st.set_page_config(
    page_title="🦅 CUB-200 Model Test",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    h1 {
        color: #2E86AB;
        padding-bottom: 1rem;
    }
    h2 {
        color: #A23B72;
        padding-top: 1rem;
    }
    .model-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .metric-box {
        background-color: #e1f5ff;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_class_names():
    """Sınıf isimlerini yükle"""
    data_path = Path('./archive/preprocessing_steps/step3_augmented/val')
    if data_path.exists():
        class_names = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
        return class_names
    return None


@st.cache_data
def discover_models(base_path='./models'):
    base_path = Path(base_path)
    models = []
    
    vit_phase2 = sorted(base_path.glob('best_model_phase2_*.pth'))
    
    for model_path in vit_phase2:
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            models.append({
                'path': str(model_path),
                'name': model_path.name,
                'type': 'ViT-Base',
                'phase': 'Phase 2',
                'architecture': 'vit_base_patch16_224',
                'epoch': checkpoint.get('epoch', 'N/A'),
                'val_acc': checkpoint.get('val_acc', 0.0),
                'params': '86M'
            })
        except:
            pass
    
    convnext_dir = base_path / 'convnext'
    if convnext_dir.exists():
        convnext_phase2 = sorted(convnext_dir.glob('best_convnext_phase2_*.pth'))
        
        for model_path in convnext_phase2:
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                models.append({
                    'path': str(model_path),
                    'name': model_path.name,
                    'type': 'ConvNeXt-Tiny',
                    'phase': 'Phase 2',
                    'architecture': 'convnext_tiny',
                    'epoch': checkpoint.get('epoch', 'N/A'),
                    'val_acc': checkpoint.get('val_acc', 0.0),
                    'params': '28M'
                })
            except:
                pass

    convnext_opt_dir = base_path / 'convnext_optimized'
    if convnext_opt_dir.exists():
        convnext_opt = sorted(convnext_opt_dir.glob('*.pth'))
        for model_path in convnext_opt:
            if 'history' not in model_path.name and 'summary' not in model_path.name and '.json' not in str(model_path):
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    models.append({
                        'path': str(model_path),
                        'name': model_path.name,
                        'type': 'ConvNeXt-Base (Optimized)',
                        'phase': 'Advanced',
                        'architecture': 'convnext_base',
                        'epoch': checkpoint.get('epoch', 'N/A'),
                        'val_acc': checkpoint.get('val_acc', 0.0),
                        'params': '89M'
                    })
                except Exception as e:
                    pass
    

    multibranch_dir = base_path / 'multibranch'
    if multibranch_dir.exists():
        mb_phase2 = sorted(multibranch_dir.glob('best_model_phase2_*.pth'))
        
        for model_path in mb_phase2:
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                models.append({
                    'path': str(model_path),
                    'name': model_path.name,
                    'type': 'EfficientNetV2-B0',
                    'phase': 'Phase 2',
                    'architecture': 'tf_efficientnetv2_b0',
                    'epoch': checkpoint.get('epoch', 'N/A'),
                    'val_acc': checkpoint.get('val_acc', 0.0),
                    'params': '7M'
                })
            except:
                pass
    
    single_dir = base_path / 'single_efficientnet'
    if single_dir.exists():
        single_models = sorted(single_dir.glob('*.pth'))
        for model_path in single_models:
            if 'history' not in model_path.name and 'summary' not in model_path.name:
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    models.append({
                        'path': str(model_path),
                        'name': model_path.name,
                        'type': 'EfficientNetV2-B0 (Single)',
                        'phase': 'Unknown',
                        'architecture': 'tf_efficientnetv2_b0',
                        'epoch': checkpoint.get('epoch', 'N/A'),
                        'val_acc': checkpoint.get('val_acc', 0.0),
                        'params': '7M'
                    })
                except:
                    pass
    
    single_aug_dir = base_path / 'single_augmented'
    if single_aug_dir.exists():
        single_aug_models = sorted(single_aug_dir.glob('*.pth'))
        for model_path in single_aug_models:
            if 'history' not in model_path.name and 'summary' not in model_path.name:
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    models.append({
                        'path': str(model_path),
                        'name': model_path.name,
                        'type': 'EfficientNetV2-B0 (Augmented)',
                        'phase': 'Unknown',
                        'architecture': 'tf_efficientnetv2_b0',
                        'epoch': checkpoint.get('epoch', 'N/A'),
                        'val_acc': checkpoint.get('val_acc', 0.0),
                        'params': '7M'
                    })
                except:
                    pass
    
    return models


def filter_best_models(models):

    if not models:
        return []
    
    df = pd.DataFrame(models)
    
    best_models = []
    
    for model_type in df['type'].unique():
        type_models = df[df['type'] == model_type]
        
        for phase in type_models['phase'].unique():
            phase_models = type_models[type_models['phase'] == phase]
            
            best_idx = phase_models['val_acc'].idxmax()
            best_model = phase_models.loc[best_idx].to_dict()
            best_models.append(best_model)
    
    best_models_df = pd.DataFrame(best_models)
    best_models_df = best_models_df.sort_values('val_acc', ascending=False)
    
    return best_models_df.to_dict('records')


def create_efficientnet_model():
    class SingleEfficientNet(nn.Module):
        def __init__(self, num_classes=200):
            super().__init__()
            self.backbone = timm.create_model('tf_efficientnetv2_b0', 
                                             pretrained=False, 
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
        
        def forward(self, x):
            features = self.backbone(x)
            output = self.classifier(features)
            return output
    
    return SingleEfficientNet(num_classes=200)


@st.cache_resource
def load_model(model_info):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(model_info['path'], map_location=device)
    arch = model_info['architecture']
    
    if 'vit' in arch:
        model = timm.create_model(arch, pretrained=False, num_classes=200)
    elif 'convnext' in arch:
        model = timm.create_model(arch, pretrained=False, num_classes=200)
    elif 'efficientnet' in arch:
        model = create_efficientnet_model()
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, device


def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return transform(image).unsqueeze(0)


def predict_image(model, image, device, class_names):
    model.eval()
    
    input_tensor = preprocess_image(image).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        
    
    top5_prob, top5_idx = torch.topk(probabilities, 5)
    
    results = []
    for prob, idx in zip(top5_prob[0], top5_idx[0]):
        results.append({
            'class': class_names[idx],
            'probability': prob.item() * 100
        })
    
    return results, probabilities[0].cpu().numpy()


def plot_predictions(results):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    classes = [r['class'] for r in results]
    probs = [r['probability'] for r in results]
    
    colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(classes))]
    bars = ax.barh(classes, probs, color=colors)
    
    ax.set_xlabel('Olasılık (%)', fontsize=12)
    ax.set_title('Top-5 Tahminler', fontsize=14, fontweight='bold')
    ax.set_xlim([0, 100])
    
    for bar, prob in zip(bars, probs):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f'{prob:.2f}%',
                ha='left', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    return fig


def main():
    
    st.title("🦅 CUB-200 Kuş Türü Sınıflandırma")
    st.markdown("Eğitilmiş modelleri test edin ve kuş görsellerini sınıflandırın")
    
    class_names = load_class_names()
    
    if class_names is None:
        st.error("Sınıf isimleri yüklenemedi! Lütfen veri setinin doğru konumda olduğundan emin olun.")
        st.info("Beklenen konum: `./archive/preprocessing_steps/step3_augmented/val`")
        return
    
    # Modelleri bul
    with st.spinner("🔍 Modeller taranıyor..."):
        all_models = discover_models()
        models = filter_best_models(all_models)
    
    if len(models) == 0:
        st.error("❌ Hiç model bulunamadı!")
        st.info("Lütfen `./models/` klasöründe eğitilmiş modellerin olduğundan emin olun.")
        return
    
    st.sidebar.header("⚙️ Ayarlar")
    
    df_models = pd.DataFrame(models)
    df_models = df_models.sort_values('val_acc', ascending=False)
    
    model_types = ['Tümü'] + sorted(df_models['type'].unique().tolist())
    selected_type = st.sidebar.selectbox("🏗️ Model Tipi", model_types)
    
    if selected_type != 'Tümü':
        filtered_models = df_models[df_models['type'] == selected_type]
    else:
        filtered_models = df_models
    
    st.sidebar.markdown("---")
    
    st.sidebar.subheader("🎯 Model Seçimi")
    
    model_options = []
    for _, row in filtered_models.iterrows():
        label = f"{row['type']} - {row['phase']} (Epoch {row['epoch']}) - Val: {row['val_acc']:.2f}%"
        model_options.append(label)
    
    selected_model_label = st.sidebar.selectbox(
        "Model Seçin",
        model_options,
        help="En iyi modeller listenin üstünde"
    )
    
    selected_idx = model_options.index(selected_model_label)
    selected_model = filtered_models.iloc[selected_idx].to_dict()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Seçilen Model Bilgileri")
    st.sidebar.info(f"""
    **Tip:** {selected_model['type']}  
    **Phase:** {selected_model['phase']}  
    **Mimari:** {selected_model['architecture']}  
    **Epoch:** {selected_model['epoch']}  
    **Val Accuracy:** {selected_model['val_acc']:.2f}%  
    **Parametre:** {selected_model['params']}
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Görsel Yükleme")
        
        uploaded_file = st.file_uploader(
            "Bir kuş görseli yükleyin",
            type=['jpg', 'jpeg', 'png'],
            help="JPG, JPEG veya PNG formatında bir görsel yükleyin"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Yüklenen Görsel", use_container_width=True)
            
            st.caption(f"Boyut: {image.size[0]}x{image.size[1]} | Format: {image.format}")
    
    with col2:
        st.header("🎯 Tahmin Sonuçları")
        
        if uploaded_file is not None:
            with st.spinner(f"🔄 {selected_model['type']} modeli yükleniyor..."):
                model, device = load_model(selected_model)
            
            with st.spinner("🔍 Tahmin yapılıyor..."):
                results, all_probs = predict_image(model, image, device, class_names)
            
            best_prediction = results[0]
            
            st.success(f"🎉 Tahmin: **{best_prediction['class']}**")
            st.metric("Güven Skoru", f"{best_prediction['probability']:.2f}%")
            
            st.subheader("📊 Top-5 Tahminler")
            
            for i, result in enumerate(results):
                with st.expander(f"#{i+1}: {result['class']} - {result['probability']:.2f}%", 
                                expanded=(i==0)):
                    st.progress(result['probability'] / 100)
                    
                 
                    if i == 0:
                        st.markdown("🥇 **En Yüksek Olasılık**")
                    elif i == 1:
                        st.markdown("🥈 **İkinci En Yüksek**")
                    elif i == 2:
                        st.markdown("🥉 **Üçüncü En Yüksek**")
        else:
            st.info("👆 Lütfen sol taraftan bir kuş görseli yükleyin")
    
    st.markdown("---")
    st.header("📊 Tüm Modeller")
    
    display_df = filtered_models[['type', 'phase', 'epoch', 'val_acc', 'params', 'name']].copy()
    display_df.columns = ['Model Tipi', 'Phase', 'Epoch', 'Val Accuracy (%)', 'Parametre', 'Dosya Adı']
    display_df = display_df.sort_values('Val Accuracy (%)', ascending=False)
    display_df = display_df.reset_index(drop=True)
    display_df.index = display_df.index + 1
    
    def highlight_best(s):
        if s.name == 'Val Accuracy (%)':
            max_val = s.max()
            return ['background-color: #d4edda' if v == max_val else '' for v in s]
        return ['' for _ in s]
    
    styled_df = display_df.style.apply(highlight_best, axis=0)
    st.dataframe(styled_df, use_container_width=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📦 Toplam Model", len(models))
    
    with col2:
        st.metric("🥇 En İyi Val Acc", f"{df_models['val_acc'].max():.2f}%")
    
    with col3:
        st.metric("📊 Ortalama Val Acc", f"{df_models['val_acc'].mean():.2f}%")
    
    with col4:
        best_model_type = df_models.loc[df_models['val_acc'].idxmax(), 'type']
        st.metric("🏆 En İyi Model", best_model_type)
    
    if st.checkbox("📈 Model Performans Grafiği Göster", value=False):
        st.subheader("Model Performans Karşılaştırması")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        grouped = df_models.groupby('type')['val_acc'].agg(['max', 'mean', 'count'])
        
        x = np.arange(len(grouped))
        width = 0.35
        
        ax.bar(x - width/2, grouped['max'], width, label='En Yüksek', color='#2ecc71')
        ax.bar(x + width/2, grouped['mean'], width, label='Ortalama', color='#3498db')
        
        ax.set_xlabel('Model Tipi', fontsize=12)
        ax.set_ylabel('Validation Accuracy (%)', fontsize=12)
        ax.set_title('Model Tiplerine Göre Performans', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(grouped.index, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666;'>
            <p>🦅 CUB-200-2011 Kuş Türü Sınıflandırma Projesi | 
            200 farklı kuş türü | 
            {n_models} en iyi model gösteriliyor</p>
        </div>
    """.format(n_models=len(models)), unsafe_allow_html=True)


if __name__ == '__main__':
    main()
