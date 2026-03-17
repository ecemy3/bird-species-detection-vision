from preprocessing_pipeline import CUBPreprocessing

def main():
    print("CUB-200-2011 Dataset Preprocessing - Adım 3")
    print("="*60)

    base_path = r"D:\DeepLearning\archive"
    pipeline = CUBPreprocessing(base_path)
    
    pipeline.load_metadata()
    
    pipeline.step3_augmentation_and_resize(
        target_size=224,
        augment_train=True,
        augment_multiplier=3,
        visualize_samples=10
    )
    
    print("\n" + "="*60)
    print("Yeniden boyutlandırma ve artırma tamamlandı")
    print("="*60)


if __name__ == "__main__":
    main()
