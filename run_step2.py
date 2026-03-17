from preprocessing_pipeline import CUBPreprocessing

def main():
    print("CUB-200-2011 Dataset Preprocessing - Adım 2")
    print("="*60)

    base_path = r"D:\DeepLearning\archive"
    pipeline = CUBPreprocessing(base_path)
    pipeline.load_metadata()

    pipeline.step2_background_removal(bg_color='black', visualize_samples=10)
    
    print("\n" + "="*60)
    print("Arka plan temizleme tamamlandı")
    print("="*60)


if __name__ == "__main__":
    main()
