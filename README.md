# Adult Income Classification

Bu proje, **Adult Income (Census Income)** veri setini kullanarak bir bireyin yıllık gelirinin **50.000$ üzeri (`>50K`)** mi yoksa **50.000$ ve altı (`<=50K`)** mı olduğunu tahmin etmeyi amaçlayan bir makine öğrenmesi (ikili sınıflandırma) çalışmasıdır.

## Proje Yapısı

```text
adult-income-classification/
├── data/
│   └── raw/
│       └── adult_income_dataset.csv
├── models/
├── notebooks/
│   └── main.ipynb
├── reports/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── main.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

- `data/raw/`: Ham veri seti
- `notebooks/`: Keşif ve deneme çalışmaları için Jupyter notebook
- `src/`: Modüler Python kaynak kodları (`config`, `data`, `preprocessing`, `train`, `evaluate`, `main`)
- `models/`: Eğitilen en iyi model çıktıları (`*.joblib` dosyaları `.gitignore` ile hariç tutulur)
- `reports/`: Model karşılaştırma metrikleri (`model_comparison.csv`)

## Kurulum

```powershell
pip install -r requirements.txt
```

## Çalıştırma

Proje kök dizininden:

```powershell
python -m src.main
```

Komut çalıştırıldığında tüm modeller eğitilir, karşılaştırma tablosu ekrana yazdırılır ve sonuçlar `reports/model_comparison.csv` dosyasına, en iyi model (ROC-AUC'ye göre) `models/best_model.joblib` dosyasına kaydedilir.

## Modeller

- Logistic Regression
- Random Forest
- HistGradientBoosting
- MLPClassifier

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
