# Client Segmentation — KMeans + Streamlit

## Описание
End-to-end проект по сегментации клиентов банка с использованием K-Means и веб-приложением на Streamlit.  
Репозиторий содержит ноутбук с EDA, скрипты для обучения и Streamlit-приложение для назначения сегмента новым клиентам.

## Структура
```
ClientSegmentation_Segmentation_Project/
├── README.md
├── requirements.txt
├── streamlit_app.py
├── notebooks/clustering.ipynb
├── src/
│   ├── train.py
│   └── utils.py
├── models/
│   └── (kmeans_model.joblib, scaler.joblib будут сохранены после тренировки)
└── data/
    └── cc_data.csv  # сюда кладите CSV из Kaggle
```

## Быстрый старт
1. Положите CSV (Kaggle dataset) в `data/cc_data.csv`.  
2. Создайте виртуальное окружение и установите зависимости:
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
3. Обучите модель и сохраните артефакты:
```bash
python src/train.py --data-path data/cc_data.csv --save-model models/kmeans_model.joblib --save-scaler models/scaler.joblib --k-range 2 10
```
4. Запустите Streamlit:
```bash
streamlit run streamlit_app.py
```

## Что сохраняется
- `models/kmeans_model.joblib` — обученная модель KMeans
- `models/scaler.joblib` — StandardScaler pipeline
- `notebooks/clustering.ipynb` — EDA и подбор k

## Примечания
- Если хотите, можно добавить автоматический скач с Kaggle при наличии API credentials.
- Для отказа от категориальных признаков или ручной настройки предобработки — правьте `src/utils.py`.
