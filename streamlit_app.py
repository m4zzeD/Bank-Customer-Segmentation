import streamlit as st
import pandas as pd
import numpy as np
import joblib
from src.utils import load_data, build_preprocessor
st.set_page_config(page_title='Client Segmentation', layout='wide')

st.title('Client Segmentation — KMeans')

st.sidebar.header('Настройки')
mode = st.sidebar.selectbox('Режим', ['Assign single client', 'Batch upload', 'EDA'])

@st.cache_resource
def load_artifacts(model_path='models/kmeans_model.joblib', scaler_path='models/scaler.joblib'):
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    except Exception as e:
        st.error('Не удалось загрузить артефакты: ' + str(e))
        return None, None
    return model, scaler

model, scaler = load_artifacts()

if mode == 'EDA':
    st.header('EDA (визуализации)')
    uploaded = st.file_uploader('Загрузите CSV с данными клиентов для EDA', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write('Превью данных', df.head())
        st.write('Описание по признакам:')
        st.write(df.describe())
        st.subheader('Корреляционная матрица')
        st.write(df.corr())
        st.subheader('Гистограммы некоторых признаков')
        cols = df.select_dtypes(include=[np.number]).columns.tolist()[:6]
        for c in cols:
            st.write(c)
            st.bar_chart(df[c].value_counts().head(20))

elif mode == 'Assign single client':
    st.header('Назначить сегмент новому клиенту')
    st.write('Введите значения признаков. Форма генерируется по числовым полям из обучающего набора.')
    df_example_path = st.text_input('Путь к CSV с обучающим набором (для автогенерации полей)', value='data/cc_data.csv')
    try:
        df_example = pd.read_csv(df_example_path)
        numeric_cols = df_example.select_dtypes(include=[np.number]).columns.tolist()
    except Exception:
        numeric_cols = []
    st.write('Признаки для ввода:', numeric_cols[:20])
    input_data = {}
    for col in numeric_cols:
        # simple numeric input with default = median if available
        default = float(df_example[col].median()) if (col in df_example.columns and pd.api.types.is_numeric_dtype(df_example[col])) else 0.0
        input_data[col] = st.number_input(col, value=default, step=1.0, format='%.4f')
    if st.button('Определить сегмент'):
        if model is None or scaler is None:
            st.error('Модель или скейлер не загружены. Обучите модель и поместите артефакты в папку models/')
        else:
            X = np.array([list(input_data.values())])
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)
            st.success(f'Клиент отнесён к сегменту: {int(pred[0])}')
            # try to show short description
            try:
                desc = pd.read_csv('models/cluster_description.csv', index_col=0)
                sizes = pd.read_csv('models/cluster_sizes.csv', index_col=0)
                st.write('Размеры кластеров:')
                st.write(sizes.T)
                st.write('Портрет сегмента (по средним признакам):')
                st.write(desc.loc[int(pred[0])])
            except Exception as e:
                st.info('Описание кластеров не найдено: ' + str(e))

elif mode == 'Batch upload':
    st.header('Пакетное распределение клиентов')
    uploaded = st.file_uploader('Загрузите CSV с клиентами (те же признаки)', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write('Превью', df.head())
        if model is None or scaler is None:
            st.error('Модель или скейлер не загружены.')
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            X = df[numeric_cols].values
            X_scaled = scaler.transform(X)
            preds = model.predict(X_scaled)
            df['cluster'] = preds
            st.write('Результат распределения по кластерам', df.head())
            st.download_button('Скачать результаты (CSV)', data=df.to_csv(index=False).encode('utf-8'), file_name='clustered_clients.csv')
