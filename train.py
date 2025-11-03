import argparse
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from src.utils import load_data, build_preprocessor, fit_transform_preprocessor, save_artifacts
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def find_best_k(X, k_min=2, k_max=10):
    inertias = []
    silhouettes = []
    k_list = list(range(k_min, k_max+1))
    for k in k_list:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        if k < len(X):
            silhouettes.append(silhouette_score(X, labels))
        else:
            silhouettes.append(np.nan)
    return k_list, inertias, silhouettes

def describe_clusters(X, labels, feature_names):
    import pandas as pd
    df = pd.DataFrame(X, columns=feature_names)
    df['cluster'] = labels
    desc = df.groupby('cluster').mean()
    sizes = df['cluster'].value_counts().sort_index()
    return desc, sizes

def main(args):
    os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
    os.makedirs(os.path.dirname(args.save_scaler), exist_ok=True)

    print('Loading data...')
    df = load_data(args.data_path)
    # optionally drop id columns if exist:
    exclude = []
    for col in ['CUST_ID', 'cust_id', 'client_id', 'ID']:
        if col in df.columns:
            exclude.append(col)
    pipeline, feature_cols = build_preprocessor(df, exclude_cols=exclude)
    print(f'Using features: {feature_cols}')
    X_scaled = fit_transform_preprocessor(pipeline, df, feature_cols)

    print('Searching best K in range', args.k_min, args.k_max)
    ks, inertias, silhouettes = find_best_k(X_scaled, k_min=args.k_min, k_max=args.k_max)
    # choose best k by silhouette (max)
    best_idx = int(np.nanargmax(silhouettes))
    best_k = ks[best_idx]
    print('Best k by silhouette:', best_k)

    # train final model
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # describe clusters
    desc, sizes = describe_clusters(X_scaled, labels, feature_cols)
    print('Cluster sizes:\n', sizes)
    print('Cluster centers (scaled features):\n', desc)

    # scores
    sil = silhouette_score(X_scaled, labels)
    db = davies_bouldin_score(X_scaled, labels)
    print(f'Silhouette: {sil:.4f}, Davies-Bouldin: {db:.4f}')

    # save artifacts
    save_artifacts(kmeans, pipeline, args.save_model, args.save_scaler)
    # save cluster description
    desc.to_csv(args.cluster_description)
    sizes.to_csv(args.cluster_sizes)

    print('Saved model and scaler to', args.save_model, args.save_scaler)
    print('Cluster description saved to', args.cluster_description)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='data/cc_data.csv')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=10)
    parser.add_argument('--save-model', type=str, default='models/kmeans_model.joblib')
    parser.add_argument('--save-scaler', type=str, default='models/scaler.joblib')
    parser.add_argument('--cluster-description', type=str, default='models/cluster_description.csv')
    parser.add_argument('--cluster-sizes', type=str, default='models/cluster_sizes.csv')
    args = parser.parse_args()
    main(args)
