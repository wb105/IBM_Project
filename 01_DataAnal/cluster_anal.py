import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def load_data():
    # 项目根目录下的CSV
    root = os.path.dirname(os.path.dirname(__file__))
    train_path = os.path.join(root, 'train.csv')
    test_path = os.path.join(root, 'test.csv')

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # 统一删除与建模无关/唯一标识列（如果存在）
    drop_cols = ['Over18', 'StandardHours', 'EmployeeNumber']
    for c in drop_cols:
        if c in train.columns:
            train = train.drop(columns=[c])
        if c in test.columns:
            test = test.drop(columns=[c])

    # 目标列
    target_col = 'Attrition'
    if target_col not in train.columns or target_col not in test.columns:
        raise ValueError("未找到目标列 Attrition，请确认CSV格式。")

    # 特征与标签
    X_train = train.drop(columns=[target_col])
    X_test = test.drop(columns=[target_col])
    y_train = train[target_col]
    y_test = test[target_col]

    return X_train, X_test, y_train, y_test

def preprocess_for_embedding(X_train, X_test):
    # 识别数值/类别列
    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    # 确保两边列一致（若测试集中缺少某列，补齐为NaN；反之亦然）
    all_cols = sorted(list(set(X_train.columns) | set(X_test.columns)))
    X_train = X_train.reindex(columns=all_cols)
    X_test = X_test.reindex(columns=all_cols)

    # 按训练集的类型划分确保索引一致
    cat_cols = [c for c in all_cols if c in cat_cols]
    num_cols = [c for c in all_cols if c in num_cols]

    # 列转换：数值标准化 + 类别独热编码（稠密输出以便PCA）
    ct = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols),
        ],
        remainder='drop'
    )

    # 为了得到一致的编码空间，拼接后拟合再切分
    X_combined = pd.concat([X_train, X_test], axis=0)
    X_trans = ct.fit_transform(X_combined)

    # 切回训练/测试
    n_train = len(X_train)
    X_train_trans = X_trans[:n_train]
    X_test_trans = X_trans[n_train:]

    return X_train_trans, X_test_trans, ct

def embed_with_pca(X_train_trans, X_test_trans, n_components=2, random_state=42):
    # 在整体空间上做PCA，保证坐标系一致
    X_combined = np.vstack([X_train_trans, X_test_trans])
    pca = PCA(n_components=n_components, random_state=random_state)
    X_embedded = pca.fit_transform(X_combined)

    n_train = X_train_trans.shape[0]
    train_emb = X_embedded[:n_train]
    test_emb = X_embedded[n_train:]

    explained = pca.explained_variance_ratio_
    return train_emb, test_emb, explained

def cluster_and_plot(train_emb, test_emb, explained, n_clusters=5, random_state=42, out_path='cluster_distribution_train_vs_test.png'):
    # 在嵌入空间上聚类（合并训练+测试）
    combined_emb = np.vstack([train_emb, test_emb])
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    cluster_labels = kmeans.fit_predict(combined_emb)
    train_labels = cluster_labels[:train_emb.shape[0]]
    test_labels = cluster_labels[train_emb.shape[0]:]

    # 画布
    plt.figure(figsize=(10, 4))
    cmap = plt.get_cmap('tab10')

    # 子图1：训练集
    ax1 = plt.subplot(1, 2, 1)
    for k in range(n_clusters):
        pts = train_emb[train_labels == k]
        ax1.scatter(pts[:, 0], pts[:, 1], s=16, color=cmap(k), alpha=0.7, label=f'Cluster {k}')
    ax1.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=80, c='black', marker='X', label='Centroids')
    ax1.set_title('Train embedding with clusters')
    ax1.set_xlabel(f'PC1 ({explained[0]*100:.1f}% var)')
    ax1.set_ylabel(f'PC2 ({explained[1]*100:.1f}% var)')
    ax1.legend(loc='best', fontsize=8)

    # 子图2：测试集（同色系）
    ax2 = plt.subplot(1, 2, 2)
    for k in range(n_clusters):
        pts = test_emb[test_labels == k]
        ax2.scatter(pts[:, 0], pts[:, 1], s=16, color=cmap(k), alpha=0.7, label=f'Cluster {k}')
    ax2.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=80, c='black', marker='X', label='Centroids')
    ax2.set_title('Test embedding with clusters')
    ax2.set_xlabel(f'PC1 ({explained[0]*100:.1f}% var)')
    ax2.set_ylabel(f'PC2 ({explained[1]*100:.1f}% var)')
    ax2.legend(loc='best', fontsize=8)

    plt.tight_layout()
    # 输出到项目根目录
    root = os.path.dirname(os.path.dirname(__file__))
    save_path = os.path.join(root, out_path)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'图已保存: {save_path}')

    # 简要分布统计
    train_counts = np.bincount(train_labels, minlength=n_clusters)
    test_counts = np.bincount(test_labels, minlength=n_clusters)
    print('Train cluster counts:', train_counts)
    print('Test cluster counts:', test_counts)

def main():
    X_train, X_test, y_train, y_test = load_data()
    X_train_trans, X_test_trans, _ = preprocess_for_embedding(X_train, X_test)
    train_emb, test_emb, explained = embed_with_pca(X_train_trans, X_test_trans, n_components=2, random_state=42)
    cluster_and_plot(train_emb, test_emb, explained, n_clusters=5, random_state=42, out_path='cluster_distribution_train_vs_test.png')

if __name__ == '__main__':
    main()