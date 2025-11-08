from io import StringIO
import logging
import sys

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse import csr_matrix, hstack
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.metrics import make_scorer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from xgboost import XGBClassifier
from io import StringIO
import logging
import sys
# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_evaluation.log', mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)  # 同时在控制台输出
    ]
)
logger = logging.getLogger()

# 创建字符串缓冲区捕获输出
output_buffer = StringIO()

# 重定向print到缓冲区和日志
def log_print(*args, **kwargs):
    message = " ".join(str(arg) for arg in args)
    # print(*args, **kwargs)  # 正常在控制台输出
    logger.info(message)     # 同时记录到日志文件

# 读取训练数据和测试数据
train_data = pd.read_csv(r'D:\Download\AI-d2l\同步资料1\05_数据挖掘\04_人才流失项目实战\01_人才流失实战\人才流失预测\train.csv')
test_data = pd.read_csv(r'D:\Download\AI-d2l\同步资料1\05_数据挖掘\04_人才流失项目实战\01_人才流失实战\人才流失预测\test.csv')

# 删除Over18变量
train_data = train_data.drop(['Over18','StandardHours','EmployeeNumber'], axis=1)
test_data = test_data.drop(['Over18','StandardHours','EmployeeNumber'], axis=1)

X_train = train_data.drop('Attrition', axis=1)
X_test = test_data.drop('Attrition', axis=1)
y_train = train_data['Attrition']
y_test = test_data['Attrition']


# 1. 类别特征编码
def fit_transform_features(df):
    # 1. 类别特征编码
    def encode_categorical(df):
        # 无序特征用独热编码
        nominal_features = ['BusinessTravel','Department','EducationField','Gender','JobRole','MaritalStatus','OverTime']
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        # 新版本的写法
        encoded = encoder.fit_transform(df[nominal_features])
        encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(nominal_features), index=df.index)
        df = df.drop(nominal_features, axis=1)
        df = pd.concat([df, encoded_df], axis=1)
        return df, encoder

    # 2. 检测和处理偏态分布
    def handle_skewness(df):
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        skewed_features = []
        for col in numeric_cols:
            skewness = df[col].skew()
            if abs(skewness) > 0.5:  # 设定偏态阈值
                df[col] = np.log1p(df[col])
                skewed_features.append(col)
        print(f"进行对数变换的特征: {skewed_features}")
        return df, skewed_features

    # 编码类别特征
    df, encoder = encode_categorical(df)
    # 处理偏态分布
    df, skewed_features = handle_skewness(df)
    return df, encoder, skewed_features

def transform_features(df, encoder, skewed_features):
    # 编码类别特征
    nominal_features = ['BusinessTravel','Department','EducationField','Gender','JobRole','MaritalStatus','OverTime']
    encoded = encoder.transform(df[nominal_features])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(nominal_features), index=df.index)
    df = df.drop(nominal_features, axis=1)
    df = pd.concat([df, encoded_df], axis=1)
    # 处理偏态分布
    for col in skewed_features:
        df[col] = np.log1p(df[col])
    return df

def fit_scale_features(df):
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df, scaler, numeric_cols

def scale_features(df, scaler, numeric_cols):
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df

def handle_imbalance(X, y):
    smote = SMOTE()
    X_balanced, y_balanced = smote.fit_resample(X, y)
    return X_balanced, y_balanced



def select_features_cv(X, y, step=1, cv=5):
    estimator = LogisticRegression(max_iter=1000)
    rfecv = RFECV(
        estimator=estimator,
        step=step,
        cv=StratifiedKFold(cv),
        scoring='accuracy',
        n_jobs=-1
    )
    X_selected = rfecv.fit_transform(X, y)
    print(X_selected)
    selected_features = X.columns[rfecv.support_]
    return X_selected, selected_features, rfecv
def bin_leaf_indices(train_leaf, test_leaf, min_count=10):
    # 对每棵树的叶索引按出现频次分箱：出现次数少于阈值的叶合并为0（rare bin）
    n_samples, n_trees = train_leaf.shape
    train_binned = np.zeros_like(train_leaf, dtype=np.int32)
    test_binned = np.zeros_like(test_leaf, dtype=np.int32)
    for t in range(n_trees):
        col_train = train_leaf[:, t]
        cats, counts = np.unique(col_train, return_counts=True)
        common = cats[counts >= min_count]
        # 1..K 为常见叶，0为稀有
        mapping = {leaf: idx + 1 for idx, leaf in enumerate(common)}
        train_binned[:, t] = np.array([mapping.get(x, 0) for x in col_train], dtype=np.int32)
        col_test = test_leaf[:, t]
        test_binned[:, t] = np.array([mapping.get(x, 0) for x in col_test], dtype=np.int32)
    return train_binned, test_binned
# 在训练集上进行特征转换
# 1. 特征编码和处理偏态分布
X_train, encoder, skewed_features = fit_transform_features(X_train)

# 2. 标准化数值特征
X_train, scaler, numeric_cols = fit_scale_features(X_train)

# 3. 处理类别不平衡（SMOTE）
X_train_balanced, y_train_balanced = handle_imbalance(X_train, y_train)

# 4. 特征选择
X_train_selected, selected_features, rfecv = select_features_cv(X_train_balanced, y_train_balanced)

# 在测试集上应用相同的转换
# 1. 特征编码和处理偏态分布
X_test = transform_features(X_test, encoder, skewed_features)

# 2. 标准化数值特征
X_test = scale_features(X_test, scaler, numeric_cols)

# 3. 特征选择
X_test_selected = X_test[selected_features]


# 初始化 XGBoost 模型
model = XGBClassifier(
n_estimators=200,        # 树的数量
learning_rate=0.1,       # 学习率
max_depth=8,             # 树的最大深度
random_state=42,         # 随机种子
eval_metric='logloss'    # 评估指标
)

# 在训练集上训练模型
model.fit(X_train_selected, y_train_balanced)


# 新增：基于叶节点的编码 + 稀疏特征组合 + 逻辑回归与交叉验证
# 1) 获取XGBoost叶节点索引
leaf_train = model.apply(X_train_selected)
leaf_test = model.apply(X_test_selected)

# 诊断：每棵树在训练集上的叶唯一值数量
n_unique_per_tree = [np.unique(leaf_train[:, t]).size for t in range(leaf_train.shape[1])]
log_print(f"Leaf unique per tree: min={np.min(n_unique_per_tree)}, max={np.max(n_unique_per_tree)}")
if np.min(n_unique_per_tree) == 1:
    log_print("Warning: Some trees have a single leaf across all samples. Check model depth/params or feature variability.")

# 确保为整数类别
leaf_train = leaf_train.astype(np.int32)
leaf_test = leaf_test.astype(np.int32)

# 对叶索引分箱（按频次），减少独热维度与噪声
leaf_train_binned, leaf_test_binned = bin_leaf_indices(leaf_train, leaf_test, min_count=10)
n_bins_per_tree = [np.unique(leaf_train_binned[:, t]).size for t in range(leaf_train_binned.shape[1])]
log_print(f"Binned leaf categories per tree: min={np.min(n_bins_per_tree)}, max={np.max(n_bins_per_tree)}")

# 2) 叶节点索引独热编码（保持稀疏）
leaf_ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
leaf_train_ohe = leaf_ohe.fit_transform(leaf_train_binned)
leaf_test_ohe = leaf_ohe.transform(leaf_test_binned)
log_print(f"Leaf OHE shapes: train={leaf_train_ohe.shape}, test={leaf_test_ohe.shape}, nnz_train={leaf_train_ohe.nnz}")

# 3) 组合编码特征（将原始特征转换为稀疏CSR后与叶编码拼接）
from scipy.sparse import csr_matrix, hstack
X_train_base_sparse = csr_matrix(X_train_selected)
X_test_base_sparse = csr_matrix(X_test_selected.values)
X_train_lr = hstack([X_train_base_sparse, leaf_train_ohe], format='csr')
X_test_lr = hstack([X_test_base_sparse, leaf_test_ohe], format='csr')
log_print(f"LR feature shapes: train={X_train_lr.shape}, test={X_test_lr.shape}; nnz_train={X_train_lr.nnz}")

# 4) 逻辑回归训练 + 交叉验证评估
log_reg = LogisticRegression(max_iter=2000, solver='liblinear')##
cv = StratifiedKFold(n_splits=5, shuffle=True)##
auc_scores = cross_val_score(log_reg, X_train_lr, y_train_balanced, cv=cv, scoring='roc_auc', n_jobs=-1)
acc_scores = cross_val_score(log_reg, X_train_lr, y_train_balanced, cv=cv, scoring='accuracy', n_jobs=-1)

log_print(f"LogReg CV ROC AUC: mean={auc_scores.mean():.6f}, std={auc_scores.std():.6f}")
log_print(f"LogReg CV Accuracy: mean={acc_scores.mean():.6f}, std={acc_scores.std():.6f}")

# 新增：逻辑回归网格搜索（以 AUC 作为最佳模型选择标准）
param_grid = {
    'C': np.logspace(-4, 4, 9),        # 正则强度
    'penalty': ['l1', 'l2'],           # L1/L2 正则
    'class_weight': [None, 'balanced'] # 是否按类别权重平衡
}
scoring = {'roc_auc': 'roc_auc', 'accuracy': 'accuracy'}
grid = GridSearchCV(
    estimator=log_reg,
    param_grid=param_grid,
    cv=cv,
    scoring=scoring,
    refit='roc_auc',   # 以AUC作为最终拟合标准
    n_jobs=-1
)
grid.fit(X_train_lr, y_train_balanced)

best_log_reg = grid.best_estimator_
log_print(f"LogReg GridSearch best params: {grid.best_params_}")
log_print(f"LogReg GridSearch best CV ROC AUC: {grid.best_score_:.6f}")
best_acc_at_best_auc = grid.cv_results_['mean_test_accuracy'][grid.best_index_]
log_print(f"LogReg GridSearch CV Accuracy at best AUC: {best_acc_at_best_auc:.6f}")

# 拟合并在测试集上评估
# 原先的: log_reg.fit(X_train_lr, y_train_balanced)
# 改为使用网格搜索得到的最佳模型进行评估
y_pred_lr = best_log_reg.predict(X_test_lr)
log_print("\n=== Logistic Regression 分类报告 ===")
log_print(classification_report(y_test, y_pred_lr))
cm_lr = confusion_matrix(y_test, y_pred_lr)
log_print("Logistic Regression 混淆矩阵：\n", cm_lr)
y_pred_proba_lr = best_log_reg.predict_proba(X_test_lr)[:, 1]
roc_auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
log_print(f"Logistic Regression ROC AUC: {roc_auc_lr:.6f}")
accuracy_lr = accuracy_score(y_test, y_pred_lr)
log_print(f"Logistic Regression Accuracy: {accuracy_lr:.6f}")

# 额外诊断：与XGBoost概率的相关性，确认非同一来源
y_pred_proba_xgb = model.predict_proba(X_test_selected)[:, 1]
corr = np.corrcoef(y_pred_proba_lr, y_pred_proba_xgb)[0, 1]
log_print(f"Proba correlation (LR vs XGB): {corr:.6f}")


# 使用训练好的模型在测试集上进行预测
y_pred = model.predict(X_test_selected)
log_print("\n=== 分类报告 ===")
log_print(classification_report(y_test, y_pred))

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred)
log_print("混淆矩阵：\n", cm)

# 计算 ROC AUC 分数（打印更多小数位）
y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)
log_print(f"XGBoost ROC AUC Score: {roc_auc:.6f}")
accuracy = accuracy_score(y_test, y_pred)
log_print(f"XGBoost Accuracy Score: {accuracy:.6f}")
# ---- 诊断：预测是否完全一致 ----
same_pred = np.array_equal(y_pred, y_pred_lr)
log_print(f"Same predictions (XGB vs LR)? {same_pred}")



if same_pred:
    # 再检查概率是否也相同
    prob_diff = np.abs(y_pred_proba - y_pred_proba_lr).max()
    log_print(f"Max abs prob diff: {prob_diff:.8f}")
else:
    # 如果不相同，看看有多少行不同
    diff_cnt = (y_pred != y_pred_lr).sum()
    log_print(f"Different rows: {diff_cnt}/{len(y_test)}")
    # ---- 可视化：概率分布对比 ----

plt.figure(figsize=(5,4))
plt.hist(y_pred_proba, bins=50, alpha=0.6, label='XGB')
plt.hist(y_pred_proba_lr, bins=50, alpha=0.6, label='LR')
plt.legend()
plt.title('Test-set probability distribution')
plt.xlabel('P(Attrition=1)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('prob_dist_xgb_vs_lr.png', dpi=120)
plt.close()
log_print("Probability histogram saved -> prob_dist_xgb_vs_lr.png")


