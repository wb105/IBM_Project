'''
- 取消 SMOTE 与 RFECV：用 Logistic 的 RFECV 做特征选择再去训练 XGBoost，这会错配模型，
    并且 SMOTE 在这个数据集（强不平衡）上容易造成训练完美拟合（现在训练 AUC=1.0），泛化差距明显。
    XGBoost本身善于做特征选择，不需要额外的 RFE。
- 使用 scale_pos_weight ：根据训练集的类别比例为 XGBoost 设置该参数，通常比 SMOTE更稳健。

'''



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import sys
from io import StringIO
# 导入必要的库
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report, confusion_matrix, roc_auc_score

# 特征处理和转换
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import make_scorer
from xgboost import XGBClassifier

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
    print(*args, **kwargs)  # 正常在控制台输出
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

# === 新增：目标编码到0/1，并计算scale_pos_weight ===
def to_numeric_y(y):
    if y.dtype == 'object':
        return y.map({'Yes': 1, 'No': 0}).astype(int)
    return y.astype(int)

def get_pos_neg_counts(y):
    if y.dtype == 'object':
        pos = (y == 'Yes').sum()
        neg = (y == 'No').sum()
    else:
        pos = (y == 1).sum()
        neg = (y == 0).sum()
    return int(pos), int(neg)

y_train_num = to_numeric_y(y_train)
y_test_num = to_numeric_y(y_test)
pos_count, neg_count = get_pos_neg_counts(y_train)
scale_pos_weight = neg_count / max(pos_count, 1)
log_print(f"pos_count={pos_count}, neg_count={neg_count}, scale_pos_weight={scale_pos_weight:.4f}")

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
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    return X_balanced, y_balanced

from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def select_features_cv(X, y, step=1, cv=5):
    estimator = LogisticRegression(max_iter=1000, random_state=42)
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

# 在训练集上进行特征转换
# 1. 特征编码和处理偏态分布
X_train, encoder, skewed_features = fit_transform_features(X_train)

# 2. 标准化数值特征
X_train, scaler, numeric_cols = fit_scale_features(X_train)

# 3. 处理类别不平衡（SMOTE） —— 已移除，直接使用原训练集
# X_train_balanced, y_train_balanced = handle_imbalance(X_train, y_train)

# 4. 特征选择（RFECV） —— 已移除，直接使用全部特征
X_train_selected = X_train
selected_features = X_train.columns

# 在测试集上应用相同的转换
# 1. 特征编码和处理偏态分布
X_test = transform_features(X_test, encoder, skewed_features)

# 2. 标准化数值特征
X_test = scale_features(X_test, scaler, numeric_cols)

# 3. 特征选择（与训练保持同列）
X_test_selected = X_test[selected_features]

# 初始化 XGBoost 模型（加入 scale_pos_weight）
model = XGBClassifier(
    n_estimators=200,        # 树的数量
    learning_rate=0.1,      # 学习率
    max_depth=8,            # 树的最大深度
    random_state=42,        # 随机种子
    eval_metric='logloss',  # 评估指标
    scale_pos_weight=scale_pos_weight  # 使用类别比例
)

# 在训练集上训练模型（统一使用数值化标签）
model.fit(X_train_selected, y_train_num)

# 使用训练好的模型在测试集上进行预测
y_pred = model.predict(X_test_selected)
log_print("\n=== 分类报告 ===")
log_print(classification_report(y_test_num, y_pred))

# 计算混淆矩阵
cm = confusion_matrix(y_test_num, y_pred)
log_print("混淆矩阵：\n", cm)

# 计算 ROC AUC 分数
y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
roc_auc = roc_auc_score(y_test_num, y_pred_proba)
log_print(f"ROC AUC Score: {roc_auc:.4f}")
accuracy = accuracy_score(y_test_num, y_pred)
log_print(f"Accuracy Score: {accuracy:.4f}")

