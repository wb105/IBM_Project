import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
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

from sklearn.preprocessing import OneHotEncoder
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
    # 新增：特征交互构造（与原有特征兼容，严格控制规模）
    # 说明：
    # - 仅当相关列存在时才创建交互，以保持兼容性
    # - 交互列统一以 'INTER_' 前缀命名，便于事后追踪重要性变化
    def add_feature_interactions(df_local):
        interactions = [
            ('Age', 'MonthlyIncome'),
            ('YearsAtCompany', 'JobLevel'),
            ('DistanceFromHome', 'BusinessTravel_Travel_Frequently'),
            ('JobSatisfaction', 'OverTime_Yes'),
            ('WorkLifeBalance', 'JobSatisfaction'),
            ('EnvironmentSatisfaction', 'JobInvolvement'),
        ]
        for a, b in interactions:
            if a in df_local.columns and b in df_local.columns:
                col_name = f'INTER_{a}__{b}'
                df_local[col_name] = df_local[a] * df_local[b]
        return df_local
    df = add_feature_interactions(df)
    return df, encoder, skewed_features
def transform_features(df, encoder, skewed_features):
    # // ... existing code ...
    # 编码类别特征
    nominal_features = ['BusinessTravel','Department','EducationField','Gender','JobRole','MaritalStatus','OverTime']
    encoded = encoder.transform(df[nominal_features])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(nominal_features), index=df.index)
    df = df.drop(nominal_features, axis=1)
    df = pd.concat([df, encoded_df], axis=1)
    # // ... existing code ...
    # 处理偏态分布
    for col in skewed_features:
        df[col] = np.log1p(df[col])
    # // ... existing code ...
    # 新增：特征交互（与训练阶段一致，确保测试集包含被选中的交互列）
    # 说明：仅当双方列存在才构造交互，避免不兼容
    def add_feature_interactions(df_local):
        interactions = [
            ('Age', 'MonthlyIncome'),
            ('YearsAtCompany', 'JobLevel'),
            ('DistanceFromHome', 'BusinessTravel_Travel_Frequently'),
            ('JobSatisfaction', 'OverTime_Yes'),
            ('WorkLifeBalance', 'JobSatisfaction'),
            ('EnvironmentSatisfaction', 'JobInvolvement'),
        ]
        for a, b in interactions:
            if a in df_local.columns and b in df_local.columns:
                col_name = f'INTER_{a}__{b}'
                df_local[col_name] = df_local[a] * df_local[b]
        return df_local
    df = add_feature_interactions(df)
    # // ... existing code ...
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
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold
# 新增：KFold 用于堆叠
from sklearn.model_selection import KFold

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


from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 使用交叉验证进行浅层调参（避免早停，搜索空间小以降低过拟合）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {
    'n_estimators': [200, 300, 400],
    'learning_rate': [0.05, 0.1],
    'max_depth': [4, 6],
    'subsample': [0.7, 0.8, 1.0],          # 行采样（小于1更稳健）
    'colsample_bytree': [0.7, 0.8, 1.0],   # 列采样（小于1抑制过拟合）
    'reg_lambda': [1.0, 1.5, 2.0],         # L2 正则更强
    'reg_alpha': [0.0, 0.5],               # 新增 L1 正则，促稀疏
    'min_child_weight': [1, 3],
    'gamma': [0.0, 0.1, 0.2]               # 更保守的复杂度惩罚
}

base_model = XGBClassifier(
    random_state=42,
    eval_metric='logloss'
)

grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv,
    n_jobs=-1,
    verbose=0,
    refit=True
)

grid.fit(X_train_selected, y_train_balanced)
print("Best params:", grid.best_params_)
print(f"CV best ROC AUC: {grid.best_score_:.4f}")

# 使用最佳模型在整个训练集上拟合
model = grid.best_estimator_

# 使用训练好的模型在测试集上进行预测
y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

# 打印分类报告
print(classification_report(y_test, y_pred))

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("混淆矩阵：\n", cm)

# 计算 ROC AUC 分数
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC AUC Score: {roc_auc:.4f}")
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Score: {accuracy:.4f}")
# 新增：过拟合评估指标与拟合过程可视化（不修改模型）
# 1) 过拟合评估指标（泛化差距：Train vs Test）
y_train_pred_proba = model.predict_proba(X_train_selected)[:, 1]
y_train_pred = (y_train_pred_proba >= 0.5).astype(int)
train_auc = roc_auc_score(y_train_balanced, y_train_pred_proba)
train_acc = accuracy_score(y_train_balanced, y_train_pred)
gap_auc = train_auc - roc_auc
gap_acc = train_acc - accuracy
print(f"Train ROC AUC: {train_auc:.4f} | Test ROC AUC: {roc_auc:.4f} | Gap(AUC): {gap_auc:+.4f}")
print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {accuracy:.4f} | Gap(ACC): {gap_acc:+.4f}")
# 2) 新增：训练/验证损失、AUC、ACC 随迭代的曲线监控（直观观察过拟合）
# 说明：使用 XGBoost 的 iteration_range 逐步评估前 n 棵树的性能
n_estimators = getattr(model, 'n_estimators', 0)
if n_estimators and n_estimators > 0:
    tree_points = sorted(set(np.linspace(1, n_estimators, num=min(30, n_estimators), dtype=int)))
    auc_train_curve, auc_test_curve = [], []
    acc_train_curve, acc_test_curve = [], []
    loss_train_curve, loss_test_curve = [], []
    gap_auc_curve = []
    for n in tree_points:
        proba_train_n = model.predict_proba(X_train_selected, iteration_range=(0, n))[:, 1]
        proba_test_n  = model.predict_proba(X_test_selected,  iteration_range=(0, n))[:, 1]
        auc_train_curve.append(roc_auc_score(y_train_balanced, proba_train_n))
        auc_test_curve.append(roc_auc_score(y_test,           proba_test_n))
        acc_train_curve.append(accuracy_score(y_train_balanced, (proba_train_n >= 0.5).astype(int)))
        acc_test_curve.append(accuracy_score(y_test,            (proba_test_n  >= 0.5).astype(int)))
        loss_train_curve.append(log_loss(y_train_balanced, proba_train_n))
        loss_test_curve.append(log_loss(y_test,           proba_test_n))
        gap_auc_curve.append(auc_train_curve[-1] - auc_test_curve[-1])

    # 3) 新增：特征重要性记录（便于观察交互特征的贡献变化）
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=selected_features).sort_values(ascending=False)
    print("Top-15 Feature Importances:")
    print(feat_imp.head(15))
    try:
        save_imp_path = os.path.join(os.path.dirname(__file__), 'feature_importance.csv')
        feat_imp.to_csv(save_imp_path, header=['importance'])
        print(f"Feature importance saved to: {save_imp_path}")
    except Exception as e:
        print(f"Save feature importance failed: {e}")

    # 4) 生成综合监控图（AUC/ACC/LOSS 曲线 + Top-15 特征重要性）
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].plot(tree_points, loss_train_curve, label='Train LogLoss')
    axes[0, 0].plot(tree_points, loss_test_curve,  label='Test LogLoss')
    axes[0, 0].set_title('LogLoss vs Trees')
    axes[0, 0].set_xlabel('Trees')
    axes[0, 0].set_ylabel('LogLoss')
    axes[0, 0].legend()

    axes[0, 1].plot(tree_points, auc_train_curve, label='Train AUC')
    axes[0, 1].plot(tree_points, auc_test_curve,  label='Test AUC')
    axes[0, 1].plot(tree_points, gap_auc_curve,   label='Gap(AUC)', linestyle='--', color='red')
    axes[0, 1].set_title('AUC vs Trees')
    axes[0, 1].set_xlabel('Trees')
    axes[0, 1].set_ylabel('AUC')
    axes[0, 1].legend()

    axes[1, 0].plot(tree_points, acc_train_curve, label='Train ACC')
    axes[1, 0].plot(tree_points, acc_test_curve,  label='Test ACC')
    axes[1, 0].set_title('Accuracy vs Trees')
    axes[1, 0].set_xlabel('Trees')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()

    top15 = feat_imp.head(15)
    axes[1, 1].barh(top15.index[::-1], top15.values[::-1])
    axes[1, 1].set_title('Top-15 Feature Importances')
    axes[1, 1].set_xlabel('Importance')
    axes[1, 1].set_ylabel('Feature')

    plt.tight_layout()
    save_fig_path = os.path.join(os.path.dirname(__file__), 'metrics_curves_REFIT.png')
    plt.savefig(save_fig_path, dpi=160)
    print(f"Metrics figure saved to: {save_fig_path}")


'''       
              precision    recall  f1-score   support

           0       0.91      0.96      0.93       297
           1       0.66      0.47      0.55        53

    accuracy                           0.88       350
   macro avg       0.78      0.71      0.74       350
weighted avg       0.87      0.88      0.87       350

混淆矩阵：
 [[284  13]
 [ 28  25]]
ROC AUC Score: 0.8583
Accuracy Score: 0.8829
Train ROC AUC: 1.0000 | Test ROC AUC: 0.8583 | Gap(AUC): +0.1417
Train Accuracy: 0.9989 | Test Accuracy: 0.8829 | Gap(ACC): +0.1161
'''