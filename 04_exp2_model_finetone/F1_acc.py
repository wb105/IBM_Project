import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold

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
    'n_estimators': [250,300,350],
    'learning_rate': [0.05, 0.1],
    'max_depth': [4, 6],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'reg_lambda': [1.0, 1.5],
    'min_child_weight': [1, 3],
    'gamma': [0.0, 0.1]
}

base_model = XGBClassifier(
    random_state=42,
    eval_metric='logloss'
)
from sklearn.metrics import make_scorer

# 如果需要特定的准确率计算方式
def custom_accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)

accuracy_scorer = make_scorer(custom_accuracy)
grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring=accuracy_scorer,
    cv=cv,
    n_jobs=-1,
    verbose=0,
    refit=True
)

grid.fit(X_train_selected, y_train_balanced)
model = grid.best_estimator_
print("Best params:", grid.best_params_)
print(f"CV best ROC AUC: {grid.best_score_:.4f}")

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

# ============================
# 整合所有图到一个Figure
# ============================
# 学习曲线与loss（按 boosting 阶段）
n_estimators = getattr(model, 'n_estimators', 0)
tree_points = sorted(set(np.linspace(1, n_estimators, num=min(30, n_estimators), dtype=int)))
auc_train_curve, auc_test_curve = [], []
acc_train_curve, acc_test_curve = [], []
loss_train_curve, loss_test_curve = [], []
gap_auc_curve = []

for n in tree_points:
    proba_train_n = model.predict_proba(X_train_selected, iteration_range=(0, n))[:, 1]
    proba_test_n = model.predict_proba(X_test_selected, iteration_range=(0, n))[:, 1]
    auc_train_curve.append(roc_auc_score(y_train_balanced, proba_train_n))
    auc_test_curve.append(roc_auc_score(y_test, proba_test_n))
    acc_train_curve.append(accuracy_score(y_train_balanced, (proba_train_n >= 0.5).astype(int)))
    acc_test_curve.append(accuracy_score(y_test, (proba_test_n >= 0.5).astype(int)))
    loss_train_curve.append(log_loss(y_train_balanced, proba_train_n))
    loss_test_curve.append(log_loss(y_test, proba_test_n))
    gap_auc_curve.append(auc_train_curve[-1] - auc_test_curve[-1])

# 特征重要性（Top 15）
importances = model.feature_importances_
feat_imp = pd.Series(importances, index=selected_features).sort_values(ascending=False)[:15]

# 创建整合图：3行4列（最后一排为 loss 和 3 个过拟合相关图）
fig, axes = plt.subplots(3, 3, figsize=(20, 14))

# 1) 混淆矩阵热力图
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_title('Confusion Matrix (Test)')
axes[0, 0].set_xlabel('Predicted')
axes[0, 0].set_ylabel('Actual')

# 2) ROC 曲线（测试集）
fpr_test, tpr_test, _ = roc_curve(y_test, y_pred_proba)
axes[0, 1].plot(fpr_test, tpr_test, label=f'AUC={roc_auc:.3f}')
axes[0, 1].plot([0, 1], [0, 1], '--', color='gray')
axes[0, 1].set_title('ROC Curve (Test)')
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].legend()

# 3) Precision-Recall 曲线（测试集）
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
ap = average_precision_score(y_test, y_pred_proba)
axes[0, 2].plot(recall, precision, label=f'AP={ap:.3f}')
axes[0, 2].set_title('Precision-Recall Curve (Test)')
axes[0, 2].set_xlabel('Recall')
axes[0, 2].set_ylabel('Precision')
axes[0, 2].legend()

# 4) 特征重要性（Top 15）
axes[1, 0].barh(feat_imp.index[::-1], feat_imp.values[::-1], color=plt.cm.viridis(np.linspace(0, 1, len(feat_imp))))
axes[1, 0].set_title('Top 15 Feature Importances (XGB)')
axes[1, 0].set_xlabel('Importance')
axes[1, 0].set_ylabel('Feature')

# 5) 正负样本概率分布（测试集，阈值=0.5）
sns.histplot(y_pred_proba[y_test == 0], color='steelblue', label='Negative', bins=30, stat='density', alpha=0.6, ax=axes[1, 1])
sns.histplot(y_pred_proba[y_test == 1], color='tomato', label='Positive', bins=30, stat='density', alpha=0.6, ax=axes[1, 1])
axes[1, 1].axvline(0.5, color='black', linestyle='--', label='Threshold=0.5')
axes[1, 1].set_title('Predicted Probability Distribution (Test)')
axes[1, 1].set_xlabel('Predicted Probability')
axes[1, 1].set_ylabel('Density')
axes[1, 1].legend()



# ===== 最后一排：loss 与 3 个过拟合图（按序） =====
# 6) Loss 变化图（Train/Test）
axes[1, 2].plot(tree_points, loss_train_curve, label='Train LogLoss', color='tab:blue')
axes[1, 2].plot(tree_points, loss_test_curve, label='Test LogLoss', color='tab:orange')
axes[1, 2].set_title('Loss Curve (LogLoss vs Trees)')
axes[1, 2].set_xlabel('Number of Trees')
axes[1, 2].set_ylabel('LogLoss')
axes[1, 2].legend()

# 7) AUC 学习曲线（Train/Test）
axes[2, 0].plot(tree_points, auc_train_curve, label='Train AUC', color='tab:blue')
axes[2, 0].plot(tree_points, auc_test_curve, label='Test AUC', color='tab:orange')
axes[2, 0].set_title('Learning Curve (AUC vs Trees)')
axes[2, 0].set_xlabel('Number of Trees')
axes[2, 0].set_ylabel('ROC AUC')
axes[2, 0].legend()

# 8) Accuracy 学习曲线（Train/Test）
axes[2, 1].plot(tree_points, acc_train_curve, label='Train Acc', color='tab:blue')
axes[2, 1].plot(tree_points, acc_test_curve, label='Test Acc', color='tab:orange')
axes[2, 1].set_title('Learning Curve (Accuracy vs Trees)')
axes[2, 1].set_xlabel('Number of Trees')
axes[2, 1].set_ylabel('Accuracy')
axes[2, 1].legend()

# 9) AUC 泛化差距（Train - Test）
axes[2, 2].plot(tree_points, gap_auc_curve, label='Gap(AUC)', color='tab:red')
axes[2, 2].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[2, 2].set_title('Generalization Gap (AUC)')
axes[2, 2].set_xlabel('Number of Trees')
axes[2, 2].set_ylabel('Gap (Train AUC - Test AUC)')
axes[2, 2].legend()
import os
plt.tight_layout()

plt.savefig(os.path.join('data', 'loss_curve.png'), dpi=300, bbox_inches='tight')
plt.show()

'''
Best params: {'colsample_bytree': 0.8, 
                'gamma': 0.0,
                'learning_rate': 0.05,
                'max_depth': 6, 
                'min_child_weight': 1, 
                'n_estimators': 300,
                'reg_lambda': 1.5, 
                'subsample': 0.8}
CV best accuracy: 0.9376
              precision    recall  f1-score   support

           0       0.90      0.98      0.94       297
           1       0.79      0.42      0.54        53

    accuracy                           0.89       350
   macro avg       0.84      0.70      0.74       350
weighted avg       0.89      0.89      0.88       350

混淆矩阵：
 [[291   6]
 [ 31  22]]
ROC AUC Score: 0.8594
Accuracy Score: 0.8943
Train ROC AUC: 1.0000 | Test ROC AUC: 0.8594 | Gap(AUC): +0.1406
Train Accuracy: 1.0000 | Test Accuracy: 0.8943 | Gap(ACC): +0.1057
'''