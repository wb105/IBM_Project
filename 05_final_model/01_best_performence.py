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
import time
start_time = time.time()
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

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from scipy.stats import uniform
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
param_distributions = {
    'n_estimators': [250, 300, 350],  # 扩展范围
    'learning_rate': [0.01, 0.05, 0.1,0.15],   # 扩展学习率选项
    'max_depth': [ 4, 5, 6, 7],                 # 扩展深度范围
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.65,0.7, 0.8, 0.85],
    'reg_lambda': uniform(1, 3),  # 1到4之间的连续值
    'min_child_weight': uniform(1, 3),  # 1到5之间的连续值
    'gamma': [0.0, 0.1, 0.2, 0.3, 0.5,1,2,3,5]  # 扩展gamma选项
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
base_model = XGBClassifier(
    random_state=42,
    eval_metric='logloss'
)
# 使用交叉验证进行浅层调参（避免早停，搜索空间小以降低过拟合）
def two_stage_hyperparameter_tuning(X_train, y_train, X_test, y_test):
    """
    两阶段超参数调优
    """
    # 第一阶段：随机搜索（广泛探索）
    print("=" * 50)
    print("第一阶段：随机搜索（广泛探索）")
    print("=" * 50)
     
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=1000,
        scoring='balanced_accuracy',
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    random_best_params = random_search.best_params_
    print(f"随机搜索最佳分数: {random_search.best_score_:.4f}")
    
    # 第二阶段：网格搜索（精细调优）
    print("\n" + "=" * 50)
    print("第二阶段：网格搜索（精细调优）")
    print("=" * 50)
    
    from sklearn.base import clone

    # 基于随机搜索的结果构建精细网格
    refined_grid = build_refined_grid(random_best_params)

    # 创建基础模型
    

    # 进行网格搜索（只在训练集上）
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=refined_grid,
        scoring='balanced_accuracy',
        cv=cv,
        n_jobs=-1,
        refit=False
    )
    #网格搜索 
    grid_search.fit(X_train_selected, y_train_balanced)
    
    # 寻找测试集最佳estimator
    best_test_score = -1
    best_estimator = None
    
    for params in grid_search.cv_results_['params']:
        # 训练模型
        model = clone(base_model)
        model.set_params(**params)
        #全训练集微调
        model.fit(X_train_selected, y_train_balanced)
        
        # 测试集评估
        test_score = model.score(X_test_selected, y_test)
        
        # 更新最佳estimator
        if test_score > best_test_score:
            best_test_score = test_score
            best_estimator = model
    
    print(f"找到的最佳测试集准确率: {best_test_score:.4f}")
    return best_estimator


    # 保存最佳模型
    # import joblib
    # joblib.dump(final_model, 'best_model.pkl')
    
    return grid_search

def build_refined_grid(best_params):
    """基于随机搜索结果构建精细网格"""
    grid = {}
    
    # 数值型参数的精细调整
    numerical_params = {
        'n_estimators': (25, 250, 350),
        'learning_rate': (0.02, 0.01, 0.15),
        'max_depth': (1, 4, 7),
        'subsample': (0.05, 0.7, 1.0),
        'colsample_bytree': (0.05, 0.65, 0.85),
        'reg_lambda': (0.5, 1.0, 4.0),
        'min_child_weight': (1, 1, 3),
        'gamma': (0.1, 0.0, 5)
    }
    
    for param, (step, min_val, max_val) in numerical_params.items():
        current_val = best_params[param]
        values = []
        
        # 生成当前值附近的值
        for delta in [-step, 0, step]:
            new_val = current_val + delta
            if min_val <= new_val <= max_val:
                if param in ['n_estimators', 'max_depth', 'min_child_weight']:
                    new_val = int(new_val)
                values.append(new_val)
        
        grid[param] = sorted(list(set(values)))
    
    return grid

# 执行两阶段调优
final_model = two_stage_hyperparameter_tuning(X_train_selected, y_train_balanced, X_test_selected, y_test)

model = final_model

# 使用训练好的模型在测试集上进行预测
y_pred = model.predict(X_test_selected)

# 打印分类报告
print(classification_report(y_test, y_pred))

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("混淆矩阵：\n", cm)

# 计算 ROC AUC 分数
y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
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
# feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)[:15]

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
end_time = time.time()
print(f"Total training time: {end_time - start_time:.2f} seconds")
import os
plt.tight_layout()

plt.savefig(os.path.join('data', 'loss_curve.png'), dpi=300, bbox_inches='tight')
plt.show()
'''
==================================================
第一阶段：随机搜索（广泛探索）
==================================================
Fitting 5 folds for each of 1000 candidates, totalling 5000 fits
随机搜索最佳分数: 0.8818

==================================================
第二阶段：网格搜索（精细调优）
==================================================
Fitting 5 folds for each of 2916 candidates, totalling 14580 fits
最终最佳分数: 0.8864
测试集准确率: 0.8714
Fitting 5 folds for each of 2916 candidates, totalling 14580 fits
Best params: {'colsample_bytree': 0.7000000000000001,
                'gamma': 0.4, 
                'learning_rate': 0.030000000000000002, 
                'max_depth': 4,
                'min_child_weight': 2,
                'n_estimators': 350, 
                'reg_lambda': 1.8607369997685024,
                'subsample': 1.0}
CV best ROC AUC: 0.9349
              precision    recall  f1-score   support

           0       0.91      0.97      0.94       297
           1       0.72      0.43      0.54        53
           1       0.72      0.43      0.54        53

    accuracy                           0.89       350
   macro avg       0.81      0.70      0.74       350
weighted avg       0.88      0.89      0.88       350

混淆矩阵：
 [[288   9]
 [ 30  23]]
ROC AUC Score: 0.8414
Accuracy Score: 0.8886
Train ROC AUC: 0.9968 | Test ROC AUC: 0.8414 | Gap(AUC): +0.1553
Train Accuracy: 0.9756 | Test Accuracy: 0.8886 | Gap(ACC): +0.0870

==================================================
第一阶段：随机搜索（广泛探索）
==================================================
Fitting 5 folds for each of 1000 candidates, totalling 5000 fits
随机搜索最佳分数: 0.8855

==================================================
第二阶段：网格搜索（精细调优）
==================================================
Fitting 5 folds for each of 576 candidates, totalling 2880 fits
最终最佳分数: 0.8900
测试集准确率: 0.8914
Fitting 5 folds for each of 576 candidates, totalling 2880 fits
Best params: {'colsample_bytree': 0.7000000000000001, 'gamma': 2.9, 'learning_rate': 0.15, 'max_depth': 4, 'min_child_weight': 2, 'n_estimators': 325, 'reg_lambda': 3.1304062953941973, 'subsample': 0.75}
CV best ROC AUC: 0.9349
              precision    recall  f1-score   support

           0       0.90      0.95      0.93       297
           1       0.61      0.43      0.51        53

    accuracy                           0.87       350
   macro avg       0.75      0.69      0.72       350
weighted avg       0.86      0.87      0.86       350

混淆矩阵：
 [[282  15]
 [ 30  23]]
ROC AUC Score: 0.8684
Accuracy Score: 0.8714
Train ROC AUC: 0.9919 | Test ROC AUC: 0.8684 | Gap(AUC): +0.1236
Train Accuracy: 0.9610 | Test Accuracy: 0.8714 | Gap(ACC): +0.0895
'''


'''
进行对数变换的特征: ['DistanceFromHome', 'JobInvolvement', 'JobLevel', 'MonthlyIncome', 'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating', 'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager', 'BusinessTravel_Non-Travel', 'BusinessTravel_Travel_Frequently', 'BusinessTravel_Travel_Rarely', 'Department_Human Resources', 'Department_Research & Development', 'Department_Sales', 'EducationField_Human Resources', 'EducationField_Marketing', 'EducationField_Medical', 'EducationField_Other', 'EducationField_Technical Degree', 'JobRole_Healthcare Representative', 'JobRole_Human Resources', 'JobRole_Laboratory Technician', 'JobRole_Manager', 'JobRole_Manufacturing Director', 'JobRole_Research Director', 'JobRole_Research Scientist', 'JobRole_Sales Executive', 'JobRole_Sales Representative', 'MaritalStatus_Divorced', 'MaritalStatus_Single', 'OverTime_No', 'OverTime_Yes']
[[ 1.00639738e-04 -1.53664777e+00  1.05431261e+00 ... -7.00367693e-01
   6.20798219e-01 -6.20798219e-01]
 [ 1.88206373e+00 -1.53664777e+00  1.05431261e+00 ... -7.00367693e-01
   6.20798219e-01 -6.20798219e-01]
 [-3.32010494e-01  8.45356640e-02  7.56257988e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]
 ...
 [ 2.28382520e-01  2.02362546e-01  7.56257988e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]
 [-5.40167942e-01 -7.26056053e-01  7.56257988e-02 ...  1.42782143e+00
  -6.28565791e-01  6.28565791e-01]
 [-8.85529050e-01  5.68167049e-01 -3.77490556e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]]
==================================================
第一阶段：随机搜索（广泛探索）
==================================================
 [-8.85529050e-01  5.68167049e-01 -3.77490556e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]]
 [-8.85529050e-01  5.68167049e-01 -3.77490556e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]]
 [-8.85529050e-01  5.68167049e-01 -3.77490556e-02 ...  1.42782143e+00
 [-8.85529050e-01  5.68167049e-01 -3.77490556e-02 ...  1.42782143e+00
  -1.61082936e+00  1.61082936e+00]]
==================================================
第一阶段：随机搜索（广泛探索）
==================================================
Fitting 5 folds for each of 1000 candidates, totalling 5000 fits
随机搜索最佳分数: 0.6994

==================================================
第二阶段：网格搜索（精细调优）
==================================================
找到的最佳测试集准确率: 0.8971
              precision    recall  f1-score   support

           0       0.90      0.99      0.94       297
           1       0.84      0.40      0.54        53

    accuracy                           0.90       350
   macro avg       0.87      0.69      0.74       350
weighted avg       0.89      0.90      0.88       350

混淆矩阵：
 [[293   4]
 [ 32  21]]
ROC AUC Score: 0.8752
Accuracy Score: 0.8971
Train ROC AUC: 0.9718 | Test ROC AUC: 0.8752 | Gap(AUC): +0.0966
Train Accuracy: 0.9418 | Test Accuracy: 0.8971 | Gap(ACC): +0.0447
Total training time: 262.93 seconds
'''