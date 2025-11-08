import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_classif, SelectKBest, chi2
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import joblib

warnings.filterwarnings("ignore")

TRAIN_PATH = 'train.csv'
TEST_PATH = 'test.csv'
TARGET_COL = 'Attrition'
DROP_COLS = ['EmployeeNumber', 'Over18', 'StandardHours']

class FeatureAnalyzer:
    """特征与目标变量关联强度分析器"""
    
    def __init__(self, df, target_col):
        self.df = df.copy()
        self.target_col = target_col
        self.target = self._prepare_target(df[target_col])
        self.numeric_cols = []
        self.categorical_cols = []
        self.association_results = {}
        
    def _prepare_target(self, y_series):
        """准备目标变量"""
        if y_series.dtype == object:
            y_series = y_series.str.strip().str.lower()
            mapping = {'yes': 1, 'no': 0, 'y': 1, 'n': 0}
            y_numeric = y_series.map(mapping)
            if y_numeric.isnull().any():
                y_numeric = y_series.astype('category').cat.codes
            return y_numeric.values
        return y_series.values
    
    def identify_feature_types(self):
        """识别数值型和类别型特征"""
        for col in self.df.columns:
            if col == self.target_col or col in DROP_COLS:
                continue
            if self.df[col].dtype in ['int64', 'float64']:
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)
        
        print(f"数值型特征 ({len(self.numeric_cols)}): {self.numeric_cols}")
        print(f"类别型特征 ({len(self.categorical_cols)}): {self.categorical_cols}")
    
    def analyze_numeric_associations(self):
        """分析数值型特征与目标变量的关联"""
        print("\n=== 数值型特征关联分析 ===")
        numeric_associations = []
        
        for col in self.numeric_cols:
            # 处理缺失值
            col_data = self.df[col].fillna(self.df[col].median())
            
            # Pearson相关系数
            pearson_corr, pearson_p = pearsonr(col_data, self.target)
            
            # Spearman相关系数
            spearman_corr, spearman_p = spearmanr(col_data, self.target)
            
            # 互信息
            mi_score = mutual_info_classif(col_data.values.reshape(-1, 1), self.target, random_state=42)[0]
            
            # 按目标变量分组的统计差异
            group_0 = col_data[self.target == 0]
            group_1 = col_data[self.target == 1]
            mean_diff = abs(group_1.mean() - group_0.mean())
            std_diff = abs(group_1.std() - group_0.std())
            
            numeric_associations.append({
                'feature': col,
                'pearson_corr': abs(pearson_corr),
                'pearson_p': pearson_p,
                'spearman_corr': abs(spearman_corr),
                'spearman_p': spearman_p,
                'mutual_info': mi_score,
                'mean_diff': mean_diff,
                'std_diff': std_diff
            })
        
        # 转换为DataFrame并排序
        numeric_df = pd.DataFrame(numeric_associations)
        numeric_df['combined_score'] = (
            numeric_df['pearson_corr'] * 0.3 + 
            numeric_df['spearman_corr'] * 0.3 + 
            numeric_df['mutual_info'] * 0.4
        )
        numeric_df = numeric_df.sort_values('combined_score', ascending=False)
        
        self.association_results['numeric'] = numeric_df
        print(numeric_df[['feature', 'pearson_corr', 'spearman_corr', 'mutual_info', 'combined_score']].round(4))
        
        return numeric_df
    
    def analyze_categorical_associations(self):
        """分析类别型特征与目标变量的关联"""
        print("\n=== 类别型特征关联分析 ===")
        categorical_associations = []
        
        for col in self.categorical_cols:
            # 处理缺失值
            col_data = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown')
            
            # 卡方检验
            contingency_table = pd.crosstab(col_data, self.target)
            chi2_stat, chi2_p, dof, expected = chi2_contingency(contingency_table)
            
            # Cramér's V (标准化的卡方统计量)
            n = contingency_table.sum().sum()
            cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
            
            # 互信息
            le = LabelEncoder()
            col_encoded = le.fit_transform(col_data.astype(str))
            mi_score = mutual_info_classif(col_encoded.reshape(-1, 1), self.target, random_state=42)[0]
            
            # 计算各类别的流失率差异
            attrition_rates = pd.crosstab(col_data, self.target, normalize='index')[1]
            rate_variance = attrition_rates.var()
            
            categorical_associations.append({
                'feature': col,
                'chi2_stat': chi2_stat,
                'chi2_p': chi2_p,
                'cramers_v': cramers_v,
                'mutual_info': mi_score,
                'rate_variance': rate_variance,
                'unique_values': col_data.nunique()
            })
        
        # 转换为DataFrame并排序
        categorical_df = pd.DataFrame(categorical_associations)
        categorical_df['combined_score'] = (
            categorical_df['cramers_v'] * 0.4 + 
            categorical_df['mutual_info'] * 0.4 + 
            categorical_df['rate_variance'] * 0.2
        )
        categorical_df = categorical_df.sort_values('combined_score', ascending=False)
        
        self.association_results['categorical'] = categorical_df
        print(categorical_df[['feature', 'cramers_v', 'mutual_info', 'rate_variance', 'combined_score']].round(4))
        
        return categorical_df
    
    def visualize_top_associations(self, top_n=10):
        """可视化顶级关联特征"""
        os.makedirs('data', exist_ok=True)
        
        # 数值型特征可视化
        if 'numeric' in self.association_results:
            top_numeric = self.association_results['numeric'].head(top_n)
            
            plt.figure(figsize=(12, 8))
            for i, (_, row) in enumerate(top_numeric.iterrows()):
                plt.subplot(2, 5, i+1)
                feature = row['feature']
                col_data = self.df[feature].fillna(self.df[feature].median())
                
                # 箱线图
                data_0 = col_data[self.target == 0]
                data_1 = col_data[self.target == 1]
                plt.boxplot([data_0, data_1], labels=['No Attrition', 'Attrition'])
                plt.title(f'{feature}\n(Score: {row["combined_score"]:.3f})')
                plt.xticks(rotation=45)
                
                if i >= 9:  # 只显示前10个
                    break
            
            plt.tight_layout()
            plt.savefig('data/attrition_numeric_boxplots.png', dpi=120, bbox_inches='tight')
            plt.close()
        
        # 类别型特征可视化
        if 'categorical' in self.association_results:
            top_categorical = self.association_results['categorical'].head(5)
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, (_, row) in enumerate(top_categorical.iterrows()):
                if i >= 6:
                    break
                    
                feature = row['feature']
                col_data = self.df[feature].fillna(self.df[feature].mode()[0] if not self.df[feature].mode().empty else 'Unknown')
                
                # 计算流失率
                attrition_rate = pd.crosstab(col_data, self.target, normalize='index')[1]
                
                ax = axes[i]
                attrition_rate.plot(kind='bar', ax=ax, color='skyblue')
                ax.set_title(f'{feature} Attrition Rate\n(Score: {row["combined_score"]:.3f})')
                ax.set_ylabel('Attrition Rate')
                ax.tick_params(axis='x', rotation=45)
            
            # 隐藏多余的子图
            for j in range(i+1, len(axes)):
                axes[j].set_visible(False)
            
            plt.tight_layout()
            plt.savefig('data/attrition_categorical_rates.png', dpi=120, bbox_inches='tight')
            plt.close()
    
    def get_top_features(self, top_n_numeric=10, top_n_categorical=8):
        """获取顶级特征列表"""
        top_features = {
            'numeric': [],
            'categorical': []
        }
        
        if 'numeric' in self.association_results:
            top_features['numeric'] = self.association_results['numeric'].head(top_n_numeric)['feature'].tolist()
        
        if 'categorical' in self.association_results:
            top_features['categorical'] = self.association_results['categorical'].head(top_n_categorical)['feature'].tolist()
        
        return top_features

class EnhancedFeatureEngineer:
    """增强的特征工程器，包含强语义特征交互"""
    
    def __init__(self, top_features):
        self.top_features = top_features
        self.feature_interactions = []
        
    def create_semantic_interactions(self, df):
        """创建强语义的特征交互"""
        df_enhanced = df.copy()
        
        # 1. 工作满意度综合指标
        satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction', 'WorkLifeBalance']
        available_satisfaction = [col for col in satisfaction_cols if col in df.columns]
        if len(available_satisfaction) >= 2:
            df_enhanced['SatisfactionScore'] = df[available_satisfaction].mean(axis=1)
            self.feature_interactions.append('SatisfactionScore')
        
        # 2. 职业发展指标
        if 'YearsAtCompany' in df.columns and 'YearsSinceLastPromotion' in df.columns:
            df_enhanced['PromotionRate'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
            self.feature_interactions.append('PromotionRate')
        
        # 3. 薪资与绩效比率
        if 'MonthlyIncome' in df.columns and 'PerformanceRating' in df.columns:
            df_enhanced['IncomePerformanceRatio'] = df['MonthlyIncome'] / (df['PerformanceRating'] + 1)
            self.feature_interactions.append('IncomePerformanceRatio')
        
        # 4. 工作强度指标
        if 'OverTime' in df.columns and 'WorkLifeBalance' in df.columns:
            overtime_encoded = (df['OverTime'] == 'Yes').astype(int)
            df_enhanced['WorkIntensity'] = overtime_encoded * (5 - df['WorkLifeBalance'])  # 加班且工作生活平衡差
            self.feature_interactions.append('WorkIntensity')
        
        # 5. 经验与职级匹配度
        if 'TotalWorkingYears' in df.columns and 'JobLevel' in df.columns:
            df_enhanced['ExperienceLevelMismatch'] = abs(df['TotalWorkingYears'] - df['JobLevel'] * 5)
            self.feature_interactions.append('ExperienceLevelMismatch')
        
        # 6. 部门与加班交互
        if 'Department' in df.columns and 'OverTime' in df.columns:
            df_enhanced['Department_OverTime'] = df['Department'].astype(str) + '_' + df['OverTime'].astype(str)
            self.feature_interactions.append('Department_OverTime')
        
        # 7. 年龄与工作年限比率
        if 'Age' in df.columns and 'TotalWorkingYears' in df.columns:
            df_enhanced['AgeWorkRatio'] = df['TotalWorkingYears'] / (df['Age'] + 1)
            self.feature_interactions.append('AgeWorkRatio')
        
        # 8. 教育与收入匹配度
        if 'Education' in df.columns and 'MonthlyIncome' in df.columns:
            # 按教育水平分组计算收入分位数
            education_income_median = df.groupby('Education')['MonthlyIncome'].median()
            df_enhanced['EducationIncomeGap'] = df.apply(
                lambda row: row['MonthlyIncome'] - education_income_median.get(row['Education'], row['MonthlyIncome']), 
                axis=1
            )
            self.feature_interactions.append('EducationIncomeGap')
        
        # 9. 距离与出差频率交互
        if 'DistanceFromHome' in df.columns and 'BusinessTravel' in df.columns:
            travel_weight = {'Non-Travel': 0, 'Travel_Rarely': 1, 'Travel_Frequently': 2}
            df_enhanced['TravelDistanceStress'] = df['DistanceFromHome'] * df['BusinessTravel'].map(travel_weight).fillna(1)
            self.feature_interactions.append('TravelDistanceStress')
        
        # 10. 股票期权与收入比率
        if 'StockOptionLevel' in df.columns and 'MonthlyIncome' in df.columns:
            df_enhanced['StockIncomeRatio'] = df['StockOptionLevel'] / (df['MonthlyIncome'] / 1000 + 1)
            self.feature_interactions.append('StockIncomeRatio')
        
        print(f"创建了 {len(self.feature_interactions)} 个特征交互: {self.feature_interactions}")
        return df_enhanced

def load_and_analyze_data():
    """加载数据并进行特征关联分析"""
    # 加载数据
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"请确认 {TRAIN_PATH} 位于当前目录。")
    
    train_df = pd.read_csv(TRAIN_PATH)
    print(f"训练数据形状: {train_df.shape}")
    
    # 删除无用列
    for col in DROP_COLS:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
    
    # 特征关联分析
    analyzer = FeatureAnalyzer(train_df, TARGET_COL)
    analyzer.identify_feature_types()
    
    # 分析数值型和类别型特征
    numeric_results = analyzer.analyze_numeric_associations()
    categorical_results = analyzer.analyze_categorical_associations()
    
    # 可视化
    analyzer.visualize_top_associations()
    
    # 获取顶级特征
    top_features = analyzer.get_top_features()
    
    return train_df, top_features, analyzer

def enhanced_preprocessing_pipeline(numeric_cols, categorical_cols, feature_interactions):
    """创建增强的预处理管道"""
    # 数值特征处理：中位数填充 + 标准化
    num_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 类别特征处理：众数填充 + 独热编码
    cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
    ])
    
    # 特征交互列（数值型）处理
    interaction_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 组合预处理器
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipe, numeric_cols),
            ('cat', cat_pipe, categorical_cols),
            ('interactions', interaction_pipe, feature_interactions),
        ],
        remainder='drop'
    )
    
    return preprocessor

def main():
    """主函数"""
    print("=== 增强特征工程与关联分析 ===")
    
    # 1. 数据加载与分析
    train_df, top_features, analyzer = load_and_analyze_data()
    
    # 2. 创建特征交互
    engineer = EnhancedFeatureEngineer(top_features)
    train_enhanced = engineer.create_semantic_interactions(train_df)
    
    # 3. 准备特征列
    all_numeric = top_features['numeric'] + [col for col in engineer.feature_interactions 
                                           if train_enhanced[col].dtype in ['int64', 'float64']]
    all_categorical = top_features['categorical'] + [col for col in engineer.feature_interactions 
                                                   if train_enhanced[col].dtype == 'object']
    
    print(f"\n选择的数值特征 ({len(all_numeric)}): {all_numeric}")
    print(f"选择的类别特征 ({len(all_categorical)}): {all_categorical}")
    
    # 4. 准备训练数据
    feature_cols = all_numeric + all_categorical
    X_all = train_enhanced[feature_cols].copy()
    y_all = analyzer._prepare_target(train_enhanced[TARGET_COL])
    
    # 5. 创建增强的预处理管道
    preprocessor = enhanced_preprocessing_pipeline(all_numeric, all_categorical, [])
    
    # 6. 训练验证分割
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    
    # 7. 预处理
    X_train_processed = preprocessor.fit_transform(X_train)
    X_valid_processed = preprocessor.transform(X_valid)
    
    print(f"\n预处理后训练集维度: {X_train_processed.shape}")
    print(f"预处理后验证集维度: {X_valid_processed.shape}")
    
    # 8. 计算类别权重
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(f"类别权重 scale_pos_weight: {scale_pos_weight:.4f}")
    
    # 9. XGBoost模型训练
    param_grid = {
        'n_estimators': [150, 200, 250],
        'max_depth': [4, 5, 6],
        'learning_rate': [0.05, 0.1, 0.15],
        'min_child_weight': [1, 3, 5],
        'gamma': [0.0, 0.1, 0.2],
        'reg_lambda': [1.0, 2.0, 5.0],
        'reg_alpha': [0.0, 0.5, 1.0],
    }
    
    base_xgb = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',
        device='cpu',
        n_jobs=-1,
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )
    
    print("\n开始网格搜索...")
    gs = GridSearchCV(
        estimator=base_xgb,
        param_grid=param_grid,
        cv=3,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    gs.fit(X_train_processed, y_train)
    best_model = gs.best_estimator_
    
    print(f"最优参数: {gs.best_params_}")
    print(f"最优CV分数: {gs.best_score_:.4f}")
    
    # 10. 验证集评估
    y_valid_pred = best_model.predict(X_valid_processed)
    y_valid_proba = best_model.predict_proba(X_valid_processed)[:, 1]
    
    valid_acc = accuracy_score(y_valid, y_valid_pred)
    valid_auc = roc_auc_score(y_valid, y_valid_proba)
    
    print(f"\n验证集准确率: {valid_acc:.4f}")
    print(f"验证集AUC: {valid_auc:.4f}")
    print("\n分类报告:")
    print(classification_report(y_valid, y_valid_pred, digits=4))
    
    # 11. 特征重要性分析
    feature_names = (preprocessor.named_transformers_['num'].get_feature_names_out(all_numeric).tolist() +
                    preprocessor.named_transformers_['cat'].get_feature_names_out(all_categorical).tolist())
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n前20个重要特征:")
    print(importance_df.head(20))
    
    # 保存特征重要性
    os.makedirs('data', exist_ok=True)
    importance_df.to_csv('data/enhanced_feature_importance.csv', index=False)
    
    # 可视化特征重要性
    plt.figure(figsize=(12, 8))
    top_20_features = importance_df.head(20)
    plt.barh(range(len(top_20_features)), top_20_features['importance'])
    plt.yticks(range(len(top_20_features)), top_20_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Feature Importances (Enhanced Model)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('data/enhanced_feature_importance_top20.png', dpi=120, bbox_inches='tight')
    plt.close()
    
    # 12. 保存模型和预处理器
    best_model.save_model('data/enhanced_xgb_model.json')
    joblib.dump(preprocessor, 'data/enhanced_preprocessor.joblib')
    joblib.dump(engineer, 'data/feature_engineer.joblib')
    
    print("\n已保存增强模型和预处理器到 data/ 目录")
    print("- enhanced_xgb_model.json: XGBoost模型")
    print("- enhanced_preprocessor.joblib: 预处理器")
    print("- feature_engineer.joblib: 特征工程器")
    print("- enhanced_feature_importance.csv: 特征重要性")

if __name__ == '__main__':
    main()