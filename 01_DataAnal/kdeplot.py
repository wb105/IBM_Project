import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def main():
    # 项目根目录
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(root, 'train.csv')

    # 读取数据
    df = pd.read_csv(train_path)

    # 字段检查
    required_cols = {'Attrition', 'Age'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'缺少必要列: {missing}')

    # Attrition 统一为字符串标签，便于分组显示
    if df['Attrition'].dtype != 'object':
        df['Attrition'] = df['Attrition'].astype(str)

    # 统一类别顺序与调色板（两个子图一致）
    attr_order = sorted(df['Attrition'].unique().tolist())
    palette = dict(zip(attr_order, sns.color_palette('Set2', n_colors=len(attr_order))))

    # 删掉不参与绘图的特征（大小写兼容）
    drop_candidates = ['PerformanceRating', 'StandardHours', 'performancerating', 'standardhours']
    cols_lower_map = {c.lower(): c for c in df.columns}
    to_drop = [cols_lower_map[c] for c in cols_lower_map.keys() if c in {d.lower() for d in drop_candidates}]
    df = df.drop(columns=to_drop, errors='ignore')

    sns.set(style='whitegrid', font_scale=1.0)

    # ---------------- 统计数量：数值类与类别类 ----------------
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    num_cols = [c for c in num_cols if c != 'Attrition']  # 排除目标列
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c != 'Attrition' and c not in to_drop]
    print(f'数值型特征数量: {len(num_cols)} -> {num_cols}')
    print(f'类别型特征数量: {len(cat_cols)} -> {cat_cols}')

    # ---------------- 数值类分布：每行多张子图（每个特征2图：直方图+箱线图） ----------------
    if num_cols:
        n_cols_per_row = 6                 # 每行子图数（直方图+箱线图为一组 => 3个特征/行）
        feats_per_row = max(1, n_cols_per_row // 2)
        rows = int(np.ceil(len(num_cols) / feats_per_row))
        fig, axes = plt.subplots(rows, n_cols_per_row, figsize=(3.2 * n_cols_per_row, 3.0 * rows))
        axes = np.atleast_2d(axes)

        for idx, col in enumerate(num_cols):
            r = idx // feats_per_row
            c = (idx % feats_per_row) * 2
            ax_h = axes[r, c]
            ax_b = axes[r, c + 1]

            # 左：直方图（按 Attrition 分组，颜色与源代码一致）
            sns.histplot(
                data=df,
                x=col,
                hue='Attrition',
                hue_order=attr_order,
                palette=palette,
                bins=30,
                kde=True,
                stat='count',
                multiple='stack',
                alpha=0.7,
                ax=ax_h
            )
            ax_h.set_title(f'{col} Distribution by Attrition (Histogram)')
            ax_h.set_xlabel(col)
            ax_h.set_ylabel('Count')

            # 右：箱线图
            sns.boxplot(
                data=df,
                x='Attrition',
                y=col,
                order=attr_order,
                palette=palette,
                showfliers=True,
                width=0.5,
                ax=ax_b
            )
            ax_b.set_title(f'{col} vs Attrition (Boxplot)')
            ax_b.set_xlabel('Attrition')
            ax_b.set_ylabel(col)

        # 隐藏未使用的子图格
        for r in range(rows):
            for c in range(n_cols_per_row):
                if not axes[r, c].has_data():
                    axes[r, c].axis('off')

        fig.tight_layout()
        save_path_num = os.path.join(root, 'attrition_numeric_distributions.png')
        fig.savefig(save_path_num, dpi=150)
        plt.close(fig)
        print(f'数值类分布图已保存: {save_path_num}')
    else:
        print('未找到数值型特征用于绘图。')

    # ---------------- 类别类分布：每行多张子图（每个特征2图：饼状图+柱状图） ----------------
    if cat_cols:
        # 压缩小占比类别（阈值设为 0.1）
        def _compress_categories(series, min_ratio=0.1):
            vc = series.value_counts(dropna=False)
            total = vc.sum()
            ratios = vc / total
            small = ratios[ratios < min_ratio].index
            series_comp = series.where(~series.isin(small), other='Others')
            counts = series_comp.value_counts(dropna=False)
            return counts

        # 每行只展示一个属性的两张子图（饼图 + 柱状图）
        n_cols_per_row_cat = 2
        feats_per_row_cat = 1  # 每行仅一个属性
        rows_cat = int(np.ceil(len(cat_cols) / feats_per_row_cat))
        # 增大子图尺寸：每行高度 6，宽度 16
        fig_cat, axes_cat = plt.subplots(rows_cat, n_cols_per_row_cat, figsize=(16, 6 * rows_cat))
        axes_cat = np.atleast_2d(axes_cat)

        for idx, col in enumerate(cat_cols):
            r = idx // feats_per_row_cat
            # 当前行的两张子图：左饼图，右柱状图
            ax_pie = axes_cat[r, 0]
            ax_bar = axes_cat[r, 1]

            counts = _compress_categories(df[col], min_ratio=0.1)
            labels = counts.index.tolist()
            sizes = counts.values.tolist()

            # 为该特征构造一致调色板
            local_palette = sns.color_palette('Set2', n_colors=len(labels))

            # 左：饼状图
            wedges, texts, autotexts = ax_pie.pie(
                sizes,
                labels=labels,
                autopct='%1.1f%%',
                colors=local_palette,
                startangle=90,
                counterclock=False
            )
            ax_pie.axis('equal')
            ax_pie.set_title(f'{col} Overall Distribution (Pie, min_ratio=0.1)')

            # 右：柱状图
            sns.barplot(
                x=labels,
                y=sizes,
                palette=local_palette,
                ax=ax_bar
            )
            ax_bar.set_title(f'{col} Overall Distribution (Bar)')
            ax_bar.set_xlabel(col)
            ax_bar.set_ylabel('Count')
            ax_bar.tick_params(axis='x', rotation=30)

        # 隐藏未使用的子图格
        for r in range(rows_cat):
            for c in range(n_cols_per_row_cat):
                if not axes_cat[r, c].has_data():
                    axes_cat[r, c].axis('off')

        fig_cat.tight_layout()
        save_path_cat = os.path.join(root, 'attrition_categorical_distributions.png')
        fig_cat.savefig(save_path_cat, dpi=300)
        plt.close(fig_cat)
        print(f'类别类分布图已保存: {save_path_cat}')
    else:
        print('未找到类别型特征用于绘图。')

    # 保存到根目录
    save_path = os.path.join(root, 'attrition_age_distribution.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'图已保存: {save_path}')

if __name__ == '__main__':
    main()