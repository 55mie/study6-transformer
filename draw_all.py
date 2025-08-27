import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t
from pathlib import Path

def load_plot_stats(file_paths):
    """读取多个 pkl 文件，返回 list[plot_stat]"""
    stats = []
    for pkl_path in file_paths:
        with open(pkl_path, 'rb') as f:
            stats.append(pickle.load(f))
    return stats

def plot_metrics_multi(
    stats_list,
    labels=None,                       # 每条曲线在图例中的名字
    metric_names=('AUC', 'MCC', 'ACC'),
    conf=0.95,
    fit_degree=2,
    out_png='compare_metrics.png',
    figsize=(10, 12)
):
    n_metrics = len(metric_names)
    fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, sharex=True)
    
    if labels is None:
        labels = [f'Run {i+1}' for i in range(len(stats_list))]
    
    # 颜色循环（可自定义）
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    
    for run_idx, (plot_stat, run_label) in enumerate(zip(stats_list, labels)):
        means = plot_stat[:3]     # len(metric_names) 个 array
        stds  = plot_stat[3:6]
        n_iter = len(means[0])
        x = np.arange(1, n_iter + 1)
        
        alpha = 1 - conf
        t_mult = t.ppf(1 - alpha / 2, df=n_iter - 1)
        color = color_cycle[run_idx % len(color_cycle)]
        
        for m_idx, ax in enumerate(axes):
            m = np.asarray(means[m_idx])
            s = np.asarray(stds[m_idx])
            sem = s / np.sqrt(n_iter)
            half_width = t_mult * sem
            
            # 均值曲线
            ax.plot(x, m, marker='o', color=color, label=run_label)
            # 置信区间带
            ax.fill_between(x, m - half_width, m + half_width,
                            color=color, alpha=0.25)
            # 拟合趋势线
            # coeffs = np.polyfit(x, m, deg=fit_degree)
            # y_fit = np.polyval(coeffs, x)
            # ax.plot(x, y_fit, linestyle='--', linewidth=1.8,
            #         color=color, alpha=0.8)
    
    # 每个子图的通用设置
    for idx, ax in enumerate(axes):
        ax.set_title(metric_names[idx])
        ax.set_xlabel('Window Size')
        ax.set_ylabel(metric_names[idx])
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend()                     # 汇总全部曲线的 label
    
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f'Saved figure to {out_png}')

# ===================== 使用示例 =====================
pkl_files = [
'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/output/mimic_all_24_7_24_0.8_False_False_01Norm/lstm_128_4_4_0.1/cross_entropy_auroc/20250730T165938/24/run_10/plot_stat.pkl',
'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/output/mimic_all_24_7_24_0.8_False_False_01Norm/transformer_128_4_4_0.1/cross_entropy_auroc/20250730T170030/24/run_10/plot_stat.pkl',
'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/output/mimic_all_24_7_24_0.8_False_False_01Norm/GRU-D_128_4_4_0.1/cross_entropy_auroc/20250730T155304/24/run_10/plot_stat.pkl'
    
]


 

stats = load_plot_stats(pkl_files)
labels = ['lstm','transformer', 'GRU-D']  # 例：用文件夹名做图例
plot_metrics_multi(stats, labels, out_png='/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/draw/24_7_24_0.8_False_False_01Norm.png')