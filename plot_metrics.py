import os
import re
import scipy.io as sio
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def create_plots_dir():
    plots_dir = '/home/nam666/SaliencyMamba/plots'
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    return plots_dir

def plot_loss_curve(log_path, save_dir):
    epochs = []
    train_losses = []
    valid_losses = []
    
    with open(log_path, 'r') as f:
        for line in f:
            m = re.search(r"Epoch:\s*(\d+)\s*\|.*?Train loss\s*(-?[\d.]+)\s*\|\s*Valid loss\s*(-?[\d.]+)", line)
            if m:
                epochs.append(int(m.group(1)))
                train_losses.append(float(m.group(2)))
                valid_losses.append(float(m.group(3)))
                
    if not epochs:
        print("Không tìm thấy dữ liệu Epoch trong log.")
        return

    plt.figure(figsize=(12, 5))
    plt.plot(epochs, train_losses, label='Train Loss', linewidth=2, color='#2196F3')
    plt.plot(epochs, valid_losses, label='Valid Loss', linewidth=2, color='#FF5722')
    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('Loss (BCE)', fontsize=13)
    plt.title('Training and Validation Loss Curve', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    # Chỉ hiển thị mỗi 5 epoch để trục X không bị rối
    tick_step = max(1, len(epochs) // 10)
    plt.xticks(epochs[::tick_step])
    
    save_path = os.path.join(save_dir, 'loss_curve.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Loss tại: {save_path}")

def plot_validation_metrics_curve(log_path, save_dir):
    epochs = []
    cc_scores = []
    sim_scores = []
    kld_scores = []
    
    current_cc = None
    current_sim = None
    current_kld = None
    
    with open(log_path, 'r') as f:
        for line in f:
            # Match validation metrics
            m_val = re.search(r"Validating Iter \d+ Loss (-?[\d.]+) \|\| CC (-?[\d.]+)\s+SIM (-?[\d.]+)\s+KLD (-?[\d.]+)", line)
            if m_val:
                current_cc = float(m_val.group(2))
                current_sim = float(m_val.group(3))
                current_kld = float(m_val.group(4))
            
            # Match Epoch summary line (e.g. "Epoch: 01 | ... | Train loss ...")
            m_epoch = re.search(r"Epoch:\s*(\d+)\s*\|.*?Train loss", line)
            if m_epoch:
                if current_cc is not None:
                    epochs.append(int(m_epoch.group(1)))
                    cc_scores.append(current_cc)
                    sim_scores.append(current_sim)
                    kld_scores.append(current_kld)
                    # Reset so we don't carry over wrongly if next epoch fails validation
                    current_cc = None
                    current_sim = None
                    current_kld = None

    if not epochs:
        print("Không tìm thấy dữ liệu Validation Metrics qua các Epoch trong log.")
        return

    # Plot CC and SIM together (since both are higher is better and range 0-1)
    plt.figure(figsize=(12, 5))
    plt.plot(epochs, cc_scores, label='CC', linewidth=2, color='#1565C0')
    plt.plot(epochs, sim_scores, label='SIM', linewidth=2, color='#2E7D32')
    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('Score', fontsize=13)
    plt.title('Validation CC and SIM Curve', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    tick_step = max(1, len(epochs) // 10)
    plt.xticks(epochs[::tick_step])
    
    save_path_cc_sim = os.path.join(save_dir, 'val_metrics_cc_sim.png')
    plt.tight_layout()
    plt.savefig(save_path_cc_sim, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ CC & SIM tại: {save_path_cc_sim}")

    # Plot KLD separately (since lower is better and scale could be different)
    plt.figure(figsize=(12, 5))
    plt.plot(epochs, kld_scores, label='KLD', linewidth=2, color='#C62828')
    plt.xlabel('Epoch', fontsize=13)
    plt.ylabel('KLD Score', fontsize=13)
    plt.title('Validation KLD Curve', fontsize=15, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    tick_step = max(1, len(epochs) // 10)
    plt.xticks(epochs[::tick_step])
    
    save_path_kld = os.path.join(save_dir, 'val_metrics_kld.png')
    plt.tight_layout()
    plt.savefig(save_path_kld, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ KLD tại: {save_path_kld}")


def plot_metrics_boxplot(mat_path, save_dir):
    try:
        mat = sio.loadmat(mat_path)
    except FileNotFoundError:
        print(f"Không tìm thấy file: {mat_path}")
        return

    # Trích xuất dữ liệu, loại bỏ các mảng rỗng nếu có
    scores = {
        "AUC-Borji": mat.get("auc_b_scores", [[]]).squeeze(),
        "AUC-Judd":  mat.get("auc_j_scores", [[]]).squeeze(),
        "NSS":       mat.get("NSS_scores", [[]]).squeeze(),
        "CC":        mat.get("CC_scores", [[]]).squeeze(),
        "SIM":       mat.get("Sim_scores", [[]]).squeeze(),
        "KLD":       mat.get("KLD_scores", [[]]).squeeze()
    }
    
    # KLD thường thấp hơn nên vẽ riêng kẻo lệch trục (skewed plot)
    metrics_high = {k: v for k, v in scores.items() if k not in ["NSS", "KLD"]}
    metrics_nss = {"NSS": scores["NSS"]}
    metrics_kld = {"KLD": scores["KLD"]}
    
    # 1. Boxplot cho các chỉ số có khoảng giá trị [0, 1] (AUC, CC, SIM)
    df_high = pd.DataFrame(metrics_high)
    plt.figure(figsize=(10, 6))
    sns.violinplot(data=df_high, palette="Set2", inner="quartile")
    plt.title('Phân bố các chỉ số Saliency (AUC, CC, SIM)', fontsize=14)
    plt.ylabel('Điểm số', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    save_path_high = os.path.join(save_dir, 'metrics_violin_0_1.png')
    plt.tight_layout()
    plt.savefig(save_path_high, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Violin (0-1) tại: {save_path_high}")

    # 2. Jointplot / Scatter + KDE cho NSS và KLD (Chuẩn báo cáo khoa học)
    # Vì NSS và KLD có số lượng điểm bằng nhau, ta ghép vào DataFrame
    min_len = min(len(metrics_nss["NSS"]), len(metrics_kld["KLD"]))
    if min_len > 0:
        df_nss_kld = pd.DataFrame({
            'NSS': metrics_nss["NSS"][:min_len], 
            'KLD': metrics_kld["KLD"][:min_len]
        })
        
        # Vẽ Jointplot: ở giữa là Scatter + Contour mật độ, xung quanh là phân bố KDE
        plt.figure(figsize=(8, 8))
        g = sns.jointplot(
            data=df_nss_kld, 
            x='NSS', 
            y='KLD', 
            kind='kde', # Vẽ đường viền tỉ trọng (contour)
            fill=True, 
            cmap='mako', # Màu xanh/tím đậm chất science
            thresh=0.05, 
            color='#253494'
        )
        # Điểm xuyết thêm các chấm mờ bên dưới lớp mật độ
        g.plot_joint(sns.scatterplot, s=10, alpha=0.3, color='black', linewidth=0, zorder=1)
        
        # Căn chỉnh lại nhãn và tiêu đề
        g.set_axis_labels('NSS Score (Higher is better)', 'KLD Score (Lower is better)', fontsize=12)
        g.ax_joint.grid(True, linestyle='--', alpha=0.3)
        g.fig.suptitle('Mối tương quan và Phân bố của NSS và KLD', y=1.03, fontsize=14, fontweight='bold')
        
        save_path_nss_kld = os.path.join(save_dir, 'metrics_jointplot_nss_kld.png')
        plt.savefig(save_path_nss_kld, dpi=300, bbox_inches='tight')
        plt.close('all')
        print(f"Đã lưu biểu đồ Jointplot (NSS, KLD) tại: {save_path_nss_kld}")
    
def plot_correlation(mat_path, save_dir):
    try:
        mat = sio.loadmat(mat_path)
    except FileNotFoundError:
        return
        
    cc = mat.get("CC_scores", [[]]).squeeze()
    sim = mat.get("Sim_scores", [[]]).squeeze()
    
    if len(cc) == 0 or len(sim) == 0:
        return
        
    plt.figure(figsize=(8, 6))
    plt.hexbin(cc, sim, gridsize=30, cmap='Blues', bins='log')
    plt.colorbar(label='log10(count)')
    plt.xlabel('CC (Correlation Coefficient)', fontsize=12)
    plt.ylabel('SIM (Similarity)', fontsize=12)
    plt.title('Tương quan giữa CC và SIM (Hexbin density)', fontsize=14)
    
    save_path = os.path.join(save_dir, 'correlation_cc_sim.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Tương quan tại: {save_path}")

def plot_summary_bar(mat_path, save_dir):
    """Biểu đồ cột tổng hợp Mean ± Std cho tất cả 6 chỉ số (chuẩn bài báo khoa học)"""
    try:
        mat = sio.loadmat(mat_path)
    except FileNotFoundError:
        print(f"Không tìm thấy file: {mat_path}")
        return

    metric_names = ['AUC-Borji', 'AUC-Judd', 'NSS', 'CC', 'SIM', 'KLD']
    metric_keys  = ['auc_b_scores', 'auc_j_scores', 'NSS_scores', 'CC_scores', 'Sim_scores', 'KLD_scores']
    
    means = []
    stds = []
    for key in metric_keys:
        arr = np.array(mat.get(key, [[]])).squeeze()
        means.append(arr.mean())
        stds.append(arr.std())
    
    # --- Nhóm 1: Các chỉ số trong khoảng [0, 1] (AUC-B, AUC-J, CC, SIM) ---
    idx_01 = [0, 1, 3, 4]  # AUC-B, AUC-J, CC, SIM
    names_01 = [metric_names[i] for i in idx_01]
    means_01 = [means[i] for i in idx_01]
    stds_01  = [stds[i] for i in idx_01]
    
    colors_01 = ['#1976D2', '#42A5F5', '#43A047', '#66BB6A']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names_01, means_01, yerr=stds_01, capsize=6, 
                  color=colors_01, edgecolor='black', linewidth=0.8, alpha=0.9)
    
    # Ghi giá trị trên đầu mỗi cột
    for bar, m, s in zip(bars, means_01, stds_01):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.01,
                f'{m:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Score (Higher is Better ↑)', fontsize=13)
    ax.set_title('Evaluation Metrics Summary (Range 0-1)', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    save_path = os.path.join(save_dir, 'summary_bar_0_1.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Summary Bar (0-1) tại: {save_path}")
    
    # --- Nhóm 2: NSS (riêng, vì scale khác) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1 = axes[0]
    bars_nss = ax1.bar(['NSS'], [means[2]], yerr=[stds[2]], capsize=10,
                      color='#FF8F00', edgecolor='black', linewidth=0.8, width=0.4)
    ax1.set_ylabel('NSS Score (Higher is Better ↑)', fontsize=12)
    ax1.set_title('NSS Metrics', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.3)
    ax1.set_ylim(0, max(8, means[2] + stds[2] + 1))
    
    # --- Nhóm 2.5: KLD (riêng, lower is better) ---
    ax2 = axes[1]
    bars_kld = ax2.bar(['KLD'], [means[5]], yerr=[stds[5]], capsize=10,
                      color='#E53935', edgecolor='black', linewidth=0.8, width=0.4)
             
    ax2.set_ylabel('KLD Score (Lower is Better ↓)', fontsize=12)
    ax2.set_title('KLD Metrics', fontsize=14, fontweight='bold', pad=15)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.3)
    ax2.set_ylim(0, max(0.5, means[5] + stds[5] + 0.1))
    
    # Xóa viền trên và phải cho đẹp
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    save_path2 = os.path.join(save_dir, 'summary_bar_nss_kld.png')
    plt.tight_layout()
    plt.savefig(save_path2, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Summary Bar (NSS, KLD) tại: {save_path2}")
    
    # In bảng tổng hợp ra console
    print("\n" + "="*60)
    print(f"{'Metric':<12} {'Mean':>10} {'Std':>10}")
    print("-"*60)
    for name, m, s in zip(metric_names, means, stds):
        print(f"{name:<12} {m:>10.4f} {s:>10.4f}")
    print("="*60 + "\n")


def plot_individual_histograms(mat_path, save_dir):
    """Biểu đồ Histogram + KDE cho từng chỉ số riêng lẻ (2x3 grid)"""
    try:
        mat = sio.loadmat(mat_path)
    except FileNotFoundError:
        print(f"Không tìm thấy file: {mat_path}")
        return

    metric_info = [
        ('AUC-Borji', 'auc_b_scores', '#1565C0', '↑'),
        ('AUC-Judd',  'auc_j_scores', '#42A5F5', '↑'),
        ('NSS',       'NSS_scores',   '#FF8F00', '↑'),
        ('CC',        'CC_scores',    '#2E7D32', '↑'),
        ('SIM',       'Sim_scores',   '#66BB6A', '↑'),
        ('KLD',       'KLD_scores',   '#C62828', '↓'),
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, (name, key, color, arrow) in enumerate(metric_info):
        ax = axes[idx]
        arr = np.array(mat.get(key, [[]])).squeeze()
        
        if len(arr) == 0:
            ax.set_title(f'{name} (Không có dữ liệu)', fontsize=12)
            continue
        
        # Vẽ histogram + KDE
        sns.histplot(arr, kde=True, ax=ax, color=color, alpha=0.7, 
                     edgecolor='white', linewidth=0.5, bins=40)
        
        # Vẽ đường trung bình
        mean_val = arr.mean()
        ax.axvline(mean_val, color='black', linestyle='--', linewidth=2, 
                   label=f'Mean = {mean_val:.4f}')
        
        ax.set_title(f'{name} {arrow}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Score', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, axis='y', linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.suptitle('Distribution of Saliency Metrics on Test Set', 
                 fontsize=17, fontweight='bold', y=1.02)
    
    save_path = os.path.join(save_dir, 'metrics_histograms_all.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Đã lưu biểu đồ Histogram tất cả chỉ số tại: {save_path}")


if __name__ == "__main__":
    base_ckpt = "/home/nam666/SaliencyMamba/ckpts/DrFixD_rainy/salmm_v2_20260606-01:56:17"
    log_path = os.path.join(base_ckpt, "train_log_salmm_v2.txt")
    mat_path = os.path.join(base_ckpt, "outputMat", "metrics.mat")
    
    plots_dir = create_plots_dir()
    
    print("="*60)
    print("  ĐANG TẠO CÁC BIỂU ĐỒ CHO BÁO CÁO")
    print("="*60 + "\n")
    
    # 1. Biểu đồ từ Training Log
    print("[1/6] Vẽ Loss Curve...")
    plot_loss_curve(log_path, plots_dir)
    
    print("[2/6] Vẽ Validation Metrics Curve...")
    plot_validation_metrics_curve(log_path, plots_dir)
    
    # 2. Biểu đồ từ metrics.mat (MATLAB evaluation)
    print("[3/6] Vẽ Violin Plot...")
    plot_metrics_boxplot(mat_path, plots_dir)
    
    print("[4/6] Vẽ Hexbin Correlation...")
    plot_correlation(mat_path, plots_dir)
    
    # 3. Biểu đồ MỚI bổ sung
    print("[5/6] Vẽ Summary Bar Chart (Mean ± Std)...")
    plot_summary_bar(mat_path, plots_dir)
    
    print("[6/6] Vẽ Histogram phân bố từng chỉ số...")
    plot_individual_histograms(mat_path, plots_dir)
    
    print("\n" + "="*60)
    print(f"  HOÀN TẤT! Tất cả biểu đồ đã lưu tại: {plots_dir}")
    print("="*60)
