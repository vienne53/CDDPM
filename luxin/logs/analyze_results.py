#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CDDPM训练日志可视化分析脚本 - 分别保存图表版本
专门用于分析Google Drive中指定路径下的所有日志文件，每个图表单独保存
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
import seaborn as sns
from datetime import datetime
import os
import glob

# 修复中文字体显示问题
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 设置图表样式
rcParams['figure.figsize'] = (10, 6)
rcParams['font.size'] = 12
sns.set_style("whitegrid")

def find_log_files(log_dir):
    """查找指定目录下的所有日志文件"""
    print(f"正在搜索日志文件目录: {log_dir}")
    
    # 支持多种日志文件格式
    log_patterns = [
        "*.txt",
        "*log*.txt", 
        "*training*.txt",
        "*train*.txt"
    ]
    
    log_files = []
    for pattern in log_patterns:
        files = glob.glob(os.path.join(log_dir, pattern))
        log_files.extend(files)
    
    # 去重并排序
    log_files = list(set(log_files))
    log_files.sort()
    
    print(f"找到 {len(log_files)} 个日志文件:")
    for i, file in enumerate(log_files, 1):
        print(f"  {i}. {os.path.basename(file)}")
    
    return log_files

def parse_log_file(log_file_path):
    """解析训练日志文件"""
    print(f"\n正在解析日志文件: {os.path.basename(log_file_path)}")
    
    # 初始化数据存储
    data = {
        'epoch': [],
        'train_loss': [],
        'train_mse': [],
        'train_ssim': [],
        'train_percep': [],
        'train_psnr': [],
        'val_loss': [],
        'val_mse': [],
        'val_ssim': [],
        'val_percep': [],
        'val_psnr': [],
        'epoch_time': [],
        'total_time': [],
        'best_model_saved': [],
        'file_name': []  # 添加文件名标识
    }
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        # 如果UTF-8失败，尝试其他编码
        try:
            with open(log_file_path, 'r', encoding='gbk') as f:
                content = f.read()
        except:
            with open(log_file_path, 'r', encoding='latin-1') as f:
                content = f.read()
    
    # 提取训练信息
    print("提取训练配置信息...")
    
    # 提取数据集信息
    dataset_match = re.search(r'数据集划分: 训练=(\d+), 验证=(\d+), 测试=(\d+)', content)
    if dataset_match:
        train_samples = int(dataset_match.group(1))
        val_samples = int(dataset_match.group(2))
        test_samples = int(dataset_match.group(3))
        print(f"数据集划分: 训练={train_samples}, 验证={val_samples}, 测试={test_samples}")
    else:
        # 如果没找到，使用默认值
        train_samples = 47
        val_samples = 9
        test_samples = 11
        print(f"使用默认数据集划分: 训练={train_samples}, 验证={val_samples}, 测试={test_samples}")
    
    # 设置batch size和计算每epoch的batch数
    batch_size = 4
    train_batches_per_epoch = train_samples // batch_size
    val_batches_per_epoch = val_samples // batch_size
    print(f"Batch size: {batch_size}")
    print(f"每epoch训练batch数: {train_batches_per_epoch}")
    print(f"每epoch验证batch数: {val_batches_per_epoch}")
    
    # 提取模型参数信息
    params_match = re.search(r'模型参数: 总计 (\d+), 可训练 (\d+)', content)
    if params_match:
        total_params = int(params_match.group(1))
        trainable_params = int(params_match.group(2))
        print(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")
    
    # 提取训练模式
    mode_match = re.search(r'训练模式: (\w+)', content)
    if mode_match:
        train_mode = mode_match.group(1)
        print(f"训练模式: {train_mode}")
    
    # 提取每个epoch的数据
    print("提取训练数据...")
    
    # 匹配epoch结果的正则表达式
    epoch_pattern = r'Epoch (\d+) 结果:\s*Train Loss: ([\d.]+) \(MSE: ([\d.]+), SSIM: ([\d.]+), Percep: ([\d.]+)\)\s*Train PSNR: ([\d.]+)dB\s*Val Loss: ([\d.]+) \(MSE: ([\d.]+), SSIM: ([\d.]+), Percep: ([\d.]+)\)\s*Val PSNR: ([\d.]+)dB\s*Epoch Time: ([\d.]+)s\s*Total Time: ([\d.]+)s'
    
    matches = re.findall(epoch_pattern, content)
    
    file_name = os.path.basename(log_file_path)
    
    for match in matches:
        epoch = int(match[0])
        train_loss = float(match[1])
        train_mse = float(match[2])
        train_ssim = float(match[3])
        train_percep = float(match[4])
        train_psnr = float(match[5])
        val_loss = float(match[6])
        val_mse = float(match[7])
        val_ssim = float(match[8])
        val_percep = float(match[9])
        val_psnr = float(match[10])
        epoch_time = float(match[11])
        total_time = float(match[12])
        
        # 检查是否保存了最佳模型
        best_model_saved = "新的最佳模型保存" in content.split(f"Epoch {epoch} 结果:")[1].split("Epoch")[0] if epoch < 20 else False
        
        # 将train指标除以batch数来获得正确的均值
        train_loss_normalized = train_loss / train_batches_per_epoch
        train_mse_normalized = train_mse / train_batches_per_epoch
        train_ssim_normalized = train_ssim / train_batches_per_epoch
        train_percep_normalized = train_percep / train_batches_per_epoch
        
        data['epoch'].append(epoch)
        data['train_loss'].append(train_loss_normalized)
        data['train_mse'].append(train_mse_normalized)
        data['train_ssim'].append(train_ssim_normalized)
        data['train_percep'].append(train_percep_normalized)
        data['train_psnr'].append(train_psnr)
        data['val_loss'].append(val_loss)
        data['val_mse'].append(val_mse)
        data['val_ssim'].append(val_ssim)
        data['val_percep'].append(val_percep)
        data['val_psnr'].append(val_psnr)
        data['epoch_time'].append(epoch_time)
        data['total_time'].append(total_time)
        data['best_model_saved'].append(best_model_saved)
        data['file_name'].append(file_name)
    
    # 提取最终测试结果
    test_match = re.search(r'Final Test Loss \(Best Model\): ([\d.]+) \(MSE: ([\d.]+), SSIM: ([\d.]+), Percep: ([\d.]+)\)\s*Final Test PSNR: ([\d.]+)dB', content)
    if test_match:
        test_loss = float(test_match.group(1))
        test_mse = float(test_match.group(2))
        test_ssim = float(test_match.group(3))
        test_percep = float(test_match.group(4))
        test_psnr = float(test_match.group(5))
        print(f"最终测试结果: Loss={test_loss:.6f}, MSE={test_mse:.6f}, SSIM={test_ssim:.6f}, Percep={test_percep:.6f}, PSNR={test_psnr:.2f}dB")
    
    print(f"成功提取 {len(data['epoch'])} 个epoch的数据")
    print(f"注意: Train指标已除以每epoch batch数({train_batches_per_epoch})进行归一化")
    return data

def create_separate_visualizations(all_data, output_dir="analysis_results_separate"):
    """创建分别保存的可视化图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 合并所有数据
    combined_data = {
        'epoch': [],
        'train_loss': [],
        'train_mse': [],
        'train_ssim': [],
        'train_percep': [],
        'train_psnr': [],
        'val_loss': [],
        'val_mse': [],
        'val_ssim': [],
        'val_percep': [],
        'val_psnr': [],
        'epoch_time': [],
        'total_time': [],
        'best_model_saved': [],
        'file_name': []
    }
    
    for data in all_data:
        for key in combined_data:
            combined_data[key].extend(data[key])
    
    # 转换为DataFrame
    df = pd.DataFrame(combined_data)
    
    print(f"开始生成单独的可视化图表，保存到: {output_dir}")
    print(f"总数据量: {len(df)} 个epoch，来自 {df['file_name'].nunique()} 个文件")
    
    # 获取唯一的文件名列表
    unique_files = df['file_name'].unique()
    print(f"分析的文件: {list(unique_files)}")
    
    # 为每个文件分配颜色
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_files)))
    file_colors = dict(zip(unique_files, colors))
    
    # 1. 总损失曲线 - 按文件分组
    plt.figure(figsize=(12, 8))
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        color = file_colors[file_name]
        plt.plot(file_data['epoch'], file_data['train_loss'], '-', 
                label=f'{file_name} (Train)', color=color, linewidth=2, marker='o', alpha=0.7)
        plt.plot(file_data['epoch'], file_data['val_loss'], '--', 
                label=f'{file_name} (Val)', color=color, linewidth=2, marker='s', alpha=0.7)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss Value')
    plt.title('Total Loss Trend - All Files')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_total_loss_trend_all.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 总损失曲线(所有文件)已保存")
    
    # 2. MSE损失曲线 - 按文件分组
    plt.figure(figsize=(12, 8))
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        color = file_colors[file_name]
        plt.plot(file_data['epoch'], file_data['train_mse'], '-', 
                label=f'{file_name} (Train)', color=color, linewidth=2, marker='o', alpha=0.7)
        plt.plot(file_data['epoch'], file_data['val_mse'], '--', 
                label=f'{file_name} (Val)', color=color, linewidth=2, marker='s', alpha=0.7)
    
    plt.xlabel('Epoch')
    plt.ylabel('MSE Value')
    plt.title('MSE Loss Trend - All Files')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_mse_loss_trend_all.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ MSE损失曲线(所有文件)已保存")
    
    # 3. PSNR曲线 - 按文件分组
    plt.figure(figsize=(12, 8))
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        color = file_colors[file_name]
        plt.plot(file_data['epoch'], file_data['train_psnr'], '-', 
                label=f'{file_name} (Train)', color=color, linewidth=2, marker='o', alpha=0.7)
        plt.plot(file_data['epoch'], file_data['val_psnr'], '--', 
                label=f'{file_name} (Val)', color=color, linewidth=2, marker='s', alpha=0.7)
    
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.title('PSNR Trend - All Files')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_psnr_trend_all.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ PSNR曲线(所有文件)已保存")
    
    # 4. 文件性能对比图
    plt.figure(figsize=(15, 10))
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 最佳验证损失对比
    best_val_losses = []
    file_names_short = []
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        best_val_loss = file_data['val_loss'].min()
        best_val_losses.append(best_val_loss)
        file_names_short.append(os.path.splitext(file_name)[0][:20])  # 截取前20个字符
    
    axes[0, 0].bar(range(len(best_val_losses)), best_val_losses, color=colors[:len(best_val_losses)])
    axes[0, 0].set_title('Best Validation Loss by File')
    axes[0, 0].set_ylabel('Best Val Loss')
    axes[0, 0].set_xticks(range(len(file_names_short)))
    axes[0, 0].set_xticklabels(file_names_short, rotation=45, ha='right')
    
    # 最佳PSNR对比
    best_psnrs = []
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        best_psnr = file_data['val_psnr'].max()
        best_psnrs.append(best_psnr)
    
    axes[0, 1].bar(range(len(best_psnrs)), best_psnrs, color=colors[:len(best_psnrs)])
    axes[0, 1].set_title('Best PSNR by File')
    axes[0, 1].set_ylabel('Best PSNR (dB)')
    axes[0, 1].set_xticks(range(len(file_names_short)))
    axes[0, 1].set_xticklabels(file_names_short, rotation=45, ha='right')
    
    # 训练轮数对比
    epoch_counts = []
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        epoch_count = len(file_data)
        epoch_counts.append(epoch_count)
    
    axes[1, 0].bar(range(len(epoch_counts)), epoch_counts, color=colors[:len(epoch_counts)])
    axes[1, 0].set_title('Training Epochs by File')
    axes[1, 0].set_ylabel('Number of Epochs')
    axes[1, 0].set_xticks(range(len(file_names_short)))
    axes[1, 0].set_xticklabels(file_names_short, rotation=45, ha='right')
    
    # 平均训练时间对比
    avg_times = []
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        avg_time = file_data['epoch_time'].mean()
        avg_times.append(avg_time)
    
    axes[1, 1].bar(range(len(avg_times)), avg_times, color=colors[:len(avg_times)])
    axes[1, 1].set_title('Average Time per Epoch by File')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].set_xticks(range(len(file_names_short)))
    axes[1, 1].set_xticklabels(file_names_short, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_file_performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 文件性能对比图已保存")
    
    # 5. 创建详细的性能指标表格
    print("\n=== Training Performance Summary ===")
    
    performance_summary = []
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        
        summary = {
            'File Name': file_name,
            'Total Epochs': len(file_data),
            'Best Val Loss': file_data['val_loss'].min(),
            'Best Val Loss Epoch': file_data.loc[file_data['val_loss'].idxmin(), 'epoch'],
            'Best Val PSNR': file_data['val_psnr'].max(),
            'Best Val PSNR Epoch': file_data.loc[file_data['val_psnr'].idxmax(), 'epoch'],
            'Final Train Loss': file_data['train_loss'].iloc[-1],
            'Final Val Loss': file_data['val_loss'].iloc[-1],
            'Average Time per Epoch(s)': file_data['epoch_time'].mean(),
            'Total Training Time(s)': file_data['total_time'].iloc[-1],
            'Best Model Saved Times': file_data['best_model_saved'].sum()
        }
        performance_summary.append(summary)
        
        print(f"\n文件: {file_name}")
        print(f"  训练轮数: {len(file_data)}")
        print(f"  最佳验证损失: {file_data['val_loss'].min():.6f} (Epoch {file_data.loc[file_data['val_loss'].idxmin(), 'epoch']})")
        print(f"  最佳PSNR: {file_data['val_psnr'].max():.2f}dB (Epoch {file_data.loc[file_data['val_psnr'].idxmax(), 'epoch']})")
        print(f"  平均每轮时间: {file_data['epoch_time'].mean():.1f}s")
    
    # 保存性能指标到CSV
    summary_df = pd.DataFrame(performance_summary)
    summary_df.to_csv(os.path.join(output_dir, 'performance_metrics_all_files.csv'), index=False, encoding='utf-8-sig')
    print(f"\nPerformance metrics saved to: {os.path.join(output_dir, 'performance_metrics_all_files.csv')}")
    
    return df

def analyze_training_trends(df):
    """分析训练趋势"""
    print("\n=== Training Trend Analysis ===")
    
    unique_files = df['file_name'].unique()
    
    for file_name in unique_files:
        file_data = df[df['file_name'] == file_name]
        
        print(f"\n文件: {file_name}")
        
        # 计算收敛性指标
        if len(file_data) >= 10:
            early_epochs = file_data.iloc[:5]  # 前5个epoch
            late_epochs = file_data.iloc[-5:]  # 后5个epoch
            
            print(f"  早期训练 (Epoch 1-5):")
            print(f"    平均训练损失: {early_epochs['train_loss'].mean():.6f}")
            print(f"    平均验证损失: {early_epochs['val_loss'].mean():.6f}")
            print(f"    平均PSNR: {early_epochs['val_psnr'].mean():.2f}dB")
            
            print(f"  后期训练 (Epoch {len(file_data)-4}-{len(file_data)}):")
            print(f"    平均训练损失: {late_epochs['train_loss'].mean():.6f}")
            print(f"    平均验证损失: {late_epochs['val_loss'].mean():.6f}")
            print(f"    平均PSNR: {late_epochs['val_psnr'].mean():.2f}dB")
            
            # 计算改善程度
            loss_improvement = (early_epochs['val_loss'].mean() - late_epochs['val_loss'].mean()) / early_epochs['val_loss'].mean() * 100
            psnr_improvement = (late_epochs['val_psnr'].mean() - early_epochs['val_psnr'].mean())
            
            print(f"  改善程度:")
            print(f"    验证损失改善: {loss_improvement:.1f}%")
            print(f"    PSNR改善: {psnr_improvement:.2f}dB")
            
            # 检查过拟合
            train_val_gap = file_data['train_loss'] - file_data['val_loss']
            avg_gap = train_val_gap.mean()
            print(f"  过拟合分析:")
            print(f"    平均训练-验证损失差距: {avg_gap:.6f}")
            if avg_gap > 0.1:
                print("    ⚠️  可能存在过拟合风险")
            else:
                print("    ✅ 训练-验证损失差距合理")
    
    return df

def main():
    """主函数"""
    # Google Drive路径
    log_dir = "/content/drive/MyDrive/colab/cddpm/analyze_results/logs/"
    
    if not os.path.exists(log_dir):
        print(f"Error: Log directory {log_dir} not found")
        print("Please make sure Google Drive is mounted and the path is correct")
        return
    
    # 查找所有日志文件
    log_files = find_log_files(log_dir)
    
    if not log_files:
        print("No log files found in the specified directory")
        return
    
    # 解析所有日志文件
    all_data = []
    for log_file in log_files:
        try:
            data = parse_log_file(log_file)
            if data['epoch']:  # 只添加有数据的文件
                all_data.append(data)
        except Exception as e:
            print(f"Error parsing {log_file}: {e}")
            continue
    
    if not all_data:
        print("Error: No training data extracted from any log files")
        return
    
    # 创建分别保存的可视化
    df = create_separate_visualizations(all_data)
    
    # 分析训练趋势
    trends = analyze_training_trends(df)
    
    print(f"\n=== Analysis Complete ===")
    print(f"All visualization charts saved to analysis_results_separate/ directory")
    print(f"Performance metrics saved to analysis_results_separate/performance_metrics_all_files.csv")
    print(f"\nGenerated files:")
    print("  01_total_loss_trend_all.png")
    print("  02_mse_loss_trend_all.png") 
    print("  03_psnr_trend_all.png")
    print("  04_file_performance_comparison.png")
    print("  performance_metrics_all_files.csv")

if __name__ == "__main__":
    main() 