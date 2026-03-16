import os
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math

# 请在这里填写你的训练集和验证集样本数
train_samples = 0.7  # 例如 1000
val_samples = 0.15    # 例如 200
batch_size = 4
train_batch_num = math.ceil(train_samples / batch_size)
val_batch_num = math.ceil(val_samples / batch_size)

# 日志文件路径
log_file = 'd:/2025gra/luxin/logs/cddpm_training_log_20250618_180229.txt'
output_dir = 'd:/2025gra/luxin/logs/analysis_results'
os.makedirs(output_dir, exist_ok=True)

# 读取日志内容
with open(log_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 解析表格数据
pattern = re.compile(r'^(\d+)\s*\|\s*([\d.]+) \(([\d.]+)/([\d.]+)/([\d.]+)\) \| ([\d.]+) \(([\d.]+)/([\d.]+)/([\d.]+)\) \| N/A\s*\| N/A\s*\| ([\deE.-]+) \| N/A')

# 新增PSNR正则
psnr_pattern = re.compile(r'^(\d+)\s*\|.*\|.*\|.*\|\s*([\d.]+)/([\d.]+)/N/A\s*\|.*')

data = {
    'epoch': [],
    'train_loss': [], 'train_mse': [], 'train_ssim': [], 'train_percep': [],
    'val_loss': [], 'val_mse': [], 'val_ssim': [], 'val_percep': [],
    'lr': []
}

test_metrics = None
# 查找最后一行Test
for line in reversed(lines):
    if line.strip().startswith('Test'):
        # Test  | N/A         | N/A         | 0.123456 (0.012345/0.567890/0.000000) | N/A        | N/A        | N/A
        test_match = re.search(r'Test\s*\|.*\|.*\|\s*([\d.]+) \(([\d.]+)/([\d.]+)/([\d.]+)\) \|.*\|.*\|.*', line)
        if test_match:
            test_loss = float(test_match.group(1))
            test_mse = float(test_match.group(2))
            test_ssim = float(test_match.group(3))
            test_percep = float(test_match.group(4))
            test_metrics = {
                'test_loss': test_loss,
                'test_mse': test_mse,
                'test_ssim': test_ssim,
                'test_percep': test_percep
            }
        break

for idx, line in enumerate(lines):
    m = pattern.match(line)
    if m:
        data['epoch'].append(int(m.group(1)))
        data['train_loss'].append(float(m.group(2)))
        data['train_mse'].append(float(m.group(3)))
        data['train_ssim'].append(float(m.group(4)))
        data['train_percep'].append(float(m.group(5)))
        data['val_loss'].append(float(m.group(6)))
        data['val_mse'].append(float(m.group(7)))
        data['val_ssim'].append(float(m.group(8)))
        data['val_percep'].append(float(m.group(9)))
        data['lr'].append(float(m.group(10)))
        # 解析PSNR
        if idx+1 < len(lines):
            psnr_line = lines[idx+1]
            psnr_match = re.search(r'\|\s*Weights:', psnr_line)
            if not psnr_match:
                psnr_m = re.search(r'\|\s*([\d.]+)/([\d.]+)/N/A', psnr_line)
                if psnr_m:
                    if 'train_psnr' not in data:
                        data['train_psnr'] = []
                        data['val_psnr'] = []
                    data['train_psnr'].append(float(psnr_m.group(1)))
                    data['val_psnr'].append(float(psnr_m.group(2)))
                else:
                    if 'train_psnr' not in data:
                        data['train_psnr'] = []
                        data['val_psnr'] = []
                    data['train_psnr'].append(None)
                    data['val_psnr'].append(None)
            else:
                if 'train_psnr' not in data:
                    data['train_psnr'] = []
                    data['val_psnr'] = []
                data['train_psnr'].append(None)
                data['val_psnr'].append(None)

if not data['epoch']:
    print('未能解析到任何 epoch 数据，请检查日志格式！')
    exit(1)

# 转为 DataFrame
log_df = pd.DataFrame(data)

# 先做平均
log_df['train_loss'] = log_df['train_loss'] / train_batch_num
log_df['val_loss'] = log_df['val_loss'] / val_batch_num
log_df['train_mse'] = log_df['train_mse'] / train_batch_num
log_df['val_mse'] = log_df['val_mse'] / val_batch_num
log_df['train_ssim'] = log_df['train_ssim'] / train_batch_num
log_df['val_ssim'] = log_df['val_ssim'] / val_batch_num
log_df['train_percep'] = log_df['train_percep'] / train_batch_num
log_df['val_percep'] = log_df['val_percep'] / val_batch_num

# 归一化函数
def minmax_norm(series):
    if series.max() == series.min():
        return series - series.min()
    return (series - series.min()) / (series.max() - series.min())

# 归一化
log_df['train_loss_norm'] = minmax_norm(log_df['train_loss'])
log_df['val_loss_norm'] = minmax_norm(log_df['val_loss'])
log_df['train_mse_norm'] = minmax_norm(log_df['train_mse'])
log_df['val_mse_norm'] = minmax_norm(log_df['val_mse'])
log_df['train_ssim_norm'] = minmax_norm(log_df['train_ssim'])
log_df['val_ssim_norm'] = minmax_norm(log_df['val_ssim'])
log_df['train_percep_norm'] = minmax_norm(log_df['train_percep'])
log_df['val_percep_norm'] = minmax_norm(log_df['val_percep'])

# 总损失对比
graphs = [
    ('total_loss_normalized_curve.png', 'train_loss_norm', 'val_loss_norm', 'Total Loss Curve', 'Normalized Total Loss'),
    ('mse_normalized_curve.png', 'train_mse_norm', 'val_mse_norm', 'MSE Curve', 'Normalized MSE'),
    ('ssim_normalized_curve.png', 'train_ssim_norm', 'val_ssim_norm', 'SSIM Curve', 'Normalized SSIM'),
    ('percep_normalized_curve.png', 'train_percep_norm', 'val_percep_norm', 'Perceptual Loss Curve', 'Normalized Perceptual Loss'),
]

for fname, train_col, val_col, title, ylabel in graphs:
    plt.figure(figsize=(10,6))
    plt.plot(log_df['epoch'], log_df[train_col], label='Train', marker='o')
    plt.plot(log_df['epoch'], log_df[val_col], label='Val', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, fname), dpi=300)
    plt.close()

# 单独输出test指标
if test_metrics:
    print('Test指标:')
    for k, v in test_metrics.items():
        print(f'{k}: {v}')

print(f'可视化已完成，图片保存在 {output_dir} 文件夹下。') 