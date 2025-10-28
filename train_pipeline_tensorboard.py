"""
DINOv3单细胞图像分类 - Pipeline版本 + TensorBoard可视化
使用 transformers 官方 pipeline API + TensorBoard实时监控
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import pipeline, AutoModel
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# TensorBoard导入
from torch.utils.tensorboard import SummaryWriter

# ==================== 图像预处理函数 ====================
def pad_with_mean(image, target_size=96):
    """使用图像均值填充到目标尺寸"""
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    
    if h == target_size and w == target_size:
        return image
    
    if len(img_array.shape) == 3:
        mean_values = img_array.mean(axis=(0, 1)).astype(np.uint8)
        padded = np.full((target_size, target_size, 3), mean_values, dtype=np.uint8)
    else:
        mean_values = img_array.mean().astype(np.uint8)
        padded = np.full((target_size, target_size), mean_values, dtype=np.uint8)
    
    top = (target_size - h) // 2
    left = (target_size - w) // 2
    padded[top:top+h, left:left+w] = img_array
    
    return Image.fromarray(padded)


# ==================== Pipeline包装器 ====================
class DINOv3PipelineProcessor:
    """使用 transformers pipeline 进行特征提取"""
    def __init__(self, model_name="facebook/dinov3-vits16plus-pretrain-lvd1689m"):
        print(f"  初始化 Pipeline: {model_name}")
        
        self.pipe = pipeline(
            "image-feature-extraction",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )
        
        print(f"  ✓ Pipeline创建成功")
        print(f"  ✓ 设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    def __call__(self, image):
        features = self.pipe(image)
        feature_tensor = torch.tensor(features[0][0])
        return feature_tensor


# ==================== 数据集类 ====================
class CellImageDataset(Dataset):
    """单细胞图像数据集 - Pipeline版本"""
    def __init__(self, csv_files, processor, target_size=96, augment=False):
        self.data = []
        self.processor = processor
        self.target_size = target_size
        self.augment = augment
        
        if augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            ])
        else:
            self.aug_transform = None
        
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            for _, row in df.iterrows():
                self.data.append({
                    'image_path': row['image_file_path'],
                    'label': row['cell_type']
                })
        
        self.label_to_idx = {label: idx for idx, label in 
                            enumerate(sorted(set(item['label'] for item in self.data)))}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        print(f"  加载样本数: {len(self.data)}")
        print(f"  类别数量: {len(self.label_to_idx)}")
        print(f"  类别: {list(self.label_to_idx.keys())}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item['image_path']).convert('RGB')
        image = pad_with_mean(image, self.target_size)
        
        if self.aug_transform:
            image = self.aug_transform(image)
        
        features = self.processor(image)
        label = self.label_to_idx[item['label']]
        
        return features, label


# ==================== 分类器模型 ====================
class PipelineClassifier(nn.Module):
    """基于Pipeline特征的分类器"""
    def __init__(self, num_classes, feature_dim=384, dropout=0.3):
        super().__init__()
        
        print(f"  创建分类器")
        print(f"  ✓ 输入特征维度: {feature_dim}")
        print(f"  ✓ 输出类别数: {num_classes}")
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, features):
        logits = self.classifier(features)
        return logits


# ==================== 训练和评估函数（带TensorBoard）====================
def train_epoch(model, dataloader, criterion, optimizer, device, writer, epoch, fold):
    """训练一个epoch - 带TensorBoard记录"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []
    
    # 用于记录每个batch
    batch_losses = []
    
    for batch_idx, (features, labels) in enumerate(tqdm(dataloader, desc="  Training", leave=False)):
        features, labels = features.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        batch_losses.append(loss.item())
        total_loss += loss.item()
        predictions.extend(outputs.argmax(dim=1).cpu().numpy())
        targets.extend(labels.cpu().numpy())
        
        # 记录每个batch的loss（每10个batch记录一次）
        if batch_idx % 10 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar(f'Fold{fold}/Train/Batch_Loss', loss.item(), global_step)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    
    # 记录epoch级别的指标
    writer.add_scalar(f'Fold{fold}/Train/Loss', avg_loss, epoch)
    writer.add_scalar(f'Fold{fold}/Train/Accuracy', accuracy, epoch)
    
    # 记录loss分布
    writer.add_histogram(f'Fold{fold}/Train/Loss_Distribution', np.array(batch_losses), epoch)
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device, writer, epoch, fold, phase='Val'):
    """评估模型 - 带TensorBoard记录"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []
    all_probs = []
    
    with torch.no_grad():
        for features, labels in tqdm(dataloader, desc=f"  {phase}", leave=False):
            features, labels = features.to(device), labels.to(device)
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # 获取概率分布
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            
            total_loss += loss.item()
            predictions.extend(outputs.argmax(dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average='weighted')
    
    # 记录指标
    writer.add_scalar(f'Fold{fold}/{phase}/Loss', avg_loss, epoch)
    writer.add_scalar(f'Fold{fold}/{phase}/Accuracy', accuracy, epoch)
    writer.add_scalar(f'Fold{fold}/{phase}/F1_Score', f1, epoch)
    
    # 记录混淆矩阵（每5个epoch）
    if epoch % 5 == 0 or epoch == 0:
        cm = confusion_matrix(targets, predictions)
        fig = plot_confusion_matrix(cm, epoch, fold, phase)
        writer.add_figure(f'Fold{fold}/{phase}/Confusion_Matrix', fig, epoch)
        plt.close(fig)
    
    # 记录每个类别的精度
    for class_idx in range(len(set(targets))):
        class_mask = np.array(targets) == class_idx
        if class_mask.sum() > 0:
            class_acc = (np.array(predictions)[class_mask] == class_idx).mean()
            writer.add_scalar(f'Fold{fold}/{phase}/Class_{class_idx}_Accuracy', 
                            class_acc, epoch)
    
    return avg_loss, accuracy, f1, predictions, targets


def plot_confusion_matrix(cm, epoch, fold, phase):
    """绘制混淆矩阵"""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix - Fold {fold} {phase} (Epoch {epoch})')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    return fig


# ==================== 4折交叉验证（带TensorBoard）====================
def fold_cross_validation(train_val_csv_files, config):
    """4折交叉验证 - 带TensorBoard可视化"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
    
    # 创建TensorBoard日志目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'runs/dinov3_pipeline_{timestamp}'
    print(f"TensorBoard日志目录: {log_dir}")
    print(f"启动TensorBoard: tensorboard --logdir=runs\n")
    
    # 创建总的writer
    main_writer = SummaryWriter(log_dir)
    
    # 创建pipeline processor
    print("初始化 DINOv3 Pipeline...")
    processor = DINOv3PipelineProcessor(config['model_name'])
    
    all_results = []
    fold_models = []
    
    for fold in range(4):
        print(f"\n{'='*70}")
        print(f"交叉验证 Fold {fold + 1}/4")
        print(f"{'='*70}")
        
        # 为每个fold创建单独的writer
        fold_writer = SummaryWriter(f'{log_dir}/fold_{fold+1}')
        
        val_idx = fold
        train_indices = [i for i in range(4) if i != val_idx]
        
        train_csv = [train_val_csv_files[i] for i in train_indices]
        val_csv = [train_val_csv_files[val_idx]]
        
        print(f"训练集: {[os.path.basename(f) for f in train_csv]}")
        print(f"验证集: {[os.path.basename(f) for f in val_csv]}")
        
        train_dataset = CellImageDataset(train_csv, processor, 
                                        config['target_size'], augment=True)
        val_dataset = CellImageDataset(val_csv, processor, 
                                      config['target_size'], augment=False)
        
        train_loader = DataLoader(train_dataset, 
                                 batch_size=config['batch_size'],
                                 shuffle=True,
                                 num_workers=0,
                                 pin_memory=True if torch.cuda.is_available() else False)
        val_loader = DataLoader(val_dataset,
                               batch_size=config['batch_size'],
                               shuffle=False,
                               num_workers=0,
                               pin_memory=True if torch.cuda.is_available() else False)
        
        num_classes = len(train_dataset.label_to_idx)
        model = PipelineClassifier(
            num_classes, 
            feature_dim=config['feature_dim'],
            dropout=config['dropout']
        ).to(device)
        
        # 记录模型结构
        fold_writer.add_text('Model/Architecture', str(model), 0)
        
        # 记录配置
        config_text = '\n'.join([f'{k}: {v}' for k, v in config.items()])
        fold_writer.add_text('Config', config_text, 0)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(config['epochs']):
            # 训练
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, 
                fold_writer, epoch, fold+1
            )
            
            # 验证
            val_loss, val_acc, val_f1, _, _ = evaluate(
                model, val_loader, criterion, device, 
                fold_writer, epoch, fold+1, phase='Val'
            )
            
            # 记录学习率
            current_lr = optimizer.param_groups[0]['lr']
            fold_writer.add_scalar(f'Fold{fold+1}/Learning_Rate', current_lr, epoch)
            
            # 在main_writer中记录所有fold的平均指标
            main_writer.add_scalar('CrossValidation/Train_Loss', train_loss, 
                                  fold * config['epochs'] + epoch)
            main_writer.add_scalar('CrossValidation/Val_Accuracy', val_acc, 
                                  fold * config['epochs'] + epoch)
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch + 1:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f} LR={current_lr:.6f}")
            
            scheduler.step(val_loss)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = f'cv_fold{fold+1}_best.pth'
                torch.save(model.state_dict(), model_path)
                patience_counter = 0
                
                # 记录最佳模型
                fold_writer.add_scalar(f'Fold{fold+1}/Best_Val_Accuracy', best_val_acc, epoch)
            else:
                patience_counter += 1
            
            if patience_counter >= config['patience']:
                print(f"  早停于epoch {epoch + 1}")
                break
        
        print(f"\n  ✓ Fold {fold+1} 最佳验证准确率: {best_val_acc:.4f}")
        
        all_results.append({
            'fold': fold + 1,
            'val_accuracy': best_val_acc,
            'model_path': model_path
        })
        fold_models.append(model_path)
        
        # 关闭fold writer
        fold_writer.close()
    
    # 汇总结果
    print(f"\n{'='*70}")
    print("4折交叉验证总结")
    print(f"{'='*70}")
    
    results_df = pd.DataFrame(all_results)
    print(results_df.to_string(index=False))
    
    mean_acc = results_df['val_accuracy'].mean()
    std_acc = results_df['val_accuracy'].std()
    print(f"\n平均验证准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    
    # 在TensorBoard中记录总结
    for idx, row in results_df.iterrows():
        main_writer.add_scalar('Summary/Fold_Val_Accuracy', row['val_accuracy'], row['fold'])
    
    main_writer.add_text('Summary/Results', results_df.to_string(index=False), 0)
    main_writer.add_scalar('Summary/Mean_Accuracy', mean_acc, 0)
    main_writer.add_scalar('Summary/Std_Accuracy', std_acc, 0)
    
    best_fold_idx = results_df['val_accuracy'].idxmax()
    best_model_path = results_df.loc[best_fold_idx, 'model_path']
    print(f"最佳Fold: {best_fold_idx + 1}")
    
    results_df.to_csv('cross_validation_results.csv', index=False)
    
    # 关闭main writer
    main_writer.close()
    
    print(f"\n✓ TensorBoard日志已保存到: {log_dir}")
    print(f"✓ 查看可视化: tensorboard --logdir=runs")
    
    return best_model_path, fold_models, results_df, processor


# ==================== 独立测试集评估（带TensorBoard）====================
def evaluate_on_holdout_test(model_path, test_csv_file, config, label_mapping, processor, log_dir):
    """在独立测试集评估 - 带TensorBoard记录"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*70}")
    print("独立测试集评估（CSV 5）")
    print(f"{'='*70}")
    print(f"测试集: {os.path.basename(test_csv_file)}")
    print(f"使用模型: {model_path}\n")
    
    # 创建测试集writer
    test_writer = SummaryWriter(f'{log_dir}/test')
    
    test_dataset = CellImageDataset([test_csv_file], processor, 
                                   config['target_size'], augment=False)
    test_dataset.label_to_idx = label_mapping
    test_dataset.idx_to_label = {v: k for k, v in label_mapping.items()}
    
    test_loader = DataLoader(test_dataset,
                            batch_size=config['batch_size'],
                            shuffle=False,
                            num_workers=0,
                            pin_memory=True if torch.cuda.is_available() else False)
    
    num_classes = len(label_mapping)
    model = PipelineClassifier(
        num_classes, 
        feature_dim=config['feature_dim'],
        dropout=config['dropout']
    ).to(device)
    
    model.load_state_dict(torch.load(model_path))
    
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_f1, test_preds, test_targets = evaluate(
        model, test_loader, criterion, device, test_writer, 0, 'Test', phase='Test'
    )
    
    print(f"\n{'='*70}")
    print("最终测试结果")
    print(f"{'='*70}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    
    # 记录测试结果
    test_writer.add_scalar('Test/Accuracy', test_acc, 0)
    test_writer.add_scalar('Test/F1_Score', test_f1, 0)
    test_writer.add_scalar('Test/Loss', test_loss, 0)
    
    class_names = [test_dataset.idx_to_label[i] for i in range(num_classes)]
    report = classification_report(test_targets, test_preds, target_names=class_names)
    print(f"\n分类报告:")
    print(report)
    
    # 记录分类报告
    test_writer.add_text('Test/Classification_Report', report, 0)
    
    # 绘制和保存混淆矩阵
    cm = confusion_matrix(test_targets, test_preds)
    
    # TensorBoard版本
    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Test Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    test_writer.add_figure('Test/Confusion_Matrix', fig, 0)
    
    # 保存到文件
    plt.tight_layout()
    plt.savefig('confusion_matrix_test_pipeline.png', dpi=300)
    plt.close()
    print(f"\n混淆矩阵已保存: confusion_matrix_test_pipeline.png")
    
    results_df = pd.DataFrame([{
        'test_accuracy': test_acc,
        'test_f1': test_f1,
        'test_loss': test_loss
    }])
    results_df.to_csv('holdout_test_results_pipeline.csv', index=False)
    
    test_writer.close()
    
    return test_acc, test_f1


# ==================== 主函数 ====================
if __name__ == '__main__':
    print("="*70)
    print("DINOv3单细胞图像分类 - Pipeline + TensorBoard版本")
    print("="*70)
    
    config = {
        'model_name': 'facebook/dinov3-vits16plus-pretrain-lvd1689m',
        'feature_dim': 384,
        'target_size': 96,
        'batch_size': 16,
        'epochs': 50,
        'learning_rate': 1e-3,
        'weight_decay': 0.01,
        'dropout': 0.3,
        'patience': 10
    }
    
    # CSV文件路径
    csv_files = [
        '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_1.csv',
        '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_2.csv',
        '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_3.csv',
        '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_4.csv',
        '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_5.csv'
    ]
    
    train_val_csv = csv_files[:4]
    test_csv = csv_files[4]
    
    print(f"\n配置信息:")
    print(f"  模型: {config['model_name']}")
    print(f"  特征维度: {config['feature_dim']}")
    print(f"  填充尺寸: {config['target_size']}×{config['target_size']}")
    print(f"  批次大小: {config['batch_size']}")
    print(f"  学习率: {config['learning_rate']}")
    
    # 阶段1: 4折交叉验证
    print(f"\n{'#'*70}")
    print("阶段1: 4折交叉验证（CSV 1-4）")
    print(f"{'#'*70}")
    
    best_model_path, all_models, cv_results, processor = fold_cross_validation(
        train_val_csv, config
    )
    
    # 获取日志目录
    log_dirs = [d for d in os.listdir('runs') if d.startswith('dinov3_pipeline_')]
    log_dir = f'runs/{sorted(log_dirs)[-1]}' if log_dirs else 'runs/dinov3_pipeline'
    
    temp_dataset = CellImageDataset(train_val_csv, processor, config['target_size'])
    label_mapping = temp_dataset.label_to_idx
    
    # 阶段2: 独立测试集评估
    print(f"\n{'#'*70}")
    print("阶段2: 独立测试集评估（CSV 5）")
    print(f"{'#'*70}")
    
    test_acc, test_f1 = evaluate_on_holdout_test(
        best_model_path, test_csv, config, label_mapping, processor, log_dir
    )
    
    # 最终总结
    print(f"\n{'='*70}")
    print("训练完成！")
    print(f"{'='*70}")
    print(f"交叉验证平均准确率: {cv_results['val_accuracy'].mean():.4f} ± {cv_results['val_accuracy'].std():.4f}")
    print(f"独立测试集准确率: {test_acc:.4f}")
    print(f"独立测试集F1分数: {test_f1:.4f}")
    print(f"\n✓ 所有结果已保存")
    print(f"✓ TensorBoard日志: {log_dir}")