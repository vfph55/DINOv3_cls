"""
DINOv3单细胞图像分类 - Pipeline版本
使用 transformers 官方 pipeline API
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
    """
    使用 transformers pipeline 进行特征提取
    这个包装器让 pipeline 能像普通 processor 一样使用
    """
    def __init__(self, model_name="facebook/dinov3-vits16plus-pretrain-lvd1689m"):
        print(f"  初始化 Pipeline: {model_name}")
        
        # 创建特征提取pipeline
        self.pipe = pipeline(
            "image-feature-extraction",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1  # 0=GPU, -1=CPU
        )
        
        print(f"  ✓ Pipeline创建成功")
        print(f"  ✓ 设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    def __call__(self, image):
        """
        处理单张图像
        Args:
            image: PIL Image
        Returns:
            tensor: 特征向量 [feature_dim]
        """
        # pipeline 处理
        # 返回格式: [[[features]]]
        features = self.pipe(image)
        
        # 提取特征并转为tensor
        # features[0][0] 是特征列表
        feature_tensor = torch.tensor(features[0][0])
        
        return feature_tensor


# ==================== 数据集类 ====================
class CellImageDataset(Dataset):
    """
    单细胞图像数据集 - Pipeline版本
    """
    def __init__(self, csv_files, processor, target_size=96, augment=False):
        self.data = []
        self.processor = processor  # DINOv3PipelineProcessor
        self.target_size = target_size
        self.augment = augment
        
        # 数据增强
        if augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            ])
        else:
            self.aug_transform = None
        
        # 读取CSV
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            for _, row in df.iterrows():
                self.data.append({
                    'image_path': row['image_file_path'],
                    'label': row['cell_type']
                })
        
        # 创建标签映射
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
        
        # 读取图像
        image = Image.open(item['image_path']).convert('RGB')
        
        # 均值填充到目标尺寸
        image = pad_with_mean(image, self.target_size)
        
        # 数据增强（仅训练集）
        if self.aug_transform:
            image = self.aug_transform(image)
        
        # 使用 pipeline 提取特征
        # 注意：这里直接返回特征向量，不是像素值
        features = self.processor(image)
        
        label = self.label_to_idx[item['label']]
        
        return features, label


# ==================== 简化的分类器模型 ====================
class PipelineClassifier(nn.Module):
    """
    基于Pipeline特征的分类器
    注意：使用pipeline时，DINOv3的特征提取在Dataset中完成
    这里只需要一个分类头
    """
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
        """
        Args:
            features: [batch_size, feature_dim] - 已提取的特征
        Returns:
            logits: [batch_size, num_classes]
        """
        logits = self.classifier(features)
        return logits


# ==================== 训练和评估函数 ====================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []
    
    for features, labels in tqdm(dataloader, desc="  Training", leave=False):
        features, labels = features.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        predictions.extend(outputs.argmax(dim=1).cpu().numpy())
        targets.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for features, labels in tqdm(dataloader, desc="  Evaluating", leave=False):
            features, labels = features.to(device), labels.to(device)
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            predictions.extend(outputs.argmax(dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average='weighted')
    
    return avg_loss, accuracy, f1, predictions, targets


# ==================== 4折交叉验证 ====================
def fold_cross_validation(train_val_csv_files, config):
    """4折交叉验证"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
    
    # 创建 pipeline processor
    print("初始化 DINOv3 Pipeline...")
    processor = DINOv3PipelineProcessor(config['model_name'])
    
    all_results = []
    fold_models = []
    
    for fold in range(4):
        print(f"\n{'='*70}")
        print(f"交叉验证 Fold {fold + 1}/4")
        print(f"{'='*70}")
        
        val_idx = fold
        train_indices = [i for i in range(4) if i != val_idx]
        
        train_csv = [train_val_csv_files[i] for i in train_indices]
        val_csv = [train_val_csv_files[val_idx]]
        
        print(f"训练集: {[os.path.basename(f) for f in train_csv]}")
        print(f"验证集: {[os.path.basename(f) for f in val_csv]}")
        
        # 创建数据集
        # 注意：augment在pipeline之前应用
        train_dataset = CellImageDataset(train_csv, processor, 
                                        config['target_size'], augment=True)
        val_dataset = CellImageDataset(val_csv, processor, 
                                      config['target_size'], augment=False)
        
        # 创建数据加载器
        # 注意：使用pipeline时，batch_size可以小一些，因为特征提取在dataset中完成
        train_loader = DataLoader(train_dataset, 
                                 batch_size=config['batch_size'],
                                 shuffle=True,
                                 num_workers=0,  # pipeline不支持多进程
                                 pin_memory=True if torch.cuda.is_available() else False)
        val_loader = DataLoader(val_dataset,
                               batch_size=config['batch_size'],
                               shuffle=False,
                               num_workers=0,  # pipeline不支持多进程
                               pin_memory=True if torch.cuda.is_available() else False)
        
        # 初始化分类器模型
        num_classes = len(train_dataset.label_to_idx)
        model = PipelineClassifier(
            num_classes, 
            feature_dim=config['feature_dim'],
            dropout=config['dropout']
        ).to(device)
        
        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # 训练循环
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(config['epochs']):
            train_loss, train_acc = train_epoch(model, train_loader, 
                                               criterion, optimizer, device)
            
            val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, 
                                                       criterion, device)
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch + 1:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f}")
            
            scheduler.step(val_loss)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = f'cv_fold{fold+1}_best.pth'
                torch.save(model.state_dict(), model_path)
                patience_counter = 0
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
    
    # 汇总结果
    print(f"\n{'='*70}")
    print("4折交叉验证总结")
    print(f"{'='*70}")
    
    results_df = pd.DataFrame(all_results)
    print(results_df.to_string(index=False))
    
    mean_acc = results_df['val_accuracy'].mean()
    std_acc = results_df['val_accuracy'].std()
    print(f"\n平均验证准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    
    best_fold_idx = results_df['val_accuracy'].idxmax()
    best_model_path = results_df.loc[best_fold_idx, 'model_path']
    print(f"最佳Fold: {best_fold_idx + 1}")
    
    results_df.to_csv('cross_validation_results.csv', index=False)
    
    return best_model_path, fold_models, results_df, processor


# ==================== 独立测试集评估 ====================
def evaluate_on_holdout_test(model_path, test_csv_file, config, label_mapping, processor):
    """在独立测试集评估"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*70}")
    print("独立测试集评估（CSV 5）")
    print(f"{'='*70}")
    print(f"测试集: {os.path.basename(test_csv_file)}")
    print(f"使用模型: {model_path}\n")
    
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
        model, test_loader, criterion, device
    )
    
    print(f"\n{'='*70}")
    print("最终测试结果")
    print(f"{'='*70}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    
    class_names = [test_dataset.idx_to_label[i] for i in range(num_classes)]
    print(f"\n分类报告:")
    print(classification_report(test_targets, test_preds, target_names=class_names))
    
    cm = confusion_matrix(test_targets, test_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Test Set (Pipeline)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix_test_pipeline.png', dpi=300)
    print(f"\n混淆矩阵已保存: confusion_matrix_test_pipeline.png")
    
    results_df = pd.DataFrame([{
        'test_accuracy': test_acc,
        'test_f1': test_f1,
        'test_loss': test_loss
    }])
    results_df.to_csv('holdout_test_results_pipeline.csv', index=False)
    
    return test_acc, test_f1


# ==================== 主函数 ====================
if __name__ == '__main__':
    print("="*70)
    print("DINOv3单细胞图像分类 - 只训练分类头版本")
    print("="*70)
    
    # DINOv3 ViT-S/16+ 的特征维度是 384
    config = {
        'model_name': 'facebook/dinov3-vits16plus-pretrain-lvd1689m',
        'feature_dim': 384,         # DINOv3-ViT-S的特征维度
        'target_size': 96,          # 均值填充目标尺寸
        'batch_size': 16,           # Pipeline版本建议使用较小的batch size
        'epochs': 50,
        'learning_rate': 1e-3,      # 只训练分类头，可以用更大的学习率
        'weight_decay': 0.01,
        'dropout': 0.3,
        'patience': 10
    }
    
    # CSV文件路径 - 请修改为您的实际路径
    # 全部CSV文件路径
    csv_files = ['/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_1.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_2.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_3.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_4.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_5.csv']
    
    train_val_csv = csv_files[:4]  # CSV 1-4 用于交叉验证
    test_csv = csv_files[4]         # CSV 5 用于最终测试
    
    print(f"\n配置信息:")
    print(f"  模型: {config['model_name']}")
    print(f"  特征维度: {config['feature_dim']}")
    print(f"  填充尺寸: {config['target_size']}×{config['target_size']}")
    print(f"  批次大小: {config['batch_size']}")
    print(f"  学习率: {config['learning_rate']}")
    print(f"  训练方式: 冻结backbone，只训练分类头")
    
    # 阶段1: 4折交叉验证
    print(f"\n{'#'*70}")
    print("阶段1: 4折交叉验证（CSV 1-4）")
    print(f"{'#'*70}")
    
    best_model_path, all_models, cv_results, processor = fold_cross_validation(
        train_val_csv, config
    )
    
    # 获取标签映射
    temp_dataset = CellImageDataset(train_val_csv, processor, config['target_size'])
    label_mapping = temp_dataset.label_to_idx
    
    # 阶段2: 独立测试集评估
    print(f"\n{'#'*70}")
    print("阶段2: 独立测试集评估（CSV 5）")
    print(f"{'#'*70}")
    
    test_acc, test_f1 = evaluate_on_holdout_test(
        best_model_path, test_csv, config, label_mapping, processor
    )
    
    # 最终总结
    print(f"\n{'='*70}")
    print("训练完成")
    print(f"{'='*70}")
    print(f"交叉验证平均准确率: {cv_results['val_accuracy'].mean():.4f} ± {cv_results['val_accuracy'].std():.4f}")
    print(f"独立测试集准确率: {test_acc:.4f}")
    print(f"独立测试集F1分数: {test_f1:.4f}")
    print("\n所有结果已保存到当前目录。")
