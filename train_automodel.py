


from logging import config

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision import transforms
import pandas as pd 
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel,Dinov2ImageProcessor
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import DataLoader,Dataset



def pad_with_mean(image, target_size=96):
    """
    Pads the input image to the target size using the mean pixel value.
    Args:
        image (PIL.Image): Input image to be padded.
        target_size (int): Desired size for both width and height after padding.
    Returns:
        PIL.Image: Padded image.
    """
    img_array = np.array(image)
    h,w = img_array.shape[:2]
    if h==target_size and w==target_size:
        return image
    
    if len(img_array.shape)==3:
        mean_values = img_array.mean(axis=(0,1)).astype(np.uint8)
        padded = np.full((target_size,target_size,3),mean_values,dtype=np.uint8)
    else:
        mean_values = img_array.mean().astype(np.uint8)
        padded = np.full((target_size,target_size),mean_values,dtype=np.uint8)
        
    # 居中放置原图
    top = (target_size - h) // 2
    left = (target_size - w) // 2
    padded[top:top+h, left:left+w] = img_array
    
    return Image.fromarray(padded)

class CellDataset(Dataset):
    def __init__(self, csv_files, processor, target_size=96, augment=False):
        """
            Args:
                csv_files (list): List of paths to CSV files containing image paths and labels.
                processor: Hugging Face processor for image preprocessing.
                target_size (int): Desired size for padding images.
                augment (bool): Whether to apply data augmentation.
        """
        
        self.data = []
        self.processor = processor
        self.target_size = target_size
        self.augment = augment
        
        # 数据增强
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
            ])
        else:
            self.transform = None
            
        # 读取所有CSV文件
        for file in csv_files:
            df = pd.read_csv(file)
            for _, row in df.iterrows():
                self.data.append({
                    'image_path': row['image_file_path'],
                    'label': row['cell_type']
                })
        # 创建标签到索引的映射
        self.label_to_idx = {'CD66b': 0, 'CD14': 1, 'CD3': 2}
        self.idx_to_label = {0: 'CD66b', 1: 'CD14', 2: 'CD3'}
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item =self.data[idx]
        image = Image.open(item['image_path']).convert('RGB')
        
        # 均值填充到目标尺寸
        image = pad_with_mean(image, target_size=self.target_size)
        
        # 数据增强
        if self.transform:
            image = self.transform(image)
        
        # 使用huggingface的processor进行预处理, 会自动resize到224x224并归一化
        inputs = self.processor(images=image, return_tensors="pt")
        pixels_values = inputs['pixel_values'].squeeze(0) # 去掉batch维度,因为这里只处理单张图像
        
        label = self.label_to_idx[item['label']]
        
        return pixels_values, label
    
# =======================模型定义=======================
class DINOv3Classifier(nn.Module):
    """DINOv3-based classifier for cell type classification."""
    
    def __init__(self, num_classes=3, model_name='facebook/dinov3-vits16plus-pretrain-lvd1689m',
                 freeze_backbone=True, dropout = 0.3):
        super().__init__()
        print("Loading DINOv3 model:",model_name)
        
        # 加载预训练模型
        self.backbone = AutoModel.from_pretrained(
            model_name,
            device_map="auto", # transformer 底层使用accelerate进行自动设备分配
        )
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone frozen.")
        else:
            print("Backbone fine-tuning.")
            
        # 获取特征维度
        self.feature_dim = self.backbone.config.hidden_size
        print(f"dim of features: {self.feature_dim}")
        
        # 分类头
        self.classifier = nn.Sequential([
            nn.Linear(self.feature_dim,256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,num_classes),
        ])
        
        print(f"分类器:{self.feature_dim} -> 256 --> {num_classes}")
            
    def forward(self, x):
        # 获取dinov3的pooled输出特征
        outputs = self.backbone(pixel_values=x)
        pooled_output = outputs.pooler_output  # (batch_size, feature_dim)
        
        # 分类
        logits = self.classifier(pooled_output)
        return logits
    
    
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    total_loss = 0.0
    predictions = []
    targets = []
    
    for pixel_values, labels in tqdm(dataloader, desc="Training"):
        pixel_values,labels = pixel_values.to(device),labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(pixel_values)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        predictions.extend(torch.argmax(outputs,dim=1).cpu().numpy()) # outputs是logits, 取最大值索引作为预测类别 [B, num_classes]
        
        targets.extend(labels.cpu().numpy())
        
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    
    return avg_loss,accuracy

def evaluate(model, dataloader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for pixel_values, labels in tqdm(dataloader, desc="Evaluating"):
            pixel_values,labels = pixel_values.to(device),labels.to(device)
            
            outputs = model(pixel_values)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            predictions.extend(torch.argmax(outputs,dim=1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
            
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average='weighted')
    report = classification_report(targets, predictions, target_names=['CD66b', 'CD14', 'CD3'])
    
    return avg_loss, accuracy, f1, report

# =======================4折交叉验证=======================
def fold_cross_validation(train_val_csv_files, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    print(f"图像填充策略: 均值填充到{config['target_size']}x{config['target_size']}")
    
    # 初始化huggingface的图像处理器
    print("Loading image processor:",config['model_name'])
   
    # ❌ 错误（会报错）
    # processor = AutoImageProcessor.from_pretrained(config['model_name'])
    # ✅ 正确（使用 DINOv2 的 processor，兼容 DINOv3）
    processor = Dinov2ImageProcessor.from_pretrained(
        "facebook/dinov2-base",  # 或其他 dinov2 模型
        size={"height": 224, "width": 224}
    )
    
    print(f"processor 的默认图像大小: {processor['size']}")
    
    # 存储所有fold的结果
    all_results = []
    fold_models = []
    
    for fold in range(4):
        print("\n"+"="*30)
        print(f"交叉验证 Fold {fold+1}/4")
        print("="*30)
        
        # 创建训练和验证数据集
        val_idx = fold
        train_indices = [i for i in range(4) if i != val_idx]
        
        train_csv = [train_val_csv_files[i] for i in train_indices]
        val_csv = [train_val_csv_files[val_idx]]
        
        # 创建数据集
        train_dataset = CellDataset(train_csv,processor=processor, target_size=config['target_size'], augment=True)
        val_dataset = CellDataset(val_csv,processor=processor,target_size=config['target_size'], augment=False)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=config['num_workers'],pin_memory=True)
        val_loader = DataLoader(val_dataset,batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'],pin_memory=True)

        # 初始化模型
        num_classes = 3
        model = DINOv3Classifier(num_classes=num_classes,
                                 model_name=config['model_name'],
                                 freeze_backbone=config['freeze_backbone'],
                                 dropout=config['dropout'])
        if not torch.cuda.is_available():
            model.to(device)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), # 只优化需要梯度的参数, filter(func, iterable)把iterable中func返回True的元素过滤出来
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=False,
        )
        
        # 训练和验证循环
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(config['epoches']):
            # 训练
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            
            # 验证
            val_loss, val_acc, val_f1, _ = evaluate(model, val_loader, criterion, device)
            
            if (epoch+1)%5==0 or epoch==0:
                print(f"Epoch [{epoch+1}/{config['epoches']}], "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            scheduler.step(val_loss) # 根据验证损失调整训练阶段的学习率
            
            # 保存最佳模型
            if val_acc>best_val_acc:
                best_val_acc = val_acc
                model_path = f'cv_fold_{fold+1}_best_model.pth'
                torch.save(model.state_dict(),model_path)
                patience_counter = 0
            else:
                patience_counter += 1
            
            # 提前停止
            if patience_counter >= config['patience']:
                print(f"Early stopping triggered on epoch {epoch+1}.")
                break
        print(f"Fold {fold+1} best Val Acc: {best_val_acc:.4f}")
        
        # 保存当前fold的结果
        all_results.append({
            'fold': fold+1,
            'val_accuracy': best_val_acc,
            'model_path': model_path
        })
        fold_models.append(model_path)
    
    # 输出所有fold的结果
    print("\n"+"="*70)
    print("Cross-Validation Results:")
    print("="*70)
    
    result_df = pd.DataFrame(all_results)  # 自动加默认rangeindex索引
    print(result_df.to_string(index=False))
    
    mean_acc = result_df['val_accuracy'].mean()
    std_acc = result_df['val_accuracy'].std()
    print(f"\nMean Val Acc: {mean_acc:.4f} ± {std_acc:.4f}")
    
    # 选择最佳模型
    best_fold_idx = result_df['val_accuracy'].idxmax() # 返回最大准确率的行索引
    best_model_path = result_df.loc[best_fold_idx, 'model_path']
    print(f"Best model from Fold {result_df.loc[best_fold_idx, 'fold']} saved at: {best_model_path}, Val Acc: {result_df.loc[best_fold_idx, 'val_accuracy']:.4f}    ")
    
    # 保存交叉验证集结果到CSV
    result_df.to_csv("cross_validation_results.csv", index=False)
    
    return best_model_path, fold_models, result_df

if __name__ == "__main__":
    print("="*70)
    print("DINOv3 Cell Type Classifier Training Script")
    print("="*70)
    
    config = {
        'model_name': 'facebook/dinov3-vits16plus-pretrain-lvd1689m',
        'target_size': 96,  # 图像填充到的目标尺寸
        'batch_size': 32,
        'num_workers': 4,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'epoches': 50,
        'patience': 10,
        'freeze_backbone': True,
        'dropout': 0.3,
    }
    
    # 全部CSV文件路径
    csv_files = ['/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_1.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_2.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_3.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_4.csv',
            '/F00120250015/0721_3classes_dataset_V3/0721_csv_info/0721_V3_fold_5.csv']
    
    train_val_csv_files = csv_files[:4]  # 前4个用于交叉验证训练和验证
    test_csv_file = csv_files[4]        # 第5个用于最终测试集评估
    
    print("Starting 4-Fold Cross-Validation Training...")
    best_model_path, all_models, cv_results = fold_cross_validation(train_val_csv_files, config)
    
        
        
    
 
        
        
        
        
        
        

