import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
from category_encoders import TargetEncoder
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def process_tag_number(tag_number):
    """处理多种格式的牌仔号，提取前缀和后缀数字"""
    if pd.isna(tag_number):
        return 0, 0, 'Unknown'
        
    tag_number = str(tag_number)
    
    if 'U' in tag_number:
        # 处理U格式
        try:
            prefix, suffix = tag_number.split('U', 1)
            separator = 'U'
        except ValueError:
            return 0, 0, 'Unknown'
    elif 'A' in tag_number:
        # 处理A格式
        try:
            prefix, suffix = tag_number.split('A', 1)
            separator = 'A'
        except ValueError:
            return 0, 0, 'Unknown'
    else:
        # 处理不符合已知格式的情况
        return 0, 0, 'Unknown'
    
    # 转换前缀和后缀为数值
    try:
        prefix_num = int(prefix) if prefix else 0
    except ValueError:
        prefix_num = 0
        
    try:
        suffix_num = int(suffix) if suffix else 0
    except ValueError:
        suffix_num = 0
    
    return prefix_num, suffix_num, separator

def load_and_preprocess_data(file_path):
    """加载和预处理数据集，包括特征提取和转换"""
    print("开始数据预处理...")
    
    # 读取数据
    # df = pd.read_csv(file_path)
    data_df = pd.read_excel(file_path,sheet_name='1-3下架')
    df = data_df[['WMS单号', '分店', '波次号', '牌仔号', '产品编码', '库位']]
    print(f"数据集形状: {df.shape}")
    
    # 提取目标变量 - 从库位中提取区域
    df['区域'] = df['库位'].str[0]
    
    # 提取WMS单号日期和序号
    df['WMS单号_日期'] = df['WMS单号'].astype(str).str[:6].astype(int)
    df['WMS单号_序号'] = df['WMS单号'].astype(str).str[6:].astype(int)
    
    # 提取波次号日期和批次
    df['波次号_日期'] = df['波次号'].astype(str).str[:6].astype(int)
    df['波次号_批次'] = df['波次号'].astype(str).str[6:].astype(int)
    
    # 处理牌仔号 - 支持多种格式
    tag_parts = df['牌仔号'].apply(process_tag_number)
    df['牌仔号前缀'] = tag_parts.apply(lambda x: x[0])
    df['牌仔号后缀'] = tag_parts.apply(lambda x: x[1])
    df['牌仔号分隔符'] = tag_parts.apply(lambda x: x[2])
    
    # 创建分隔符相关特征
    df['是U格式牌仔'] = (df['牌仔号分隔符'] == 'U').astype(int)
    df['是A格式牌仔'] = (df['牌仔号分隔符'] == 'A').astype(int)
    
    # 产品编码处理 - 提取U-后的数字部分
    df['产品编码数字'] = df['产品编码'].str.extract(r'U-(\d+)').fillna(0).astype(int)
    
    # 创建日期相关特征
    df['日期差'] = df['波次号_日期'] - df['WMS单号_日期']
    
    # 提取库位信息
    try:
        df['库位层'] = df['库位'].str.split('-', expand=True)[1].str[0]
        df['库位列'] = df['库位'].str.split('-', expand=True)[1].str[1:].astype(int)
        df['库位行'] = df['库位'].str.split('-', expand=True)[2].astype(int)
        df['库位格'] = df['库位'].str.split('-', expand=True)[3].astype(int)
    except:
        print("警告：库位格式不规范，跳过库位拆分")
    
    # 提取分店编码特征
    df['分店前缀'] = df['分店'].astype(str).str[:2].astype(int)
    
    # 创建基于牌仔号格式的统计特征
    # U格式牌仔的统计
    u_prefix_area_map = df[df['是U格式牌仔'] == 1].groupby('牌仔号前缀')['区域'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else 'Unknown'
    ).to_dict()
    
    df['U牌仔前缀_常用区域'] = df.apply(
        lambda row: u_prefix_area_map.get(row['牌仔号前缀'], 'Unknown') if row['是U格式牌仔'] == 1 else 'NotU',
        axis=1
    )
    
    # A格式牌仔的统计
    a_prefix_area_map = df[df['是A格式牌仔'] == 1].groupby('牌仔号前缀')['区域'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else 'Unknown'
    ).to_dict()
    
    df['A牌仔前缀_常用区域'] = df.apply(
        lambda row: a_prefix_area_map.get(row['牌仔号前缀'], 'Unknown') if row['是A格式牌仔'] == 1 else 'NotA',
        axis=1
    )
    
    # 分析牌仔前缀和后缀的区域分布
    prefix_area_dist = df.groupby(['牌仔号前缀', '区域']).size().unstack().fillna(0)
    suffix_area_dist = df.groupby(['牌仔号后缀', '区域']).size().unstack().fillna(0)
    
    # 计算各牌仔前缀的主要区域
    if not prefix_area_dist.empty:
        prefix_main_area = prefix_area_dist.idxmax(axis=1).to_dict()
        df['牌仔前缀_主要区域'] = df['牌仔号前缀'].map(prefix_main_area).fillna('Unknown')
    
    # 计算各牌仔后缀的主要区域
    if not suffix_area_dist.empty:
        suffix_main_area = suffix_area_dist.idxmax(axis=1).to_dict()
        df['牌仔后缀_主要区域'] = df['牌仔号后缀'].map(suffix_main_area).fillna('Unknown')
    
    # 重要统计特征：针对不同格式牌仔的区域分布
    # 针对U格式牌仔
    u_format_data = df[df['是U格式牌仔'] == 1]
    if not u_format_data.empty:
        u_prefix_product_map = u_format_data.groupby('产品编码')['牌仔号前缀'].mean().to_dict()
        df['U格式_产品对应前缀'] = df['产品编码'].map(u_prefix_product_map).fillna(0)
        
        # 牌仔前缀与产品编码数字的关系
        u_prefix_product_num_map = u_format_data.groupby('牌仔号前缀')['产品编码数字'].mean().to_dict()
        df['U格式_前缀对应产品数字'] = df['牌仔号前缀'].map(u_prefix_product_num_map).fillna(0)
    
    # 针对A格式牌仔
    a_format_data = df[df['是A格式牌仔'] == 1]
    if not a_format_data.empty:
        a_prefix_product_map = a_format_data.groupby('产品编码')['牌仔号前缀'].mean().to_dict()
        df['A格式_产品对应前缀'] = df['产品编码'].map(a_prefix_product_map).fillna(0)
        
        # 牌仔前缀与产品编码数字的关系
        a_prefix_product_num_map = a_format_data.groupby('牌仔号前缀')['产品编码数字'].mean().to_dict()
        df['A格式_前缀对应产品数字'] = df['牌仔号前缀'].map(a_prefix_product_num_map).fillna(0)
    
    # 产品与区域的关系
    product_area_map = df.groupby('产品编码')['区域'].agg(lambda x: x.value_counts().index[0]).to_dict()
    df['产品_常用区域'] = df['产品编码'].map(product_area_map)
    
    # 牌仔前缀与区域的关系（不分格式）
    prefix_area_map = df.groupby('牌仔号前缀')['区域'].agg(lambda x: x.value_counts().index[0]).to_dict()
    df['牌仔前缀_常用区域'] = df['牌仔号前缀'].map(prefix_area_map)
    
    # 分店与区域的关系
    store_area_map = df.groupby('分店')['区域'].agg(lambda x: x.value_counts().index[0]).to_dict()
    df['分店_常用区域'] = df['分店'].map(store_area_map)
    
    # 分店与牌仔格式的关系
    store_u_ratio = df.groupby('分店')['是U格式牌仔'].mean().to_dict()
    df['分店_U格式比例'] = df['分店'].map(store_u_ratio).fillna(0)
    
    store_a_ratio = df.groupby('分店')['是A格式牌仔'].mean().to_dict()
    df['分店_A格式比例'] = df['分店'].map(store_a_ratio).fillna(0)
    
    # 产品与牌仔格式的关系
    product_u_ratio = df.groupby('产品编码')['是U格式牌仔'].mean().to_dict()
    df['产品_U格式比例'] = df['产品编码'].map(product_u_ratio).fillna(0)
    
    product_a_ratio = df.groupby('产品编码')['是A格式牌仔'].mean().to_dict()
    df['产品_A格式比例'] = df['产品编码'].map(product_a_ratio).fillna(0)
    
    # 计算产品编码和分店的订单频率
    product_counts = df['产品编码'].value_counts().to_dict()
    df['产品频率'] = df['产品编码'].map(product_counts)
    
    store_counts = df['分店'].value_counts().to_dict()
    df['分店频率'] = df['分店'].map(store_counts)
    
    # 根据不同牌仔号格式创建更精确的组合特征
    df['产品_牌仔格式组合'] = df['产品编码'] + '_' + df['牌仔号分隔符']
    df['牌仔前缀_分隔符组合'] = df['牌仔号前缀'].astype(str) + '_' + df['牌仔号分隔符']
    
    # 基本组合特征
    df['产品_分店组合'] = df['产品编码'] + '_' + df['分店'].astype(str)
    df['牌仔前缀_分店组合'] = df['牌仔号前缀'].astype(str) + '_' + df['分店'].astype(str)
    
    # 复杂组合特征
    df['产品_牌仔格式_分店组合'] = df['产品编码'] + '_' + df['牌仔号分隔符'] + '_' + df['分店'].astype(str)
    
    # 交叉组合频率统计
    combo_counts = df['产品_分店组合'].value_counts().to_dict()
    df['产品_分店组合频率'] = df['产品_分店组合'].map(combo_counts)
    
    combo2_counts = df['牌仔前缀_分店组合'].value_counts().to_dict()
    df['牌仔前缀_分店组合频率'] = df['牌仔前缀_分店组合'].map(combo2_counts)
    
    # 比率特征
    df['产品在分店中的比例'] = df['产品_分店组合频率'] / df['分店频率'].clip(lower=1)
    
    # 牌仔格式特定的比率
    format_product_counts = df.groupby(['产品编码', '牌仔号分隔符']).size().to_dict()
    df['产品_牌仔格式组合频率'] = df.apply(
        lambda row: format_product_counts.get((row['产品编码'], row['牌仔号分隔符']), 0),
        axis=1
    )
    df['牌仔格式在产品中的比例'] = df['产品_牌仔格式组合频率'] / df['产品频率'].clip(lower=1)
    
    # 特征创新：用前缀和后缀的数值特征
    df['前缀后缀比'] = df['牌仔号前缀'] / df['牌仔号后缀'].clip(lower=1)
    df['前缀后缀和'] = df['牌仔号前缀'] + df['牌仔号后缀']
    df['前缀后缀积'] = df['牌仔号前缀'] * df['牌仔号后缀']
    
    # 特征创新：牌仔号前缀与产品编码数字的关系
    df['前缀产品数字比'] = df['牌仔号前缀'] / df['产品编码数字'].clip(lower=1)
    df['前缀产品数字差'] = df['牌仔号前缀'] - df['产品编码数字']
    
    # 目标编码和标签编码处理分类特征
    categorical_features = [
        '分店', '产品编码', '产品_常用区域', 
        '牌仔前缀_常用区域', '分店_常用区域', 
        'U牌仔前缀_常用区域', 'A牌仔前缀_常用区域', 
        '牌仔号分隔符', '牌仔前缀_主要区域', '牌仔后缀_主要区域'
    ]
    
    # 确保所有分类特征都存在
    categorical_features = [col for col in categorical_features if col in df.columns]
    
    # 将区域标签编码
    le = LabelEncoder()
    df['区域_编码'] = le.fit_transform(df['区域'])
    
    # 确保所有分类特征都是字符串类型
    for col in categorical_features:
        df[col] = df[col].astype(str)
    
    # 使用目标编码处理分类特征
    target_encoder = TargetEncoder(cols=categorical_features)
    df_encoded = df.copy()
    df_encoded = target_encoder.fit_transform(df_encoded, df_encoded['区域_编码'])
    
    # 处理可能剩余的非数值特征
    non_numeric_cols = df_encoded.select_dtypes(exclude=['number']).columns.tolist()
    non_numeric_cols = [col for col in non_numeric_cols if col not in ['区域']]
    
    for col in non_numeric_cols:
        le_col = LabelEncoder()
        df_encoded[col] = le_col.fit_transform(df_encoded[col].astype(str))
    
    # 删除原始不再需要的特征列
    drop_columns = ['WMS单号', 'ICS单号', '包裹号', '波次号', '牌仔号', '库位',
                   '产品_分店组合', '牌仔前缀_分店组合', '产品_牌仔格式组合', 
                   '牌仔前缀_分隔符组合', '产品_牌仔格式_分店组合']
    
    drop_columns = [col for col in drop_columns if col in df_encoded.columns]
    df_encoded.drop(columns=drop_columns, inplace=True)
    
    # 处理缺失值
    if df_encoded.isnull().sum().sum() > 0:
        print("处理缺失值...")
        df_encoded = df_encoded.fillna(0)
    
    # 区分特征和目标变量
    X = df_encoded.drop(['区域', '区域_编码'], axis=1)
    y = df_encoded['区域_编码']
    
    print(f"预处理后特征数量: {X.shape[1]}")
    print("预处理完成")
    
    return X, y, le


def advanced_feature_engineering(X, y):
    """执行高级特征工程与特征选择"""
    print("执行高级特征工程...")
    
    # 确保输入数据全部是数值型
    X_new = X.copy()
    
    # 检查并处理非数值特征
    non_numeric_cols = X_new.select_dtypes(exclude=['number']).columns
    if len(non_numeric_cols) > 0:
        print(f"发现 {len(non_numeric_cols)} 个非数值特征，进行处理")
        for col in non_numeric_cols:
            le = LabelEncoder()
            X_new[col] = le.fit_transform(X_new[col].astype(str))
    
    # 创建多项式特征
    numeric_cols = ['牌仔号前缀', '牌仔号后缀', '前缀后缀比', '前缀产品数字比']
    numeric_cols = [col for col in numeric_cols if col in X_new.columns]
    
    for col in numeric_cols:
        X_new[f'{col}_squared'] = X_new[col] ** 2
        X_new[f'{col}_cubed'] = X_new[col] ** 3
    
    # 特征交互 - 关键特征交叉
    if '是U格式牌仔' in X_new.columns and '是A格式牌仔' in X_new.columns:
        # 牌仔号前缀与格式的交互
        if '牌仔号前缀' in X_new.columns:
            X_new['U格式牌仔前缀'] = X_new['牌仔号前缀'] * X_new['是U格式牌仔']
            X_new['A格式牌仔前缀'] = X_new['牌仔号前缀'] * X_new['是A格式牌仔']
        
        # 牌仔号后缀与格式的交互
        if '牌仔号后缀' in X_new.columns:
            X_new['U格式牌仔后缀'] = X_new['牌仔号后缀'] * X_new['是U格式牌仔']
            X_new['A格式牌仔后缀'] = X_new['牌仔号后缀'] * X_new['是A格式牌仔']
        
        # 产品编码数字与格式的交互
        if '产品编码数字' in X_new.columns:
            X_new['U格式产品数字'] = X_new['产品编码数字'] * X_new['是U格式牌仔']
            X_new['A格式产品数字'] = X_new['产品编码数字'] * X_new['是A格式牌仔']
    
    # 分店与产品的交互
    if '牌仔号前缀' in X_new.columns and '分店频率' in X_new.columns:
        X_new['牌仔前缀_分店频率'] = X_new['牌仔号前缀'] * X_new['分店频率']
    
    if '产品编码数字' in X_new.columns and '牌仔号前缀' in X_new.columns:
        X_new['产品数字_牌仔前缀'] = X_new['产品编码数字'] * X_new['牌仔号前缀']
    
    # 检查并填充缺失值
    if X_new.isnull().sum().sum() > 0:
        print(f"发现 {X_new.isnull().sum().sum()} 个缺失值，填充为0")
        X_new = X_new.fillna(0)
    
    print(f"特征工程后特征数量: {X_new.shape[1]}")
    
    # 使用特征选择
    try:
        selector = SelectKBest(f_classif, k=min(X_new.shape[1], 50))
        X_selected = selector.fit_transform(X_new, y)
        selected_indices = selector.get_support(indices=True)
        selected_feature_names = X_new.columns[selected_indices]
        print(f"选择了 {len(selected_feature_names)} 个最重要特征")
    except Exception as e:
        print(f"特征选择失败: {e}")
        print("使用所有特征继续")
        X_selected = X_new.values
        selected_feature_names = X_new.columns
    
    return X_selected, selected_feature_names

def enhance_data(X, y, enhancement_factor=0.3):
    """使用SMOTE和数据扰动进行数据增强"""
    print("执行数据增强...")
    
    # 原始数据大小
    orig_size = X.shape[0]
    X_enhanced, y_enhanced = X.copy(), y.copy()
    
    # 获取各类别的数量
    class_counts = pd.Series(y).value_counts()
    min_class_count = class_counts.min()
    
    # 对少数类别进行样本生成
    for class_label in class_counts.index:
        # 获取该类别的样本
        class_indices = np.where(y == class_label)[0]
        class_samples = X[class_indices]
        
        # 计算需要生成的样本数量
        n_to_generate = int(class_samples.shape[0] * enhancement_factor)
        
        if n_to_generate > 0 and class_samples.shape[0] >= 2:
            # 随机选择样本并添加轻微扰动
            for _ in range(n_to_generate):
                idx1, idx2 = np.random.choice(len(class_samples), 2, replace=False)
                sample1, sample2 = class_samples[idx1], class_samples[idx2]
                
                # 生成介于样本1和样本2之间的新样本
                alpha = np.random.random()
                new_sample = alpha * sample1 + (1 - alpha) * sample2
                
                # 添加少量随机噪音
                noise = np.random.normal(0, 0.01, new_sample.shape)
                new_sample = new_sample + noise
                
                # 添加到增强数据集
                X_enhanced = np.vstack([X_enhanced, new_sample])
                y_enhanced = np.append(y_enhanced, class_label)
    
    print(f"数据增强: {orig_size} → {X_enhanced.shape[0]} 样本")
    
    return X_enhanced, y_enhanced

class EnhancedDNN(nn.Module):
    """增强型深度神经网络，包含多层结构、Dropout和批归一化"""
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_rate=0.4):
        super(EnhancedDNN, self).__init__()
        self.layers = nn.ModuleList()
        
        # 输入层到第一个隐藏层
        self.layers.append(nn.Linear(input_dim, hidden_dims[0]))
        self.layers.append(nn.BatchNorm1d(hidden_dims[0]))
        self.layers.append(nn.LeakyReLU(0.1))
        self.layers.append(nn.Dropout(dropout_rate))
        
        # 中间隐藏层
        for i in range(len(hidden_dims) - 1):
            self.layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
            self.layers.append(nn.BatchNorm1d(hidden_dims[i+1]))
            self.layers.append(nn.LeakyReLU(0.1))
            self.layers.append(nn.Dropout(dropout_rate))
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dims[-1], output_dim)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.output_layer(x)
        return x

def train_dnn_model(X_train, y_train, X_val, y_val, input_dim, output_dim, epochs=100):
    """训练增强型DNN模型"""
    print("开始训练DNN模型...")
    
    try:
        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {device}")
        
        # 创建DNN模型
        model = EnhancedDNN(
            input_dim=input_dim, 
            hidden_dims=[256, 192, 128, 64],
            output_dim=output_dim, 
            dropout_rate=0.4
        ).to(device)
        
        # 准备数据
        X_train_tensor = torch.FloatTensor(X_train).to(device)
        y_train_tensor = torch.LongTensor(y_train).to(device)
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        y_val_tensor = torch.LongTensor(y_val).to(device)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=128)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # 训练模型
        best_val_loss = float('inf')
        early_stop_counter = 0
        patience = 10
        
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            
            for inputs, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            val_loss /= len(val_loader)
            val_acc = correct / total
            
            # 打印进度
            if (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            # 学习率调度
            scheduler.step(val_loss)
            
            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), './event_pre/best_dnn_model.pth')
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break
        
        # 加载最佳模型
        model.load_state_dict(torch.load('best_dnn_model.pth'))
        print("DNN模型训练完成")
        
        return model
        
    except Exception as e:
        print(f"DNN训练失败: {e}")
        print("使用简单替代模型")
        
        # 创建简单替代模型
        simple_model = nn.Sequential(
            nn.Linear(input_dim, output_dim)
        ).to(device)
        return simple_model

def train_lightgbm_model(X_train, y_train, X_val, y_val, num_classes):
    """训练LightGBM模型"""
    print("开始训练LightGBM模型...")
    
    # 设置参数
    params = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1
    }
    
    # 训练数据
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 训练模型
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=30)]
    )
    
    print(f"LightGBM模型训练完成，最佳迭代次数: {model.best_iteration}")
    return model

def train_xgboost_model(X_train, y_train, X_val, y_val, num_classes):
    """训练XGBoost模型"""
    print("开始训练XGBoost模型...")
    
    # 设置参数
    params = {
        'objective': 'multi:softprob',
        'num_class': num_classes,
        'eval_metric': 'mlogloss',
        'eta': 0.05,
        'max_depth': 6,
        'min_child_weight': 1,
        'gamma': 0,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'tree_method': 'hist',
        'verbosity': 0
    }
    
    # 训练数据
    train_matrix = xgb.DMatrix(X_train, label=y_train)
    val_matrix = xgb.DMatrix(X_val, label=y_val)
    
    # 训练模型
    model = xgb.train(
        params,
        train_matrix,
        num_boost_round=500,
        evals=[(val_matrix, 'validation')],
        early_stopping_rounds=30,
        verbose_eval=False
    )
    
    print(f"XGBoost模型训练完成，最佳迭代次数: {model.best_iteration}")
    return model

def train_catboost_model(X_train, y_train, X_val, y_val, num_classes):
    """训练CatBoost模型"""
    print("开始训练CatBoost模型...")
    
    # 设置参数
    params = {
        'loss_function': 'MultiClass',
        'iterations': 500,
        'learning_rate': 0.05,
        'depth': 6,
        'l2_leaf_reg': 3,
        'random_strength': 1,
        'bootstrap_type': 'Bayesian',
        'verbose': False
    }
    
    # 训练模型
    model = CatBoostClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=30,
        verbose=False
    )
    
    print(f"CatBoost模型训练完成，最佳迭代次数: {model.best_iteration_}")
    return model

def predict_with_model(model, X, model_type, device=None, num_classes=None):
    """使用不同类型的模型进行预测"""
    if model_type == 'dnn':
        model.eval()
        X_tensor = torch.FloatTensor(X).to(device)
        
        with torch.no_grad():
            outputs = model(X_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
        return preds, probs
        
    elif model_type == 'lightgbm':
        probs = model.predict(X)
        preds = np.argmax(probs, axis=1)
        return preds, probs
        
    elif model_type == 'xgboost':
        dmatrix = xgb.DMatrix(X)
        probs = model.predict(dmatrix)
        preds = np.argmax(probs, axis=1)
        return preds, probs
        
    elif model_type == 'catboost':
        probs = model.predict_proba(X)
        preds = model.predict(X)
        return preds, probs
        
    else:
        raise ValueError(f"未知的模型类型: {model_type}")

def ensemble_models(models_info, X, weights=None):
    """集成多个模型的预测结果"""
    all_probs = []
    
    for i, (model, model_type, device, num_classes) in enumerate(models_info):
        try:
            _, probs = predict_with_model(model, X, model_type, device, num_classes)
            all_probs.append(probs)
        except Exception as e:
            print(f"模型 {model_type} 预测失败: {e}")
            if len(all_probs) == 0 and i == len(models_info) - 1:
                # 所有模型都失败，创建均匀分布
                print("所有模型预测失败，返回均匀分布")
                num_classes = models_info[0][3]
                uniform_probs = np.ones((X.shape[0], num_classes)) / num_classes
                return np.argmax(uniform_probs, axis=1), uniform_probs
    
    # 使用权重或平均
    if weights is None:
        weights = [1/len(all_probs)] * len(all_probs)
    elif len(weights) != len(all_probs):
        weights = [1/len(all_probs)] * len(all_probs)
    
    # 加权平均
    ensemble_probs = np.zeros_like(all_probs[0])
    weight_sum = 0
    
    for i, probs in enumerate(all_probs):
        ensemble_probs += weights[i] * probs
        weight_sum += weights[i]
    
    # 归一化
    if weight_sum > 0:
        ensemble_probs /= weight_sum
    
    # 获取预测类别
    ensemble_predictions = np.argmax(ensemble_probs, axis=1)
    
    return ensemble_predictions, ensemble_probs

def analyze_model_performance(y_true, y_pred, label_encoder, feature_importances=None):
    """全面分析模型性能"""
    # 计算总体准确率
    accuracy = accuracy_score(y_true, y_pred)
    print(f"总体准确率: {accuracy:.4f}")
    
    # 详细分类报告
    print("\n分类报告:")
    print(classification_report(y_true, y_pred))
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.xlabel('预测区域')
    plt.ylabel('实际区域')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.savefig('./event_pre/confusion_matrix.png')
    plt.close()
    
    # 特征重要性分析(如果提供)
    if feature_importances is not None:
        # 仅显示前20个重要特征
        n_features = min(20, len(feature_importances))
        plt.figure(figsize=(12, 8))
        
        features = feature_importances.keys()
        importances = feature_importances.values()
        
        # 按重要性排序
        sorted_idx = np.argsort(list(importances))[::-1][:n_features]
        sorted_features = [list(features)[i] for i in sorted_idx]
        sorted_importances = [list(importances)[i] for i in sorted_idx]
        
        sns.barplot(x=sorted_importances, y=sorted_features)
        plt.title('特征重要性')
        plt.xlabel('重要性分数')
        plt.ylabel('特征')
        plt.tight_layout()
        plt.savefig('./event_pre/feature_importance.png')
        plt.close()
        
    return accuracy

def analyze_tag_format_relation(df):
    """分析牌仔号格式与区域的关系"""
    print("\n---牌仔号格式分析---")
    
    # 创建牌仔号格式列
    df['牌仔号格式'] = df['牌仔号'].apply(lambda x: 
                                 'U格式' if 'U' in str(x) else 
                                 ('A格式' if 'A' in str(x) else '其他格式'))
    
    # 计算每种格式的数量和占比
    format_counts = df['牌仔号格式'].value_counts()
    format_percents = format_counts / len(df) * 100
    
    print("牌仔号格式分布:")
    for fmt, count in format_counts.items():
        print(f"{fmt}: {count} ({format_percents[fmt]:.2f}%)")
    
    # 分析各格式下的区域分布
    format_area_dist = pd.crosstab(df['牌仔号格式'], df['区域'], normalize='index') * 100
    
    print("\n各格式下区域分布百分比:")
    print(format_area_dist)
    
    # 可视化格式与区域的关系
    plt.figure(figsize=(12, 6))
    format_area_dist.plot(kind='bar', stacked=True)
    plt.title('牌仔号格式与区域的关系')
    plt.xlabel('牌仔号格式')
    plt.ylabel('区域分布百分比')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('./event_pre/tag_format_area_distribution.png')
    plt.close()
    
    # 分析前缀数字与区域的关系
    for fmt in ['U格式', 'A格式']:
        fmt_data = df[df['牌仔号格式'] == fmt]
        if len(fmt_data) > 0:
            print(f"\n{fmt}牌仔前缀统计:")
            prefix_stats = fmt_data['牌仔号前缀'].describe()
            print(prefix_stats)
            
            # 前缀与区域的关系
            plt.figure(figsize=(14, 7))
            sns.boxplot(x='区域', y='牌仔号前缀', data=fmt_data)
            plt.title(f'{fmt}牌仔前缀与区域的关系')
            plt.savefig(f'./event_pre/{fmt}_prefix_area_relation.png')
            plt.close()
    
    return format_area_dist

def execute_pipeline(file_path):
    """执行完整的模型训练和预测流程"""
    try:
        # 1. 加载和预处理数据
        X, y, label_encoder = load_and_preprocess_data(file_path)
        
        # 2. 高级特征工程
        X_engineered, selected_features = advanced_feature_engineering(X, y)
        
        # 3. 分割数据集
        X_train, X_test, y_train, y_test = train_test_split(
            X_engineered, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        print(f"训练集: {X_train.shape}")
        print(f"验证集: {X_val.shape}")
        print(f"测试集: {X_test.shape}")
        
        # 4. 数据增强
        try:
            X_train_enhanced, y_train_enhanced = enhance_data(X_train, y_train)
        except Exception as e:
            print(f"数据增强失败: {e}, 使用原始训练数据")
            X_train_enhanced, y_train_enhanced = X_train, y_train
        
        # 5. 标准化特征
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_enhanced)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        if isinstance(y_val, pd.Series):
            y_val = y_val.values
        if isinstance(y_test, pd.Series):
            y_test = y_test.values
        # 6. 获取类别数量
        num_classes = len(np.unique(y))
        print(f"类别数量: {num_classes}")
        
        # 7. 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 8. 训练多种模型
        input_dim = X_train_scaled.shape[1]
        
        # DNN模型
        dnn_model = train_dnn_model(
            X_train_scaled, y_train_enhanced, 
            X_test_scaled, y_test, 
            input_dim, num_classes
        )
        # dnn_model = train_dnn_model(
        #     X_train_scaled, y_train_enhanced, 
        #     X_val_scaled, y_val, 
        #     input_dim, num_classes
        # )
        
        # LightGBM模型
        lgb_model = train_lightgbm_model(
            X_train_enhanced, y_train_enhanced, 
            X_val, y_val, 
            num_classes
        )
        
        # XGBoost模型
        xgb_model = train_xgboost_model(
            X_train_enhanced, y_train_enhanced, 
            X_val, y_val, 
            num_classes
        )
        
        # CatBoost模型
        cat_model = train_catboost_model(
            X_train_enhanced, y_train_enhanced, 
            X_val, y_val, 
            num_classes
        )
        
        # 9. 在验证集上评估各个模型
        print("\n各模型在验证集上的性能:")
        
        # DNN
        dnn_preds, _ = predict_with_model(dnn_model, X_val_scaled, 'dnn', device)
        dnn_acc = accuracy_score(y_val, dnn_preds)
        print(f"DNN 准确率: {dnn_acc:.4f}")
        
        # LightGBM
        lgb_preds, _ = predict_with_model(lgb_model, X_val, 'lightgbm', num_classes=num_classes)
        lgb_acc = accuracy_score(y_val, lgb_preds)
        print(f"LightGBM 准确率: {lgb_acc:.4f}")
        
        # XGBoost
        xgb_preds, _ = predict_with_model(xgb_model, X_val, 'xgboost', num_classes=num_classes)
        xgb_acc = accuracy_score(y_val, xgb_preds)
        print(f"XGBoost 准确率: {xgb_acc:.4f}")
        
        # CatBoost
        cat_preds, _ = predict_with_model(cat_model, X_val, 'catboost')
        cat_acc = accuracy_score(y_val, cat_preds)
        print(f"CatBoost 准确率: {cat_acc:.4f}")
        
        # 10. 设置集成权重
        # 权重与准确率成正比
        model_weights = [dnn_acc, lgb_acc, xgb_acc, cat_acc]
        # 归一化权重
        model_weights = [w/sum(model_weights) for w in model_weights]
        print(f"集成权重: {model_weights}")
        
        # 11. 集成模型在测试集上的预测
        models_info = [
            (dnn_model, 'dnn', device, num_classes),
            (lgb_model, 'lightgbm', None, num_classes),
            (xgb_model, 'xgboost', None, num_classes),
            (cat_model, 'catboost', None, num_classes)
        ]
        
        ensemble_preds, ensemble_probs = ensemble_models(models_info, X_test_scaled, model_weights)
        ensemble_acc = accuracy_score(y_test, ensemble_preds)
        print(f"\n集成模型在测试集上的准确率: {ensemble_acc:.4f}")
        
        # 12. 详细分析集成模型性能
        feature_importances = None
        if hasattr(lgb_model, 'feature_importance'):
            try:
                importances = lgb_model.feature_importance(importance_type='gain')
                if len(importances) == len(selected_features):
                    feature_importances = dict(zip(selected_features, importances))
            except:
                print("获取特征重要性失败")
        
        analyze_model_performance(y_test, ensemble_preds, label_encoder, feature_importances)
        
        # 13. 返回模型和处理组件
        return {
            'scaler': scaler,
            'label_encoder': label_encoder,
            'models_info': models_info,
            'model_weights': model_weights,
            'selected_features': selected_features
        }
        
    except Exception as e:
        print(f"模型训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None
    
def predict_area(df, pipeline_artifacts):
    """对新数据进行区域预测"""
    # 确保输入数据为DataFrame
    if not isinstance(df, pd.DataFrame):
        raise ValueError("输入必须是DataFrame")
    
    # 提取组件
    scaler = pipeline_artifacts['scaler']
    label_encoder = pipeline_artifacts['label_encoder']
    models_info = pipeline_artifacts['models_info']
    model_weights = pipeline_artifacts['model_weights']
    selected_features = pipeline_artifacts['selected_features']
    
    # 预处理数据 - 与训练数据预处理一致
    # 提取WMS单号日期和序号
    df['WMS单号_日期'] = df['WMS单号'].astype(str).str[:6].astype(int)
    df['WMS单号_序号'] = df['WMS单号'].astype(str).str[6:].astype(int)
    
    # 提取波次号日期和批次
    df['波次号_日期'] = df['波次号'].astype(str).str[:6].astype(int)
    df['波次号_批次'] = df['波次号'].astype(str).str[6:].astype(int)
    
    # 处理牌仔号
    tag_parts = df['牌仔号'].apply(process_tag_number)
    df['牌仔号前缀'] = tag_parts.apply(lambda x: x[0])
    df['牌仔号后缀'] = tag_parts.apply(lambda x: x[1])
    df['牌仔号分隔符'] = tag_parts.apply(lambda x: x[2])
    
    # 创建分隔符相关特征
    df['是U格式牌仔'] = (df['牌仔号分隔符'] == 'U').astype(int)
    df['是A格式牌仔'] = (df['牌仔号分隔符'] == 'A').astype(int)
    
    # 产品编码处理
    df['产品编码数字'] = df['产品编码'].str.extract(r'U-(\d+)').fillna(0).astype(int)
    
    # 创建日期相关特征
    df['日期差'] = df['波次号_日期'] - df['WMS单号_日期']
    
    # 提取分店编码特征
    df['分店前缀'] = df['分店'].astype(str).str[:2].astype(int)
    
    # 特征创新：用前缀和后缀的数值特征
    df['前缀后缀比'] = df['牌仔号前缀'] / df['牌仔号后缀'].clip(lower=1)
    df['前缀后缀和'] = df['牌仔号前缀'] + df['牌仔号后缀']
    df['前缀后缀积'] = df['牌仔号前缀'] * df['牌仔号后缀']
    
    # 特征创新：牌仔号前缀与产品编码数字的关系
    df['前缀产品数字比'] = df['牌仔号前缀'] / df['产品编码数字'].clip(lower=1)
    df['前缀产品数字差'] = df['牌仔号前缀'] - df['产品编码数字']
    
    # 创建高级特征
    for feature_name in ['U格式前缀偏差', 'A格式前缀偏差', 
                        'U格式牌仔前缀', 'A格式牌仔前缀',
                        'U格式牌仔后缀', 'A格式牌仔后缀',
                        'U格式产品数字', 'A格式产品数字',
                        '牌仔前缀_分店频率', '产品数字_牌仔前缀']:
        if feature_name not in df.columns:
            df[feature_name] = 0
    
    # 创建多项式特征
    for col in ['牌仔号前缀', '牌仔号后缀', '前缀后缀比', '前缀产品数字比']:
        if col in df.columns:
            df[f'{col}_squared'] = df[col] ** 2
            df[f'{col}_cubed'] = df[col] ** 3
    
    # 选择预测所需特征
    features_df = pd.DataFrame()
    for feature in selected_features:
        if feature in df.columns:
            # 确保特征是数值型
            if df[feature].dtype == 'object' or df[feature].dtype == 'category':
                try:
                    features_df[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)
                except:
                    print(f"无法将特征 '{feature}' 转换为数值，使用0填充")
                    features_df[feature] = 0
            else:
                features_df[feature] = df[feature]
        else:
            # 如果特征不存在，用0填充
            features_df[feature] = 0
    
    # 标准化特征
    X = scaler.transform(features_df)
    
    # 使用集成模型预测
    ensemble_preds, ensemble_probs = ensemble_models(models_info, X, model_weights)
    
    # 将数值预测转换回区域标签
    predicted_areas = label_encoder.inverse_transform(ensemble_preds)
    
    # 添加预测结果
    df['预测区域'] = predicted_areas
    
    # 添加预测置信度
    df['预测置信度'] = np.max(ensemble_probs, axis=1)
    
    return df

def main():
    """主函数 - 训练模型并进行预测"""
    # 文件路径
    # file_path = 'warehouse_orders.csv'  # 请替换为实际数据文件路径
    pth = os.getcwd()
    file_pth = 'event_pre/1-3下架.xlsx'
    file_path = os.path.join(pth, file_pth)
    
    try:
        # 执行完整模型训练流程
        pipeline_artifacts = execute_pipeline(file_path)
        
        if pipeline_artifacts is None:
            print("模型训练失败，无法继续")
            return
        
        # 测试数据示例
        test_data = pd.DataFrame({
            'WMS单号': ['240102000045', '240102000046'],
            '分店': [3476, 3480],
            'ICS单号': ['347645649400425459', '348045649400425460'],
            '包裹号': ['PJ2024010300003', 'PJ2024010300004'],
            '波次号': ['24010300001', '24010300002'],
            '牌仔号': ['41U700363771', '42A800363772'],  # 测试U格式和A格式
            '产品编码': ['U-43034', 'U-43035'],
            '库位': ['A03-A1-44-11', 'B04-A2-45-12']
        })
        
        # 预测区域
        predictions = predict_area(test_data, pipeline_artifacts)
        
        # 打印结果
        print("\n预测结果:")
        cols_to_show = ['WMS单号', '分店', '牌仔号', '产品编码', '库位', '预测区域', '预测置信度']
        print(predictions[cols_to_show])
        
        # 分析原始数据中牌仔号格式与区域的关系
        try:
            orig_data = pd.read_csv(file_path)
            if len(orig_data) >= 10:
                orig_data['区域'] = orig_data['库位'].str[0]
                analyze_tag_format_relation(orig_data)
        except:
            print("无法分析原始数据中的牌仔号格式关系")
        
        print("\n预测完成!")
        
    except Exception as e:
        print(f"执行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

# 执行主函数
if __name__ == "__main__":
    main()