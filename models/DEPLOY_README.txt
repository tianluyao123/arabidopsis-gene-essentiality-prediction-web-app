# 模型部署文件说明

## 特征维度流程
原始数据 → 特征提取 → PCA降维 → 模型输入
- 主特征(k-mer): 16384维 → 640维 (PCA)
- 生物特征: 384维 (CDS 256 + AA 128) → 128维 (PCA)
- 总输入维度: 768维

## 文件清单
1. final_best_model.pth - 模型权重文件（PyTorch state_dict）
2. main_reducer.pkl - 主特征(k-mer)PCA降维器 (16384→640)
3. bio_reducer.pkl - 生物特征PCA降维器 (384→128)
4. model_config.json - 模型配置参数
5. complete_model.pt - 完整模型检查点（包含上述所有信息）

## 关键参数
- 主特征输入维度: 640 (PCA降维后)
- 生物特征输入维度: 128 (PCA降维后，原始384维)
- GCN隐藏层维度: 256
- K-mer大小K: 3
- 距离参数D: 4

## 使用说明
1. 部署时必须同时加载 .pth 模型文件和 .pkl 降维器文件
2. 新数据必须先经过降维器转换再输入模型：
   - 原始生物特征(384维) → bio_reducer → 128维
   - 原始主特征(16384维) → main_reducer → 640维
3. 确保Python环境安装了相同版本的scikit-learn和PyTorch
