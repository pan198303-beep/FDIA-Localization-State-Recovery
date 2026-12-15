import time  # 导入time库
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, roc_curve, auc,
    mean_absolute_error, mean_squared_error
)
import pandas as pd
import numpy as np
import gc
import random
import matplotlib

matplotlib.use('TkAgg')  # 或者 'Qt5Agg'，根据您的安装选择
import matplotlib.pyplot as plt

# 导入模型
from model.modelsUSE import ECN, SwimTransformer, ECN_SwinTransformer,SwinTransformerDecoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """设置随机种子，以确保实验可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多个GPU
    torch.backends.cudnn.deterministic = True  # 保证每次结果一样
    torch.backends.cudnn.benchmark = False  # 确保每次运行的结果一致


def calculate_class_weights(y_train):
    """计算每个标签的权重，以解决类别不平衡问题"""
    n_samples, n_classes = y_train.shape
    class_counts = torch.sum(y_train, dim=0)  # 计算每个类的样本数量
    # 避免除以零，如果class_counts为0，则将权重设为1
    class_weights = torch.where(
        class_counts > 0,
        (n_samples - class_counts) / class_counts,
        torch.ones_like(class_counts)
    )
    return class_weights.to(device)

# 定义实际的118节点系统边索引
edges = [
    (1, 2), (1, 3), (4, 5), (3, 5), (5, 6),
    (6, 7), (8, 9), (8, 5), (9, 10), (4, 11),
    (5, 11), (11, 12), (2, 12), (3, 12), (7, 12),
    (11, 13), (12, 14), (13, 15), (14, 15), (12, 16),
    (15, 17), (16, 17), (17, 18), (18, 19), (19, 20), (15, 19),
    (20, 21), (21, 22), (22, 23), (23, 24), (23, 25), (26, 25),
    (25, 27), (27, 28), (28, 29), (30, 17), (8, 30), (26, 30), (17, 31),
    (29, 31), (23, 32), (31, 32), (27, 32), (15, 33), (19, 34), (35, 36),
    (35, 37), (33, 37), (34, 36), (34, 37), (38, 37), (37, 39), (37, 40),
    (30, 38), (39, 40), (40, 41), (40, 42), (41, 42), (43, 44), (34, 43),
    (44, 45), (45, 46), (46, 47), (46, 48), (47, 49), (42, 49), (42, 49),
    (45, 49), (48, 49), (49, 50), (49, 51), (51, 52), (52, 53), (53, 54),
    (49, 54), (49, 54), (54, 55), (54, 56), (55, 56), (56, 57), (50, 57),
    (56, 58), (51, 58), (54, 59), (56, 59), (56, 59), (55, 59), (59, 60),
    (59, 61), (60, 61), (60, 62), (61, 62), (63, 59), (63, 64), (64, 61),
    (38, 65), (64, 65), (49, 66), (49, 66), (62, 66), (62, 67), (65, 66),
    (66, 67), (65, 68), (47, 69), (49, 69), (68, 69), (69, 70), (24, 70),
    (70, 71), (24, 72), (71, 72), (71, 73), (70, 74), (70, 75), (69, 75),
    (74, 75), (76, 77), (69, 77), (75, 77), (77, 78), (78, 79), (77, 80),
    (77, 80), (79, 80), (68, 81), (81, 80), (77, 82), (82, 83), (83, 84),
    (83, 85), (84, 85), (85, 86), (86, 87), (85, 88), (85, 89), (88, 89),
    (89, 90), (89, 90), (90, 91), (89, 92), (89, 92), (91, 92), (92, 93),
    (92, 94), (93, 94), (94, 95), (80, 96), (82, 96), (94, 96), (80, 97),
    (80, 98), (80, 99), (92, 100), (94, 100), (95, 96), (96, 97), (98, 100),
    (99, 100), (100, 101), (92, 102), (101, 102), (100, 103), (100, 104), (103, 104),
    (103, 105), (100, 106), (104, 105), (105, 106), (105, 107), (105, 108), (106, 107),
    (108, 109), (103, 110), (109, 110), (110, 111), (110, 112), (17, 113), (32, 113), (32, 114),
    (27, 115), (114, 115), (68, 116), (12, 117), (75, 118), (76, 118)
]

# 将边转换为edge_index张量
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() - 1  # PyG中的索引是从0开始的
edge_index = edge_index.to(device)  # 确保edge_index在GPU上


def load_and_preprocess_data(attacked_file_path, unattacked_file_path):
    """加载并预处理攻击和未攻击数据"""
    # 加载攻击数据
    df_attacked = pd.read_csv(attacked_file_path)
    # 提取节点特征
    pi_attacked = df_attacked.values[:, 372:490]      # pi: 有功功率注入 (118 nodes)
    vang_attacked = df_attacked.values[:, 490:608]    # vang: 电压相角 (118 nodes)
    qi_attacked = df_attacked.values[:, 980:1098]     # qi: 无功功率注入 (118 nodes)
    vmag_attacked = df_attacked.values[:, 1098:1216]  # vmag: 电压幅值 (118 nodes)

    # 加载未攻击数据
    df_unattacked = pd.read_csv(unattacked_file_path)
    # 提取节点特征
    pi_unattacked = df_unattacked.values[:, 372:490]
    vang_unattacked = df_unattacked.values[:, 490:608]
    qi_unattacked = df_unattacked.values[:, 980:1098]
    vmag_unattacked = df_unattacked.values[:, 1098:1216]

    # 提取边特征 (186 edges)
    edge_features_attacked = np.hstack([
        df_attacked.values[:, 0:186],      # pf: 有功功率流起始
        df_attacked.values[:, 186:372],    # pt: 有功功率流终点
        df_attacked.values[:, 608:794],    # qf: 无功功率流起始
        df_attacked.values[:, 794:980]     # qt: 无功功率流终点
    ])

    edge_features_unattacked = np.hstack([
        df_unattacked.values[:, 0:186],      # pf: 有功功率流起始
        df_unattacked.values[:, 186:372],    # pt: 有功功率流终点
        df_unattacked.values[:, 608:794],    # qf: 无功功率流起始
        df_unattacked.values[:, 794:980]     # qt: 无功功率流终点
    ])

    # 定义独立的标准化器
    scaler_pi = StandardScaler()
    scaler_vang = StandardScaler()
    scaler_qi = StandardScaler()
    scaler_vmag = StandardScaler()
    scaler_edges = StandardScaler()

    # 标准化各部分特征
    pi_attacked_scaled = scaler_pi.fit_transform(pi_attacked)
    pi_unattacked_scaled = scaler_pi.transform(pi_unattacked)

    vang_attacked_scaled = scaler_vang.fit_transform(vang_attacked)
    vang_unattacked_scaled = scaler_vang.transform(vang_unattacked)

    qi_attacked_scaled = scaler_qi.fit_transform(qi_attacked)
    qi_unattacked_scaled = scaler_qi.transform(qi_unattacked)

    vmag_attacked_scaled = scaler_vmag.fit_transform(vmag_attacked)
    vmag_unattacked_scaled = scaler_vmag.transform(vmag_unattacked)

    edge_features_attacked_scaled = scaler_edges.fit_transform(edge_features_attacked)
    edge_features_unattacked_scaled = scaler_edges.transform(edge_features_unattacked)

    # 合并标准化后的节点特征
    X_attacked = np.hstack([
        pi_attacked_scaled,
        vang_attacked_scaled,
        qi_attacked_scaled,
        vmag_attacked_scaled
    ])

    X_unattacked = np.hstack([
        pi_unattacked_scaled,
        vang_unattacked_scaled,
        qi_unattacked_scaled,
        vmag_unattacked_scaled
    ])

    # 转换为张量
    X_attacked_res = torch.tensor(X_attacked, dtype=torch.float)
    edge_features_attacked_res = torch.tensor(edge_features_attacked_scaled, dtype=torch.float)

    X_unattacked_res = torch.tensor(X_unattacked, dtype=torch.float)
    edge_features_unattacked_res = torch.tensor(edge_features_unattacked_scaled, dtype=torch.float)

    # 处理节点特征形状
    X_attacked_res = X_attacked_res.view(-1, 118, 4).to(device)  # [batch_size, 118, 4]
    edge_features_attacked_res = edge_features_attacked_res.view(-1, 186, 4).to(device)

    X_unattacked_res = X_unattacked_res.view(-1, 118, 4).to(device)
    edge_features_unattacked_res = edge_features_unattacked_res.view(-1, 186, 4).to(device)

    # 提取多标签输出（攻击节点）
    y_labels_attacked = np.zeros((df_attacked.shape[0], 118))
    for col in [1219, 1220, 1221]:
        for idx, node_idx in enumerate(df_attacked.values[:, col]):
            if node_idx != 0:
                try:
                    node_idx_int = int(node_idx)
                    if 1 <= node_idx_int <= 118:
                        y_labels_attacked[idx, node_idx_int - 1] = 1
                    else:
                        print(f"警告: 节点索引超出范围: {node_idx} 在行 {idx}")
                except ValueError:
                    print(f"警告: 无效的节点索引: {node_idx} 在行 {idx}")

    # 确保松弛母线（节点69）不会有任何攻击标记
    y_labels_attacked[:, 68] = 0  # 节点69的索引是68（0-based）

    y_attacked_res = torch.tensor(y_labels_attacked, dtype=torch.float).to(device)

    # 提取多标签输出（未攻击数据，所有标签为0）
    y_labels_unattacked = np.zeros((df_unattacked.shape[0], 118))
    y_unattacked_res = torch.tensor(y_labels_unattacked, dtype=torch.float).to(device)

    # 分割攻击数据为训练集和测试集
    x_train_attacked, x_test_attacked, y_train_attacked, y_test_attacked, edge_train_attacked, edge_test_attacked = train_test_split(
        X_attacked_res, y_attacked_res, edge_features_attacked_res, test_size=0.2, random_state=100
    )

    # 分割未攻击数据为训练集和测试集
    x_train_unattacked, x_test_unattacked, edge_train_unattacked, edge_test_unattacked = train_test_split(
        X_unattacked_res, edge_features_unattacked_res, test_size=0.2, random_state=100
    )

    return (
        x_train_attacked, x_test_attacked, y_train_attacked, y_test_attacked,
        edge_train_attacked, edge_test_attacked,
        x_train_unattacked, x_test_unattacked, edge_train_unattacked, edge_test_unattacked,
        scaler_pi, scaler_vang, scaler_qi, scaler_vmag, scaler_edges
    )



def create_data_loaders(
    x_train_attacked, x_test_attacked, y_train_attacked, y_test_attacked,
    edge_train_attacked, edge_test_attacked,
    batch_size=64
):
    """创建用于攻击检测的DataLoaders"""
    train_dataset = torch.utils.data.TensorDataset(
        x_train_attacked, edge_train_attacked, y_train_attacked
    )
    test_dataset = torch.utils.data.TensorDataset(
        x_test_attacked, edge_test_attacked, y_test_attacked
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    return train_loader, test_loader



def train_attack_detection(model, loader, criterion, optimizer, edge_index, epoch, num_epochs):
    model.train()
    total_loss = 0
    start_time = time.time()  # 开始记录时间
    for i, (data, edge, target) in enumerate(loader):
        data, edge, target = data.to(device), edge.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data, edge_index)  # 传递数据和边索引
        loss = criterion(output, target)

        if torch.isnan(loss):
            print(f"Epoch {epoch + 1}/{num_epochs}, Batch {i + 1}, Loss is NaN. Stopping training.")
            return float('nan'), 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * data.size(0)
    elapsed_time = time.time() - start_time  # 计算本轮训练时间
    print(f"Epoch {epoch + 1}/{num_epochs} Training Time: {elapsed_time:.2f}s")  # 输出训练时间
    return total_loss / len(loader.dataset), elapsed_time  # 返回平均损失和训练时间


def evaluate_attack_detection(model, loader, criterion, edge_index, return_report=False):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    start_time = time.time()  # 开始记录时间
    with torch.no_grad():
        for i, (data, edge, target) in enumerate(loader):
            data, edge, target = data.to(device), edge.to(device), target.to(device)
            output = model(data, edge_index)
            loss = criterion(output, target)
            total_loss += loss.item() * data.size(0)
            pred = (torch.sigmoid(output) > 0.5).long()
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            del data, edge, target, output, loss
            gc.collect()

    elapsed_time = time.time() - start_time  # 计算本轮测试时间
    print(f"Evaluation Time: {elapsed_time:.2f}s")  # 输出测试时间

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # 排除松弛母线（节点69，索引68）
    all_preds_excl = np.delete(all_preds, 68, axis=1)
    all_targets_excl = np.delete(all_targets, 68, axis=1)

    # 计算准确率（不包括节点69）
    accuracy = accuracy_score(all_targets_excl, all_preds_excl)

    if return_report:
        # 生成不包括节点69的标签名称
        target_names = [f'Node {i + 1}' for i in range(118) if i != 68]
        report = classification_report(
            all_targets_excl, all_preds_excl, digits=3, zero_division=1,
            target_names=target_names, output_dict=True
        )
        return total_loss / len(loader.dataset), accuracy, report, all_targets_excl, all_preds_excl, elapsed_time  # 返回测试时间
    else:
        return total_loss / len(loader.dataset), accuracy, elapsed_time  # 返回测试时间


def plot_loss(train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.plot(epochs, val_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()
    print("损失曲线已绘制。")


def plot_roc(all_targets, all_outputs):
    # 计算微平均ROC曲线和AUC
    fpr, tpr, _ = roc_curve(all_targets.ravel(), all_outputs.ravel())
    roc_auc = auc(fpr, tpr)

    # 绘制ROC曲线
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange',
             lw=2, label=f'Micro-average ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()
    print("ROC曲线已绘制。")

    return roc_auc


def train_data_recovery(recovery_model, recovery_loader, recovery_criterion, recovery_optimizer, recovery_scheduler, epoch, num_epochs):
    recovery_model.train()
    total_loss = 0
    start_time = time.time()

    for i, (encoder_output, skip_feat, target) in enumerate(recovery_loader):
        encoder_output = encoder_output.to(device)
        skip_feat = skip_feat.to(device)
        target = target.to(device)

        recovery_optimizer.zero_grad()

        # 将 skip_feat 包装成列表，因为模型期望 list
        output = recovery_model(encoder_output, [skip_feat])

        # **断言确保形状一致**
        assert output.shape == target.shape, f"Output shape {output.shape} does not match target shape {target.shape}"

        loss = recovery_criterion(output, target)

        if torch.isnan(loss):
            print(f"Epoch {epoch + 1}/{num_epochs}, Batch {i + 1}, Loss is NaN. Stopping training.")
            return float('nan'), 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(recovery_model.parameters(), max_norm=1.0)
        recovery_optimizer.step()
        total_loss += loss.item() * encoder_output.size(0)
    elapsed_time = time.time() - start_time
    print(f"Recovery Epoch {epoch + 1}/{num_epochs} Training Time: {elapsed_time:.2f}s")
    return total_loss / len(recovery_loader.dataset), elapsed_time




def evaluate_data_recovery(recovery_model, recovery_loader, recovery_criterion, skip_features):
    recovery_model.eval()
    total_loss = 0
    all_recovered = []
    all_targets = []
    start_time = time.time()
    with torch.no_grad():
        for encoder_output, target in recovery_loader:
            encoder_output, target = encoder_output.to(device), target.to(device)
            output = recovery_model(encoder_output, skip_features)
            loss = recovery_criterion(output, target)
            total_loss += loss.item() * encoder_output.size(0)
            all_recovered.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
    elapsed_time = time.time() - start_time
    print(f"Recovery Evaluation Time: {elapsed_time:.2f}s")
    all_recovered = np.concatenate(all_recovered)
    all_targets = np.concatenate(all_targets)
    return total_loss / len(recovery_loader.dataset), all_recovered, all_targets, elapsed_time


def main():
    print("程序开始执行。")  # 添加调试打印语句

    # 设置随机种子
    set_seed(42)

    # 加载并预处理数据
    attacked_file = "受到攻击的118节点.csv"      # 修改后的攻击数据文件名
    unattacked_file = "未受到攻击的118节点.csv"  # 修改后的未攻击数据文件名
    (
        x_train_attacked, x_test_attacked, y_train_attacked, y_test_attacked,
        edge_train_attacked, edge_test_attacked,
        x_train_unattacked, x_test_unattacked, edge_train_unattacked, edge_test_unattacked,
        scaler_pi, scaler_vang, scaler_qi, scaler_vmag, scaler_edges
    ) = load_and_preprocess_data(attacked_file, unattacked_file)

    print("数据加载和预处理完成。")  # 添加调试打印语句

    # 创建攻击检测的DataLoaders
    train_loader, test_loader = create_data_loaders(
        x_train_attacked, x_test_attacked, y_train_attacked, y_test_attacked,
        edge_train_attacked, edge_test_attacked
    )

    print("DataLoaders创建完成。")  # 添加调试打印语句

    # 计算类别权重
    class_weights = calculate_class_weights(y_train_attacked)
    print(f"Class Weights: {class_weights}")

    # 检查是否有NaN或Inf的class_weights
    if torch.isnan(class_weights).any() or torch.isinf(class_weights).any():
        print("警告: 类别权重中包含NaN或Inf。请检查数据集中的标签分布。")
        class_weights = torch.ones_like(class_weights)

    # 初始化ECN和Swin Transformer模型
    ecn_model = ECN(in_channels=4, out_channels=64).to(device)  # 修改in_channels为4，因为每个节点有4个特征
    swin_model = SwimTransformer(
        in_channels=1, num_classes=128, embed_dim=64,
        depths=(2, 2, 4, 2),
        num_heads=(2, 2, 4, 4),
        window_size=7,
        mlp_ratio=3.0
    ).to(device)

    # 初始化并联的组合模型
    model = ECN_SwinTransformer(ecn_model, swin_model).to(device)

    print("攻击检测模型初始化完成。")  # 添加调试打印语句

    # 定义损失函数和优化器
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)  # 使用类别权重
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # 定义训练参数
    train_losses = []
    val_losses = []
    val_accuracies = []
    train_times = []
    test_times = []
    num_epochs = 5  # 修改后的训练轮数

    # 初始化一个字典来存储所有指标
    metrics_dict = {}

    # 1. 训练攻击检测模型
    print("开始训练攻击检测模型...")
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        train_loss, train_time = train_attack_detection(
            model, train_loader, criterion, optimizer, edge_index, epoch, num_epochs
        )
        train_times.append(train_time)

        if np.isnan(train_loss):
            print("训练损失为NaN，停止训练。")
            break

        test_loss, test_acc, test_time = evaluate_attack_detection(
            model, test_loader, criterion, edge_index
        )
        test_times.append(test_time)
        print(f'Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}')
        scheduler.step(test_loss)

        train_losses.append(train_loss)
        val_losses.append(test_loss)
        val_accuracies.append(test_acc)

    # 输出平均训练和测试时间
    avg_train_time = sum(train_times) / len(train_times) if train_times else 0.0
    avg_test_time = sum(test_times) / len(test_times) if test_times else 0.0
    print(f'Average Training Time per Epoch: {avg_train_time:.2f}s')
    print(f'Average Testing Time per Epoch: {avg_test_time:.2f}s')

    metrics_dict['Average Training Time per Epoch (s)'] = avg_train_time
    metrics_dict['Average Testing Time per Epoch (s)'] = avg_test_time

    # 绘制损失曲线
    plot_loss(train_losses, val_losses)

    # 记录最后一个epoch的损失和准确率
    final_train_loss = train_losses[-1] if train_losses else None
    final_test_loss = val_losses[-1] if val_losses else None
    final_test_acc = val_accuracies[-1] if val_accuracies else None

    metrics_dict['Final Train Loss'] = final_train_loss
    metrics_dict['Final Test Loss'] = final_test_loss
    metrics_dict['Final Test Accuracy'] = final_test_acc

    # 2. 评估攻击检测模型并获取分类报告
    print("\nFinal Evaluation on the Test Set:")
    final_loss, final_acc, final_report, all_targets_excl, all_preds_excl, final_test_time = evaluate_attack_detection(
        model, test_loader, criterion, edge_index, return_report=True
    )
    print(f'Final Test Accuracy: {final_acc:.4f}')
    print(f'Final Testing Time: {final_test_time:.2f}s')

    metrics_dict['Final Evaluation Time (s)'] = final_test_time
    metrics_dict['Final Test Accuracy'] = final_acc

    # 打印分类报告
    classification_rep = classification_report(
        all_targets_excl, all_preds_excl,
        target_names=[f'Node {i + 1}' for i in range(118) if i != 68],
        digits=3,
        zero_division=1
    )
    print(classification_rep)

    # 计算模型输出的概率
    model.eval()
    all_outputs = []
    with torch.no_grad():
        for data, edge, _ in test_loader:
            data = data.to(device)
            output = model(data, edge_index)
            sigmoid_output = torch.sigmoid(output).cpu().numpy()
            all_outputs.append(sigmoid_output)
    all_outputs = np.concatenate(all_outputs)
    all_outputs_excl = np.delete(all_outputs, 68, axis=1)

    # 计算ROC AUC
    roc_auc = plot_roc(all_targets_excl, all_outputs_excl)
    metrics_dict['ROC AUC'] = roc_auc

    # 3. 训练数据恢复模型
    print("\n开始训练数据恢复模型...")

    recovery_epochs = 15  # 根据需要调整
    recovery_batch_size = 64

    # 初始化数据恢复模型
    recovery_model = SwinTransformerDecoder(
        embed_dim=64,
        depths=[2, 4, 2, 2],  # 与编码器的 depths=(2, 2, 4, 2) 对称
        num_heads=[4, 4, 2, 2],  # 与编码器的 num_heads=(2, 2, 4, 4) 对称
        window_size=7,
        mlp_ratio=3.0,
        qkv_bias=True,
        norm_layer=nn.LayerNorm
    ).to(device)

    print("数据恢复模型初始化完成。")  # 调试信息

    # 定义恢复模型的损失函数和优化器
    recovery_criterion = nn.MSELoss()
    recovery_optimizer = torch.optim.AdamW(
        recovery_model.parameters(), lr=0.001, weight_decay=1e-3
    )
    recovery_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        recovery_optimizer, mode='min', factor=0.1, patience=10, verbose=True
    )

    # 准备训练数据恢复模型
    # 找到训练集中被攻击的样本
    y_train_np = y_train_attacked.cpu().numpy()
    attacked_train_indices = np.where(np.any(y_train_np == 1, axis=1))[0]

    # 准备恢复模型输入
    if len(attacked_train_indices) == 0:
        print("训练集中没有受攻击的样本，无法训练恢复模型。")
    else:
        # 提取编码器输出和跳跃连接特征
        with torch.no_grad():
            # 确保输入是 4D 张量
            encoder_outputs, skip_features = swin_model.extract_features(
                x_train_attacked[attacked_train_indices].unsqueeze(1)
            )

        # 恢复目标数据准备（未攻击数据的vang和vmag）
        vang_unattacked = x_train_unattacked[attacked_train_indices, :, 1].view(len(attacked_train_indices), 118).cpu().numpy()
        vmag_unattacked = x_train_unattacked[attacked_train_indices, :, 3].view(len(attacked_train_indices), 118).cpu().numpy()

        # 逆标准化未攻击数据的vang和vmag
        vang_unattacked_orig = scaler_vang.inverse_transform(vang_unattacked)
        vmag_unattacked_orig = scaler_vmag.inverse_transform(vmag_unattacked)

        # 修改恢复目标的形状为 [batch_size, 118, 2]
        recovery_targets = np.stack([vang_unattacked_orig, vmag_unattacked_orig], axis=-1)  # [batch_size, 118, 2]
        recovery_targets = torch.tensor(recovery_targets, dtype=torch.float).to(device)

        print(f"recovery_targets shape: {recovery_targets.shape}")  # 调试信息

        # 创建恢复模型的DataLoader，包含 skip_features
        recovery_dataset = torch.utils.data.TensorDataset(encoder_outputs, skip_features[-1], recovery_targets)
        recovery_loader = torch.utils.data.DataLoader(
            recovery_dataset, batch_size=recovery_batch_size, shuffle=True
        )

        print("恢复模型的DataLoader创建完成。")

        # 训练恢复模型
        recovery_train_losses = []
        for epoch in range(recovery_epochs):
            if (epoch + 1) % 10 == 0 or epoch < 3:  # 打印前3个和每隔10个epoch
                print(f"Recovery Epoch {epoch + 1}/{recovery_epochs}")
            recovery_loss, recovery_time = train_data_recovery(
                recovery_model, recovery_loader, recovery_criterion, recovery_optimizer, recovery_scheduler,
                epoch, recovery_epochs
            )
            recovery_train_losses.append(recovery_loss)

            if np.isnan(recovery_loss):
                print("恢复训练损失为NaN，停止训练。")
                break

            # 调度器步进
            recovery_scheduler.step(recovery_loss)

            # 可选：每隔一定周期打印损失
            if (epoch + 1) % 10 == 0 or epoch < 3:
                print(f"Recovery Epoch {epoch + 1}: Loss = {recovery_loss:.4f}")

        # 绘制恢复模型的训练损失曲线
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(recovery_train_losses) + 1), recovery_train_losses, marker='o', linestyle='-', color='green')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Data Recovery Model Training Loss')
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        print("数据恢复模型的训练损失曲线已绘制。")

    # 4. 数据恢复过程

    print("\n开始数据恢复过程...")
    if len(attacked_train_indices) == 0:
        print("由于没有受攻击的训练样本，数据恢复过程被跳过。")
    else:
        # 使用恢复模型对测试集进行数据恢复
        model.eval()
        all_test_outputs = []
        with torch.no_grad():
            for data, edge, _ in test_loader:
                data = data.to(device)
                output = model(data, edge_index)
                sigmoid_output = torch.sigmoid(output).cpu().numpy()
                all_test_outputs.append(sigmoid_output)
        all_test_outputs = np.concatenate(all_test_outputs)
        all_test_preds = (all_test_outputs > 0.5).astype(int)
        all_test_preds_excl = np.delete(all_test_preds, 68, axis=1)
        all_test_targets_excl = np.delete(y_test_attacked.cpu().numpy(), 68, axis=1)

        # 转换为张量
        all_test_preds_tensor = torch.tensor(all_test_preds_excl, dtype=torch.float).to(device)

        # 找到测试集中被检测为攻击的样本
        attacked_test_indices = np.where(np.any(all_test_preds_excl == 1, axis=1))[0]

        if len(attacked_test_indices) == 0:
            print("测试集中没有被检测为受攻击的样本，无需恢复。")
            metrics_dict['Data Recovery'] = 'No attacked samples detected in test set.'
        else:
            # 准备恢复模型的输入：仅使用节点特征
            X_test_recovery_input = x_test_attacked[attacked_test_indices].unsqueeze(1).to(device)  # [batch_size, 1, 118, 4]
            print(f"X_test_recovery_input shape after unsqueeze: {X_test_recovery_input.shape}")  # 调试打印

            # 目标数据准备（未攻击数据）
            if x_test_unattacked.shape[0] < len(attacked_test_indices):
                raise ValueError("未攻击的数据集样本数量少于受攻击的数据集，请检查数据集。")

            # Extract vang and vmag from unattacked data
            vang_unattacked_test = x_test_unattacked[:len(attacked_test_indices), :, 1].view(len(attacked_test_indices),
                                                                                             -1).cpu().numpy()
            vmag_unattacked_test = x_test_unattacked[:len(attacked_test_indices), :, 3].view(len(attacked_test_indices),
                                                                                             -1).cpu().numpy()

            # 逆标准化
            vang_unattacked_orig = scaler_vang.inverse_transform(vang_unattacked_test)
            vmag_unattacked_orig = scaler_vmag.inverse_transform(vmag_unattacked_test)

            # 修改恢复目标的形状为 [batch_size, 118, 2]
            recovery_targets_test = np.stack([vang_unattacked_orig, vmag_unattacked_orig], axis=-1)  # [batch_size, 118, 2]
            recovery_targets_test = torch.tensor(recovery_targets_test, dtype=torch.float).to(device)
            print(f"recovery_targets_test shape: {recovery_targets_test.shape}")  # 调试打印

            # 调用编码器提取特征
            with torch.no_grad():
                encoder_outputs_test, skip_features_test = swin_model.extract_features(X_test_recovery_input)
            print(f"encoder_outputs_test shape: {encoder_outputs_test.shape}")  # 调试打印
            print(f"skip_features_test shape: {skip_features_test[-1].shape}")  # 调试打印

            # 调用恢复模型并分离梯度
            recovered_output = recovery_model(encoder_outputs_test, [skip_features_test[-1]]).detach().cpu().numpy()
            print(f"Recovered output shape: {recovered_output.shape}")  # 调试打印

            # 逆标准化恢复结果
            # recovered_output 的形状为 [batch_size, 118, 2]
            # 分别对vang和vmag进行逆标准化
            recovered_vang_orig = scaler_vang.inverse_transform(recovered_output[:, :, 0])
            recovered_vmag_orig = scaler_vmag.inverse_transform(recovered_output[:, :, 1])

            # 获取真实的未攻击vang和vmag（已在 recovery_targets_test 中）
            recovery_targets_test = recovery_targets_test.cpu().numpy().reshape(-1, 118, 2)

            # 计算恢复误差 (MAE 和 RMSE) 在原始尺度
            mae_vang = mean_absolute_error(vang_unattacked_orig, recovered_vang_orig, multioutput='raw_values')
            rmse_vang = np.sqrt(mean_squared_error(vang_unattacked_orig, recovered_vang_orig, multioutput='raw_values'))
            mae_vmag = mean_absolute_error(vmag_unattacked_orig, recovered_vmag_orig, multioutput='raw_values')
            rmse_vmag = np.sqrt(mean_squared_error(vmag_unattacked_orig, recovered_vmag_orig, multioutput='raw_values'))

            # 计算平均误差
            mean_mae_vang = np.mean(mae_vang)
            mean_rmse_vang = np.mean(rmse_vang)
            mean_mae_vmag = np.mean(mae_vmag)
            mean_rmse_vmag = np.mean(rmse_vmag)

            print("Overall Average Recovery Errors:")
            print(f"  Mean MAE Voltage Angle: {mean_mae_vang:.4f}")
            print(f"  Mean RMSE Voltage Angle: {mean_rmse_vang:.4f}")
            print(f"  Mean MAE Voltage Magnitude: {mean_mae_vmag:.4f}")
            print(f"  Mean RMSE Voltage Magnitude: {mean_rmse_vmag:.4f}")

            metrics_dict['Mean MAE Voltage Angle'] = mean_mae_vang
            metrics_dict['Mean RMSE Voltage Angle'] = mean_rmse_vang
            metrics_dict['Mean MAE Voltage Magnitude'] = mean_mae_vmag
            metrics_dict['Mean RMSE Voltage Magnitude'] = mean_rmse_vmag

            # 计算每个节点的恢复误差并存储
            for i in range(118):
                metrics_dict[f'Node {i + 1} MAE Voltage Angle'] = mae_vang[i]
                metrics_dict[f'Node {i + 1} RMSE Voltage Angle'] = rmse_vang[i]
                metrics_dict[f'Node {i + 1} MAE Voltage Magnitude'] = mae_vmag[i]
                metrics_dict[f'Node {i + 1} RMSE Voltage Magnitude'] = rmse_vmag[i]

            # 打印每个节点的恢复误差
            print("\n每个节点的恢复误差（MAE和RMSE）:")
            for i in range(118):
                print(f"Node {i + 1}: MAE Voltage Angle = {mae_vang[i]:.4f}, RMSE Voltage Angle = {rmse_vang[i]:.4f}, "
                      f"MAE Voltage Magnitude = {mae_vmag[i]:.4f}, RMSE Voltage Magnitude = {rmse_vmag[i]:.4f}")

            # -------------------- 绘制每个节点的电压幅值和电压角度变化（每个节点一个受攻击样本） --------------------

            # 初始化数据容器，用于保存选中的节点的电压幅值和角度
            selected_nodes = []
            selected_vmag_unattacked = []
            selected_vmag_attacked = []
            selected_vmag_recovered = []
            selected_vang_unattacked = []
            selected_vang_attacked = []
            selected_vang_recovered = []

            # 将 attacked_test_indices 转换为数组以便使用
            attacked_test_indices = np.where(np.any(all_test_preds_excl == 1, axis=1))[0]

            # 转换 recovered_output 为 numpy 数组
            recovered_output = recovered_output  # 已是 numpy 数组

            # 遍历节点1-118
            for node in range(1, 119):
                if node == 69:
                    continue  # 跳过节点69

                node_index = node - 1  # 转换为0-based索引

                # 查找测试集中该节点受攻击的样本索引
                attacked_sample_indices_node = np.where(y_test_attacked.cpu().numpy()[:, node_index] == 1)[0]
                if len(attacked_sample_indices_node) == 0:
                    print(f"节点 {node} 在测试集中没有受攻击的样本。")
                    continue  # 如果没有受攻击的样本，跳过该节点

                # 选择第一个受攻击的样本（您也可以选择随机样本）
                sample_idx = attacked_sample_indices_node[0]

                # 确定 recovered_output 中对应的索引
                recovered_idx = np.where(attacked_test_indices == sample_idx)[0]
                if len(recovered_idx) == 0:
                    print(f"样本索引 {sample_idx} 不在 attacked_test_indices 中。跳过节点 {node} 的绘图。")
                    continue
                recovered_idx = recovered_idx[0]

                # 提取未受攻击的电压相角和幅值（来自未攻击的数据集）
                # 假设 x_test_unattacked 的形状为 [测试集大小, 118, 4]
                # 特征索引1为vang，索引3为vmag
                vang_unattacked_scaled_all = x_test_unattacked[sample_idx, :, 1].cpu().numpy().reshape(1, -1)
                vmag_unattacked_scaled_all = x_test_unattacked[sample_idx, :, 3].cpu().numpy().reshape(1, -1)

                # 逆标准化
                vang_unattacked_all = scaler_vang.inverse_transform(vang_unattacked_scaled_all)[0]
                vmag_unattacked_all = scaler_vmag.inverse_transform(vmag_unattacked_scaled_all)[0]

                vang_unattacked = vang_unattacked_all[node_index]
                vmag_unattacked = vmag_unattacked_all[node_index]

                # 提取受攻击的电压相角和幅值（来自攻击的数据集）
                vang_attacked_scaled_all = x_test_attacked[sample_idx, :, 1].cpu().numpy().reshape(1, -1)
                vmag_attacked_scaled_all = x_test_attacked[sample_idx, :, 3].cpu().numpy().reshape(1, -1)

                # 逆标准化
                vang_attacked_all = scaler_vang.inverse_transform(vang_attacked_scaled_all)[0]
                vmag_attacked_all = scaler_vmag.inverse_transform(vmag_attacked_scaled_all)[0]

                vang_attacked = vang_attacked_all[node_index]
                vmag_attacked = vmag_attacked_all[node_index]

                # 提取恢复后的电压相角和幅值（来自恢复模型）
                vang_recovered_scaled_all = recovered_output[recovered_idx, :, 0].reshape(1, -1)
                vmag_recovered_scaled_all = recovered_output[recovered_idx, :, 1].reshape(1, -1)

                # 逆标准化
                vang_recovered_all = scaler_vang.inverse_transform(vang_recovered_scaled_all)[0]
                vmag_recovered_all = scaler_vmag.inverse_transform(vmag_recovered_scaled_all)[0]

                vang_recovered = vang_recovered_all[node_index]
                vmag_recovered = vmag_recovered_all[node_index]

                # 存储数据
                selected_nodes.append(node)
                selected_vmag_unattacked.append(vmag_unattacked)
                selected_vmag_attacked.append(vmag_attacked)
                selected_vmag_recovered.append(vmag_recovered)
                selected_vang_unattacked.append(vang_unattacked)
                selected_vang_attacked.append(vang_attacked)
                selected_vang_recovered.append(vang_recovered)

            # 检查是否有节点被选中
            if len(selected_nodes) == 0:
                print("没有节点在测试集中受攻击，无法绘图。")
            else:
                nodes = selected_nodes  # 横轴为节点编号（1-118，跳过69）

                # 绘制电压幅值变化图
                plt.figure(figsize=(20, 10))
                plt.plot(nodes, selected_vmag_unattacked, label='Unattacked Voltage Magnitude', marker='o',
                         linestyle='-', color='blue', linewidth=2)
                plt.plot(nodes, selected_vmag_attacked, label='Attacked Voltage Magnitude', marker='x', linestyle='--',
                         color='red', linewidth=2)
                plt.plot(nodes, selected_vmag_recovered, label='Recovered Voltage Magnitude', marker='s', linestyle=':',
                         color='green', linewidth=2)
                plt.xlabel('Node', fontsize=14)
                plt.ylabel('Voltage Magnitude (p.u.)', fontsize=14)
                plt.title('Voltage Magnitude of Nodes 1-118 (Excluding Node 69)', fontsize=16)
                plt.legend(fontsize=12)
                plt.grid(True)
                plt.xticks(nodes)
                plt.tight_layout()
                plt.show()

                # 绘制电压角度变化图
                plt.figure(figsize=(20, 10))
                plt.plot(nodes, selected_vang_unattacked, label='Unattacked Voltage Angle', marker='o', linestyle='-',
                         color='blue', linewidth=2)
                plt.plot(nodes, selected_vang_attacked, label='Attacked Voltage Angle', marker='x', linestyle='--',
                         color='red', linewidth=2)
                plt.plot(nodes, selected_vang_recovered, label='Recovered Voltage Angle', marker='s', linestyle=':',
                         color='green', linewidth=2)
                plt.xlabel('Node', fontsize=14)
                plt.ylabel('Voltage Angle (degrees)', fontsize=14)
                plt.title('Voltage Angle of Nodes 1-118 (Excluding Node 69)', fontsize=16)
                plt.legend(fontsize=12)
                plt.grid(True)
                plt.xticks(nodes)
                plt.tight_layout()
                plt.show()


# 将 if __name__ == "__main__": main() 移出 main() 函数，确保 main() 被正确调用
if __name__ == "__main__":
    main()