import time  # 导入time库
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc
from scipy.interpolate import interp1d
import pandas as pd
import numpy as np
import gc
import random
import matplotlib

matplotlib.use('TkAgg')  # 或者 'Qt5Agg'，根据您的安装选择
import matplotlib.pyplot as plt

# 导入模型
from model.modelsEST import ECN, SwimTransformer, ECN_SwinTransformer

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
    """ 计算每个标签的权重，以解决类别不平衡问题 """
    n_samples, n_classes = y_train.shape
    class_counts = torch.sum(y_train, dim=0)  # 计算每个类的样本数量
    # 避免除以零，如果class_counts为0，则将权重设为1
    class_weights = torch.where(
        class_counts > 0,
        (n_samples - class_counts) / class_counts,
        torch.ones_like(class_counts)
    )
    return class_weights.to(device)
    # # 限制权重的最大值，防止数值不稳定
    # class_weights = torch.clamp(class_weights, max=10.0)  # 设置最大值为10
    # return class_weights.to(device)


# 定义实际的39节点系统边索引
edges =  [(1, 39), (1, 2), (2, 25), (2, 30), (2, 3), (3, 18), (3, 4), (4, 14), (4, 5),
    (5, 6), (6, 8), (6, 7), (6, 31), (6, 11), (7, 8), (9, 39), (10, 32), (10, 11),
    (11, 12), (11, 31), (12, 13), (13, 14), (13, 31), (14, 15), (15, 16), (16, 21),
    (16, 19), (17, 18), (17, 26), (19, 20), (20, 33), (20, 34), (21, 22), (22, 23),
    (23, 24), (23, 36), (25, 26), (25, 37), (26, 27), (26, 29), (27, 28), (29, 38),
    (31, 32), (33, 34), (35, 36), (35, 38)]

# 将边转换为edge_index张量
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() - 1  # PyG中的索引是从0开始的
edge_index = edge_index.to(device)  # 确保edge_index在GPU上


def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)

    # 提取节点特征
    X = np.hstack([
        df.values[:, 92:131],  # pi: 39个节点的有功功率注入
        df.values[:, 131:170],  # vang: 39个节点的电压相角
        df.values[:, 262:301],  # qi: 39个节点的无功功率注入
        df.values[:, 301:340]  # vmag: 39个节点的电压幅值
    ])

    # 提取边特征 (共186条边)
    edge_features = np.hstack([
        df.values[:, 0:46],  # pf: 从支路起始母线流出的有功功率
        df.values[:, 46:92],  # pt: 流入支路终止母线的有功功率
        df.values[:, 170:216],  # qf: 从支路起始母线流出的无功功率
        df.values[:, 216:262]  # qt: 流入支路终止母线的无功功率
    ])

    # 标准化节点和边特征
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    edge_features = scaler.fit_transform(edge_features)

    X_res = torch.tensor(X, dtype=torch.float)
    edge_features_res = torch.tensor(edge_features, dtype=torch.float)

    # 将特征调整为 (batch_size, 39, 特征数) 格式
    new_value = X_res.shape[1] // 39
    X_res = X_res.view(-1, 39, new_value).to(device)
    edge_features_res = edge_features_res.view(-1, 46, 4).to(device)  # 20条边，每条边4个特征

    # 提取多标签输出，处理被攻击的节点标签
    y_labels = np.zeros((df.shape[0], 39))
    # 修正后的列索引
    for col in [343, 344, 345]:  # 攻击节点的列索引
        for idx, node_idx in enumerate(df.values[:, col]):
            if node_idx != 0:
                try:
                    node_idx_int = int(node_idx)
                    if 1 <= node_idx_int <= 39:
                        y_labels[idx, node_idx_int - 1] = 1  # 将相应节点的位置置为1
                    else:
                        print(f"警告: 节点索引超出范围: {node_idx} 在行 {idx}")
                except ValueError:
                    print(f"警告: 无效的节点索引: {node_idx} 在行 {idx}")

    # 确保松弛母线（节点31）不会有任何攻击标记
    y_labels[:, 30] = 0  # 节点31的索引是30（0-based）

    y_res = torch.tensor(y_labels, dtype=torch.float).to(device)  # 确保标签在GPU上

    # 分割数据为训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=100
    )

    # 边特征同样划分为训练集和测试集
    edge_train, edge_test = train_test_split(edge_features_res, test_size=0.2, random_state=100)

    return x_train, x_test, y_train, y_test, edge_train, edge_test


def create_data_loaders(x_train, x_test, y_train, y_test, batch_size=64):
    train_dataset = torch.utils.data.TensorDataset(x_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(x_test, y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def train(model, loader, criterion, optimizer, edge_index, edge_train, epoch, num_epochs):
    model.train()
    total_loss = 0
    start_time = time.time()  # 开始记录时间
    for i, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data, edge_index)  # 只传递 data 和 edge_index
        loss = criterion(output, target)

        if torch.isnan(loss):
            print(f"Epoch {epoch + 1}/{num_epochs}, Batch {i + 1}, Loss is NaN. Stopping training.")
            return float('nan')

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        total_loss += loss.item() * data.size(0)
    elapsed_time = time.time() - start_time  # 计算本轮训练时间
    print(f"Epoch {epoch + 1}/{num_epochs} Training Time: {elapsed_time:.2f}s")  # 输出训练时间
    return total_loss / len(loader.dataset), elapsed_time  # 返回训练时间

def evaluate(model, loader, criterion, edge_index, return_report=False):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    start_time = time.time()  # 开始记录时间
    with torch.no_grad():
        for i, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)
            output = model(data, edge_index)
            loss = criterion(output, target)
            total_loss += loss.item() * data.size(0)
            pred = (output > 0.5).long()
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            del data, target, output, loss
            gc.collect()

    elapsed_time = time.time() - start_time  # 计算本轮测试时间
    print(f"Evaluation Time: {elapsed_time:.2f}s")  # 输出测试时间

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # 排除松弛母线（节点31，索引30）
    all_preds_excl = np.delete(all_preds, 30, axis=1)
    all_targets_excl = np.delete(all_targets, 30, axis=1)

    # 计算准确率（不包括节点31）
    accuracy = accuracy_score(all_targets_excl, all_preds_excl)

    if return_report:
        # 生成不包括节点31的标签名称
        target_names = [f'Node {i + 1}' for i in range(39) if i != 30]
        report = classification_report(
            all_targets_excl, all_preds_excl, digits=3, zero_division=1,
            target_names=target_names, output_dict=True
        )
        return total_loss / len(
            loader.dataset), accuracy, report, all_targets_excl, all_preds_excl, elapsed_time  # 返回测试时间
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

    # 去重处理：找到唯一的 FPR
    unique_fpr, unique_indices = np.unique(fpr, return_index=True)
    unique_tpr = tpr[unique_indices]  # 保证对应的 TPR 也正确匹配

    # 平滑ROC曲线
    fpr_smooth = np.linspace(0, 1, 100)  # 生成100个均匀点
    tpr_interp = interp1d(unique_fpr, unique_tpr, kind='cubic', fill_value='extrapolate')(fpr_smooth)

    # 绘制平滑后的ROC曲线
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_smooth, tpr_interp, color='darkorange', linestyle='-', linewidth=2,
             label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)  # 参考线
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    print("ROC曲线已绘制，AUC:", roc_auc)
    return roc_auc


def save_metrics(report, roc_auc, final_train_loss, final_val_loss, final_val_acc, final_test_acc,
                 filename='metrics_report.csv'):
    # 将分类报告转换为 DataFrame
    report_df = pd.DataFrame(report).transpose()

    # 添加 ROC AUC 列
    report_df['ROC AUC'] = pd.Series([roc_auc] * len(report_df))

    # 添加最终的损失和准确率信息
    summary_df = pd.DataFrame({
        'Metric': ['Final Train Loss', 'Final Test Loss', 'Final Test Loss', 'Final Test Acc'],
        'Value': [final_train_loss, final_val_loss, final_val_acc, final_test_acc]
    })

    # 将分类报告和摘要信息合并
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        report_df.to_csv(f)
        f.write('\n')  # 添加一个空行以分隔
        summary_df.to_csv(f, index=False)

    print(f"指标报告已保存为 '{filename}'")


def main():
    # 设置随机种子
    set_seed(42)

    # 加载并预处理数据
    x_train, x_test, y_train, y_test, edge_train, edge_test = load_and_preprocess_data("39节点（中等2000）.csv")
    train_loader, test_loader = create_data_loaders(x_train, x_test, y_train, y_test)

    # 计算类别权重
    class_weights = calculate_class_weights(y_train)
    print(f"Class Weights: {class_weights}")

    # 检查是否有NaN或Inf的class_weights
    if torch.isnan(class_weights).any() or torch.isinf(class_weights).any():
        print("警告: 类别权重中包含NaN或Inf。请检查数据集中的标签分布。")
        class_weights = torch.ones_like(class_weights)

    # 初始化ECN和Swin Transformer模型
    ecn_model = ECN(in_channels=4, out_channels=64).to(device)
    swin_model = SwimTransformer(
        in_channels=1, num_classes=39, embed_dim=64,
        depths=(2, 4, 2, 2),
        num_heads=(2, 2,4, 4),
        window_size=7,
        mlp_ratio=3.0
    ).to(device)

    # 初始化并联的组合模型
    model = ECN_SwinTransformer(ecn_model, swin_model).to(device)

    # 定义损失函数和优化器
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)  # 使用类别权重
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3, verbose=True)

    # 训练和评估模型
    train_losses = []
    test_losses = []
    test_accuracies = []
    train_times = []
    test_times = []
    num_epochs =8

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        train_loss, train_time = train(model, train_loader, criterion, optimizer, edge_index, edge_train, epoch,
                                       num_epochs)
        train_times.append(train_time)

        if torch.isnan(torch.tensor(train_loss)):
            print("训练损失为NaN，停止训练。")
            break

        test_loss, test_acc, test_report, _, _, test_time = evaluate(
            model, test_loader, criterion, edge_index, return_report=True
        )
        test_times.append(test_time)

        # 提取测试精度、召回率和F1-score
        precision = test_report['weighted avg']['precision']
        recall = test_report['weighted avg']['recall']
        f1_score = test_report['weighted avg']['f1-score']

        print(f"Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, \
                  Test Acc: {test_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1_score:.4f}")

        scheduler.step(test_loss)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

    # 输出平均训练和测试时间
    avg_train_time = sum(train_times) / len(train_times)
    avg_test_time = sum(test_times) / len(test_times)
    print(f'Average Training Time per Epoch: {avg_train_time:.2f}s')
    print(f'Average Testing Time per Epoch: {avg_test_time:.2f}s')

    # 绘制损失曲线
    plot_loss(train_losses, test_losses)

    # 在训练结束后输出最终的分类报告
    print("\nFinal Evaluation on the Test Set:")
    final_loss, final_acc, final_report, all_targets_excl, all_preds_excl, final_test_time = evaluate(
        model, test_loader, criterion, edge_index, return_report=True
    )
    print(f'Final Test Accuracy: {final_acc:.4f}')
    print(f'Final Testing Time: {final_test_time:.2f}s')
    # 打印分类报告
    print(classification_report(all_targets_excl, all_preds_excl,
                                target_names=[f'Node {i + 1}' for i in range(39) if i != 30], digits=3,
                                zero_division=1))

    # 计算模型输出的概率
    model.eval()
    all_outputs = []
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            output = model(data, edge_index)
            sigmoid_output = torch.sigmoid(output).cpu().numpy()
            all_outputs.append(sigmoid_output)
    all_outputs = np.concatenate(all_outputs)
    all_outputs_excl = np.delete(all_outputs, 30, axis=1)

    # 计算ROC AUC
    roc_auc = plot_roc(all_targets_excl, all_outputs_excl)

    final_train_loss = train_losses[-1] if train_losses else None
    final_test_loss = test_losses[-1] if test_losses else None
    final_test_acc = test_accuracies[-1] if test_accuracies else None

    # 保存报告和指标
    save_metrics(
        final_report,
        roc_auc,
        final_train_loss,
        final_test_loss,
        final_test_acc,
        final_acc,
        filename='metrics_report.csv'
    )

if __name__ == "__main__":
    main()