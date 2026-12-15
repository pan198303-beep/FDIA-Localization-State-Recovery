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
import os

# 导入模型
from model.modelsEST300 import ECN, SwimTransformer, ECN_SwinTransformer
from model.noise118 import NoiseProcessor118

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
==================== 超参数与路径配置 ====================
"""
# 随机种子
SEED = 42

# 数据文件名（相对脚本目录）
DATA_FILE_NAME = "300弱-12000.csv"

# 加噪参数
ENABLE_NOISE = False
VOLTAGE_SNR = 50  # dB
POWER_SNR = 25    # dB

# 训练参数
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 40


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



# 定义实际的118节点系统边索引
edges = [(31, 266), (266, 270), (266, 271), (266, 273), (270, 292), (270, 293), (270, 294), (270, 295), (270, 296), (271, 272), (271, 268), (271, 268), (273, 267), (273, 267), (267, 274), (274, 276), (274, 275), (267, 277), (276, 278), (276, 279), (272, 297), (272, 298), (272, 268), (268, 280), (268, 281), (268, 282), (268, 291), (291, 269), (269, 288), (269, 289), (269, 290), (268, 283), (268, 284), (268, 285), (268, 286), (268, 287), (273, 299), (294, 300), (1, 5), (2, 6), (2, 8), (3, 7), (3, 18), (3, 129), (4, 16), (5, 9), (7, 12), (7, 110), (8, 11), (8, 14), (9, 11), (11, 13), (12, 20), (13, 19), (14, 15), (15, 31), 
(15, 74), (15, 75), (16, 36), (18, 20), (18, 72), (19, 21), (19, 26), (20, 23), (21, 22), (22, 24), (23, 231), (24, 25), (25, 26), (25, 232), (27, 28), (27, 32), (27, 34), (27, 35), (28, 36), (29, 60), (29, 63), (29, 64), (30, 73), (31, 32), (31, 34), (31, 35), (31, 43), (31, 74), (31, 75), (32, 35), (32, 37), (33, 36), (34, 42), (35, 36), (35, 43), (35, 44), (36, 40), (37, 38), (37, 42), (37, 46), (38, 41), (38, 47), (39, 52), (39, 62), (40, 68), (41, 61), (41, 92), (42, 87), (43, 44), (44, 45), (45, 48), (46, 47), (47, 48), (48, 49), (49, 50), (49, 55), (50, 51), (51, 53), (52, 54), (54, 56), (54, 123), (55, 236), (57, 190), (57, 66), (58, 59), (58, 237), (59, 60), (59, 61), (60, 64), (60, 238), (61, 63), (61, 66), (62, 73), (62, 240), (63, 64), (64, 65), (64, 67), (64, 239), (64, 241), (65, 66), (65, 69), (66, 190), (67, 190), (68, 173), (68, 174), (70, 71), (71, 72), (71, 234), (74, 76), (75, 77), (76, 78), (76, 
79), (77, 84), (77, 86), (78, 79), (79, 82), (79, 83), (79, 84), (80, 82), (80, 83), (81, 87), (81, 88), (81, 89), (81, 90), (82, 83), (83, 85), (84, 86), 
(85, 88), (85, 233), (86, 87), (86, 90), (88, 235), (89, 90), (89, 92), (89, 93), (90, 91), (91, 93), (94, 101), (95, 99), (96, 97), (97, 98), (97, 245), (245, 99), (97, 100), (98, 99), (98, 100), (101, 102), (101, 104), (102, 103), (102, 104), (104, 105), (105, 106), (105, 108), (105, 111), (105, 136), (105, 137), (105, 148), (106, 107), (106, 113), (106, 147), (107, 109), (107, 112), (108, 109), (108, 112), (109, 111), (109, 130), (109, 146), (109, 147), (112, 116), (112, 147), (112, 148), (112, 150), (113, 114), (113, 163), (114, 115), (115, 116), (115, 131), (116, 119), (116, 160), (116, 165), (116, 167), (118, 151), (119, 120), (119, 121), (119, 124), (119, 125), (119, 126), (119, 161), (120, 125), (121, 122), (122, 124), (122, 128), (124, 125), (124, 128), (125, 126), (127, 157), (127, 158), (131, 132), (132, 140), (133, 135), (133, 162), (134, 140), (136, 138), (137, 138), (137, 139), (141, 143), (141, 144), (142, 143), (144, 145), (146, 148), (151, 152), (151, 153), (152, 153), (152, 154), (152, 155), (154, 155), (154, 158), (155, 156), (156, 157), (157, 158), 
(157, 159), (160, 117), (160, 166), (163, 164), (165, 167), (166, 167), (167, 117), (168, 187), (168, 188), (169, 210), (169, 219), (170, 171), (171, 204), (172, 184), (172, 187), (173, 198), (173, 242), (174, 198), (175, 176), (175, 189), (176, 177), (176, 190), (177, 181), (177, 182), (177, 189), (177, 190), (178, 179), (178, 189), (179, 189), (180, 183), (182, 190), (183, 184), (184, 185), (185, 186), (185, 187), (191, 194), (192, 193), (193, 194), (193, 221), (194, 195), (195, 196), (196, 197), (196, 198), (196, 199), (198, 216), (199, 197), (199, 200), (199, 217), (200, 202), (201, 216), (203, 204), (203, 205), (204, 170), (205, 210), (206, 210), (207, 208), (207, 210), (207, 213), (208, 169), (210, 211), (210, 216), (211, 212), (213, 214), (213, 216), (214, 217), (220, 216), (219, 230), (221, 224), (221, 226), (222, 223), (222, 224), (223, 225), (224, 225), (224, 226), (225, 226), (226, 227), (227, 228), (228, 
229), (3, 1), (3, 2), (3, 4), (7, 5), (7, 6), (10, 11), (12, 10), (15, 17), (16, 15), (20, 19), (23, 22), (30, 29), (39, 38), (39, 40), (54, 53), (55, 56), (61, 62), (68, 73), (70, 81), (71, 83), (72, 78), (93, 186), (95, 103), (100, 94), (101, 136), (109, 110), (109, 129), (111, 149), (120, 153), (121, 154), (122, 123), (122, 127), (124, 159), (130, 149), (132, 162), (134, 135), (138, 96), (139, 103), (142, 116), (143, 134), (161, 118), (168, 189), (172, 175), (174, 191), (179, 227), (180, 57), (181, 190), (183, 246), (188, 177), (190, 191), (197, 198), (202, 203), (208, 209), (213, 215), (217, 218), (175, 246), (98, 243), (99, 244), (248, 2), (249, 3), (260, 53), (261, 54), (265, 145), (254, 23), (247, 1), (263, 109), (250, 11), (253, 22), (257, 43), (264, 118), 
(251, 12), (252, 17), (255, 33), (259, 49), (256, 38), (258, 48), (262, 59)]



# 将边转换为edge_index张量
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() - 1  # PyG中的索引是从0开始的
edge_index = edge_index.to(device)  # 确保edge_index在GPU上


def load_and_preprocess_data(file_path, voltage_snr=50, power_snr=25, enable_noise=True):
    df = pd.read_csv(file_path)

    # 使用噪声处理器生成节点与边特征（与 DGCN+BiGRU 一致的切片与加噪逻辑）
    noise_processor = NoiseProcessor118(
        voltage_snr=voltage_snr,
        power_snr=power_snr,
        enable_noise=enable_noise
    )
    processed = noise_processor.add_noise_to_power_system_data(df)
    X = processed['X_nodes']           # shape: [num_samples, 472]
    edge_features = processed['X_edges']  # shape: [num_samples, 744]
    print(f"加噪后节点特征形状: {X.shape}, 边特征形状: {edge_features.shape}")

    # 标准化节点和边特征
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    edge_features = scaler.fit_transform(edge_features)

    X_res = torch.tensor(X, dtype=torch.float)
    edge_features_res = torch.tensor(edge_features, dtype=torch.float)

    total_elements = X_res.shape[1]
    remainder = total_elements % 300

    if remainder != 0:
        # 计算需要填充的列数
        padding_size = 300 - remainder
        X_res = torch.cat([X_res, torch.zeros(X_res.size(0), padding_size)], dim=1)

    new_value = X_res.shape[1] // 300
    X_res = X_res.view(-1, 300, new_value).to(device)
    edge_features_res = edge_features_res.view(-1, 411, 4).to(device)  # 20条边，每条边4个特征

    # 提取多标签输出
    y_labels = np.zeros((df.shape[0], 300))
    # 攻击节点的列索引（已向后移动3列）
    for col in [2847, 2848, 2849]:
        for idx, node_idx in enumerate(df.values[:, col]):
            if node_idx != 0:
                try:
                    node_idx_int = int(node_idx)
                    if 1 <= node_idx_int <= 300:
                        y_labels[idx, node_idx_int - 1] = 1  # 将相应节点的位置置为1
                    else:
                        print(f"警告: 节点索引超出范围: {node_idx} 在行 {idx}")
                except ValueError:
                    print(f"警告: 无效的节点索引: {node_idx} 在行 {idx}")

    # 确保松弛母线（节点69）不会有任何攻击标记
    y_labels[:, 0] = 0  # 节点69的索引是68（0-based）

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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

    # 排除松弛母线（节点69，索引68）
    all_preds_excl = np.delete(all_preds, 0, axis=1)
    all_targets_excl = np.delete(all_targets, 0, axis=1)

    # 计算准确率（不包括节点69）
    accuracy = accuracy_score(all_targets_excl, all_preds_excl)

    if return_report:
        # 生成不包括节点69的标签名称
        target_names = [f'Node {i + 1}' for i in range(300) if i != 0]
        report = classification_report(
            all_targets_excl, all_preds_excl, digits=3, zero_division=1,
            target_names=target_names, output_dict=True
        )
        return total_loss / len(
            loader.dataset), accuracy, report, all_targets_excl, all_preds_excl, elapsed_time  # 返回测试时间
    else:
        return total_loss / len(loader.dataset), accuracy, elapsed_time  # 返回测试时间



def plot_loss(train_losses, test_losses):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.plot(epochs, test_losses, label='Test Loss')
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


def save_metrics(report, roc_auc, final_train_loss, final_test_loss, final_val_acc, final_test_acc,
                 filename='metrics_report.csv'):
    # 将分类报告转换为 DataFrame
    report_df = pd.DataFrame(report).transpose()

    # 添加 ROC AUC 列
    report_df['ROC AUC'] = pd.Series([roc_auc] * len(report_df))

    # 添加最终的损失和准确率信息
    summary_df = pd.DataFrame({
        'Metric': ['Final Train Loss', 'Final Test Loss', 'Final Test Loss', 'Final Test Acc'],
        'Value': [final_train_loss, final_test_loss, final_test_acc, final_test_acc]
    })

    # 将分类报告和摘要信息合并
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        report_df.to_csv(f)
        f.write('\n')  # 添加一个空行以分隔
        summary_df.to_csv(f, index=False)

    print(f"指标报告已保存为 '{filename}'")


def main():
    # 设置随机种子
    set_seed(SEED)

    # 计算数据文件的相对路径（基于脚本所在目录）
    data_file_path = os.path.join(os.path.dirname(__file__), DATA_FILE_NAME)

    # 加载并预处理数据（按配置开关与SNR）
    x_train, x_test, y_train, y_test, edge_train, edge_test = load_and_preprocess_data(
        data_file_path,
        voltage_snr=VOLTAGE_SNR,
        power_snr=POWER_SNR,
        enable_noise=ENABLE_NOISE
    )
    train_loader, test_loader = create_data_loaders(x_train, x_test, y_train, y_test, batch_size=BATCH_SIZE)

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
        in_channels=1, num_classes=300, embed_dim=64,
        depths=(2, 2, 2, 2),
        num_heads=(2, 2, 2, 2),
        window_size=7,
        mlp_ratio=3.0
    ).to(device)

    # 初始化并联的组合模型
    model = ECN_SwinTransformer(ecn_model, swin_model).to(device)

    # 定义损失函数和优化器
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)  # 使用类别权重
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3, verbose=True)

    # 训练和评估模型
    train_losses = []
    test_losses = []
    test_accuracies = []
    train_times = []
    test_times = []
    num_epochs = NUM_EPOCHS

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
                                target_names=[f'Node {i + 1}' for i in range(300) if i != 0], digits=3,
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
    all_outputs_excl = np.delete(all_outputs, 0, axis=1)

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