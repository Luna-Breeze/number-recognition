
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import sklearn

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子，确保结果可重现
torch.manual_seed(42)
np.random.seed(42)

print("PyTorch版本:", torch.__version__)
print("CUDA是否可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA设备:", torch.cuda.get_device_name(0))
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print("使用设备:", device)

# 定义数据预处理变换
transform_train = transforms.Compose([
    transforms.ToTensor(),  # 转换为张量，并归一化到[0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST数据集的均值和标准差
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 可选：添加数据增强
transform_train_augmented = transforms.Compose([
    transforms.RandomRotation(10),  # 随机旋转±10度
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 随机平移
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

print("数据预处理变换定义完成")

# 下载并加载MNIST数据集
print("正在下载MNIST数据集...")
mnist_url = "https://mirrors.aliyun.com/pytorch/tutorial-assets/mnist/"
# 训练集
train_dataset = torchvision.datasets.MNIST(
    root='./data_mnist',
    train=True,
    download=True,
    transform=transform_train
)

# 测试集
test_dataset = torchvision.datasets.MNIST(
    root='./data_mnist',
    train=False,
    download=True,
    transform=transform_test
)

# 创建数据加载器
batch_size = 64
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2
)

print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")
print(f"批次大小: {batch_size}")
print(f"训练批次数: {len(train_loader)}")
print(f"测试批次数: {len(test_loader)}")


# 可视化MNIST数据集样本
def visualize_mnist_samples(dataset, num_samples=16):
    """可视化MNIST数据集样本"""
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.ravel()

    for i in range(num_samples):
        image, label = dataset[i]

        # 反归一化图像用于显示
        image = image.squeeze().numpy()
        image = (image * 0.3081) + 0.1307  # 反归一化
        image = np.clip(image, 0, 1)  # 确保值在[0,1]范围内

        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'Label: {label}', fontsize=12)
        axes[i].axis('off')

    plt.suptitle('MNIST Dataset Samples', fontsize=16)
    plt.tight_layout()
    plt.show()


# 显示训练集样本
print("训练集样本:")
visualize_mnist_samples(train_dataset, 16)


class MNISTCNN(nn.Module):
    """MNIST手写数字识别的CNN模型"""

    def __init__(self, num_classes=10):
        super(MNISTCNN, self).__init__()

        # 第一个卷积块
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)

        # 第二个卷积块
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.25)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 512)  # 28x28 -> 14x14 -> 7x7
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # 第一个卷积块
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # 第二个卷积块
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout3(x)
        x = self.fc2(x)

        return x


# 创建模型实例
model = MNISTCNN(num_classes=10).to(device)


# 计算模型参数量
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


total_params = count_parameters(model)
print(f"模型总参数量: {total_params:,}")
print(f"模型架构:")
print(model)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)


# 训练函数
def train_model(model, train_loader, test_loader, epochs=10):
    """训练模型"""
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [训练]')
        for batch_idx, (data, target) in enumerate(train_pbar):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            train_correct += pred.eq(target.view_as(pred)).sum().item()
            train_total += target.size(0)

            # 更新进度条
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * train_correct / train_total:.2f}%'
            })

        # 测试阶段
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            test_pbar = tqdm(test_loader, desc=f'Epoch {epoch + 1}/{epochs} [测试]')
            for data, target in test_pbar:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                test_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                test_correct += pred.eq(target.view_as(pred)).sum().item()
                test_total += target.size(0)

                test_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * test_correct / test_total:.2f}%'
                })

        # 计算平均损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)
        train_acc = 100. * train_correct / train_total
        test_acc = 100. * test_correct / test_total

        train_losses.append(avg_train_loss)
        train_accuracies.append(train_acc)
        test_losses.append(avg_test_loss)
        test_accuracies.append(test_acc)

        # 更新学习率
        scheduler.step()

        print(f'Epoch {epoch + 1:2d}: '
              f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
              f'Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.2f}%, '
              f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

    return train_losses, train_accuracies, test_losses, test_accuracies


print("开始训练模型...")

epochs = 10
train_losses, train_accuracies, test_losses, test_accuracies = train_model(
    model, train_loader, test_loader, epochs
)

print("训练完成！")
print(f"最终训练准确率: {train_accuracies[-1]:.2f}%")
print(f"最终测试准确率: {test_accuracies[-1]:.2f}%")


def plot_training_history(train_losses, train_accuracies, test_losses, test_accuracies):
    """绘制训练历史"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    ax1.plot(train_losses, label='Train Loss', color='blue', linewidth=2)
    ax1.plot(test_losses, label='Test Loss', color='red', linewidth=2)
    ax1.set_title('Training and Test Loss', fontsize=14)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 准确率曲线
    ax2.plot(train_accuracies, label='Train Accuracy', color='blue', linewidth=2)
    ax2.plot(test_accuracies, label='Test Accuracy', color='red', linewidth=2)
    ax2.set_title('Training and Test Accuracy', fontsize=14)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# 绘制训练历史
plot_training_history(train_losses, train_accuracies, test_losses, test_accuracies)


def generate_confusion_matrix(model, test_loader, device):
    """生成混淆矩阵"""
    from sklearn.metrics import confusion_matrix, classification_report

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='生成混淆矩阵'):
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    # 生成混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10))
    plt.title('混淆矩阵', fontsize=16)
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.show()

    # 打印分类报告
    print("分类报告:")
    print(classification_report(all_labels, all_preds, target_names=[str(i) for i in range(10)]))

    return cm


# 生成混淆矩阵
confusion_matrix = generate_confusion_matrix(model, test_loader, device)


def visualize_misclassified_samples(model, test_loader, device, num_samples=16):
    """可视化预测错误的样本"""
    model.eval()
    misclassified_samples = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)

            # 找到预测错误的样本
            misclassified_mask = pred != target
            if misclassified_mask.any():
                misclassified_data = data[misclassified_mask]
                misclassified_targets = target[misclassified_mask]
                misclassified_preds = pred[misclassified_mask]

                for i in range(len(misclassified_data)):
                    misclassified_samples.append((
                        misclassified_data[i].cpu(),
                        misclassified_targets[i].cpu().item(),
                        misclassified_preds[i].cpu().item()
                    ))

                    if len(misclassified_samples) >= num_samples:
                        break

            if len(misclassified_samples) >= num_samples:
                break

    # 绘制错误分类的样本
    if misclassified_samples:
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()

        for i, (image, true_label, pred_label) in enumerate(misclassified_samples[:num_samples]):
            # 反归一化图像
            image = image.squeeze().numpy()
            image = (image * 0.3081) + 0.1307
            image = np.clip(image, 0, 1)

            axes[i].imshow(image, cmap='gray')
            axes[i].set_title(f'真实: {true_label}, 预测: {pred_label}',
                              color='red' if true_label != pred_label else 'green')
            axes[i].axis('off')

        # 隐藏多余的子图
        for i in range(len(misclassified_samples), len(axes)):
            axes[i].axis('off')

        plt.suptitle('预测错误的样本', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("没有找到预测错误的样本！")


# 可视化错误分类的样本
visualize_misclassified_samples(model, test_loader, device, 16)


def predict_custom_images(model, data_dir, device):
    """对自定义图像进行预测"""
    # 获取所有图像文件
    image_files = [f for f in os.listdir(data_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()

    if not image_files:
        print(f"在 {data_dir} 中没有找到图像文件！")
        return

    print(f"找到 {len(image_files)} 张图像")

    # 定义图像预处理变换（与训练时保持一致）
    transform = transforms.Compose([
        transforms.Resize((28, 28)),  # 调整到28x28
        transforms.Grayscale(),  # 转换为灰度图
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST归一化参数
    ])

    model.eval()
    predictions = []
    confidences = []
    all_probabilities = []

    with torch.no_grad():
        for img_file in image_files:
            img_path = os.path.join(data_dir, img_file)

            # 加载和预处理图像
            try:
                image = Image.open(img_path)
                image_tensor = transform(image).unsqueeze(0).to(device)

                # 预测
                output = model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, prediction = torch.max(probabilities, 1)

                predictions.append(prediction.item())
                confidences.append(confidence.item())
                all_probabilities.append(probabilities.cpu().numpy()[0])

                print(f"{img_file}: 预测数字 = {prediction.item()}, 置信度 = {confidence.item():.3f}")

            except Exception as e:
                print(f"处理 {img_file} 时出错: {e}")
                predictions.append(-1)  # 标记为错误
                confidences.append(0.0)
                all_probabilities.append([0.0] * 10)

    return image_files, predictions, confidences, all_probabilities


# 对data文件夹中的图像进行预测
print("开始对data文件夹中的图像进行预测...")
print("=" * 50)

data_dir = "data"
image_files, predictions, confidences, all_probabilities = predict_custom_images(model, data_dir, device)


def visualize_custom_predictions(image_files, predictions, confidences, data_dir):
    """可视化自定义图像的预测结果"""
    num_images = len(image_files)
    cols = min(4, num_images)
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    else:
        axes = axes.flatten()

    for i, (img_file, pred, conf) in enumerate(zip(image_files, predictions, confidences)):
        if pred == -1:  # 跳过错误的图像
            continue

        img_path = os.path.join(data_dir, img_file)

        # 加载原始图像
        original_image = Image.open(img_path)

        # 显示图像
        axes[i].imshow(original_image, cmap='gray')
        axes[i].set_title(f'{img_file}   预测: {pred}   置信度: {conf:.3f}',
                          fontsize=10, color='green' if conf > 0.8 else 'orange')
        axes[i].axis('off')

    # 隐藏多余的子图
    for i in range(len(image_files), len(axes)):
        axes[i].axis('off')

    plt.suptitle('自定义图像预测结果', fontsize=16)
    plt.tight_layout()
    plt.show()


# 可视化预测结果
if image_files:
    visualize_custom_predictions(image_files, predictions, confidences, data_dir)


def plot_probability_distributions(image_files, all_probabilities, data_dir):
    """绘制每张图像的概率分布"""
    num_images = len(image_files)
    cols = min(4, num_images)
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    else:
        axes = axes.flatten()

    for i, (img_file, probs) in enumerate(zip(image_files, all_probabilities)):
        if probs[0] == 0.0:  # 跳过错误的图像
            continue

        # 绘制概率分布柱状图
        digits = list(range(10))
        bars = axes[i].bar(digits, probs, color='skyblue', edgecolor='navy', alpha=0.7)

        # 高亮最高概率的预测
        max_prob_idx = np.argmax(probs)
        bars[max_prob_idx].set_color('red')
        bars[max_prob_idx].set_alpha(1.0)

        axes[i].set_title(f'{img_file}  预测: {max_prob_idx}', fontsize=10)
        axes[i].set_xlabel('数字')
        axes[i].set_ylabel('概率')
        axes[i].set_xticks(digits)
        axes[i].grid(True, alpha=0.3)

    # 隐藏多余的子图
    for i in range(len(image_files), len(axes)):
        axes[i].axis('off')

    plt.suptitle('预测概率分布', fontsize=16)
    plt.tight_layout()
    plt.show()


# 绘制概率分布
if image_files and all_probabilities:
    plot_probability_distributions(image_files, all_probabilities, data_dir)


def plot_probability_distributions(image_files, all_probabilities, data_dir):
    """绘制每张图像的概率分布"""
    num_images = len(image_files)
    cols = min(4, num_images)
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    else:
        axes = axes.flatten()

    for i, (img_file, probs) in enumerate(zip(image_files, all_probabilities)):
        if probs[0] == 0.0:  # 跳过错误的图像
            continue

        # 绘制概率分布柱状图
        digits = list(range(10))
        bars = axes[i].bar(digits, probs, color='skyblue', edgecolor='navy', alpha=0.7)

        # 高亮最高概率的预测
        max_prob_idx = np.argmax(probs)
        bars[max_prob_idx].set_color('red')
        bars[max_prob_idx].set_alpha(1.0)

        axes[i].set_title(f'{img_file}  预测: {max_prob_idx}', fontsize=10)
        axes[i].set_xlabel('数字')
        axes[i].set_ylabel('概率')
        axes[i].set_xticks(digits)
        axes[i].grid(True, alpha=0.3)

    # 隐藏多余的子图
    for i in range(len(image_files), len(axes)):
        axes[i].axis('off')

    plt.suptitle('预测概率分布', fontsize=16)
    plt.tight_layout()
    plt.show()


# 绘制概率分布
if image_files and all_probabilities:
    plot_probability_distributions(image_files, all_probabilities, data_dir)


# %%
# 保存模型
def save_model(model, filepath):
    """保存训练好的模型"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_architecture': 'MNISTCNN',
        'num_classes': 10,
        'input_size': (1, 28, 28)
    }, filepath)
    print(f"模型已保存到: {filepath}")


# 保存训练好的模型
model_save_path = "mnist_cnn_model.pth"
save_model(model, model_save_path)

# 推理结果总结
print("" + "=" * 50)
print("推理结果总结:")
print("=" * 50)

if image_files:
    valid_predictions = [p for p in predictions if p != -1]
    valid_confidences = [c for c in confidences if c != 0.0]

    if valid_predictions:
        print(f"成功预测图像数量: {len(valid_predictions)}")
        print(f"平均置信度: {np.mean(valid_confidences):.3f}")
        print(f"最高置信度: {np.max(valid_confidences):.3f}")
        print(f"最低置信度: {np.min(valid_confidences):.3f}")

        # 统计预测结果
        unique, counts = np.unique(valid_predictions, return_counts=True)
        print("预测结果统计:")
        for digit, count in zip(unique, counts):
            print(f"数字 {digit}: {count} 张图像")
    else:
        print("没有成功预测的图像")
else:
    print("没有找到图像文件")

print("🎉 手写数字识别实战案例完成！")
print("=" * 60)
print("📊 项目统计:")
print(f"   • 模型参数量: {total_params:,}")
print(f"   • 训练轮数: {epochs}")
print(f"   • 最终测试准确率: {test_accuracies[-1]:.2f}%")
print(f"   • 推理渔船船牌图像数量: {len([p for p in predictions if p != -1])}")
print("=" * 60)
print("📁 生成的文件:")
print("   • mnist_cnn_model.pth - 训练好的模型")
print("   • 各种可视化图表")
print("=" * 60)
print("🚀 下一步建议:")
print("   1. 尝试增加训练轮数提高准确率")
print("   2. 添加数据增强技术")
print("   3. 尝试更复杂的模型架构")
print("   4. 开发Web应用界面")
print("   5. 扩展到更多字符识别")
print("=" * 60)
print("感谢使用本实战案例！")
