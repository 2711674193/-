import json
import sys

import numpy as np
import torch
import joblib
import argparse
import matplotlib
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from pathlib import Path
from argparse import Namespace
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

from models.vgg3d import VGG3D
from data.dataset import MRIDataset
from models.resnet3d import ResNet3D
from models.swinunet3d import SwinUnet3D


def parse_arguments() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet3d', choices=['vgg3d', 'resnet3d', 'swinunet3d'])
    parser.add_argument('--classifier', type=str, default='lr', choices=['lr', 'rf', 'svm'])
    parser.add_argument('--model_weight', type=str, default='resnet3d_best_validation_accuracy_0.91.pth')
    parser.add_argument('--classifier_weight', type=str, default='resnet3d_rf_0.91.joblib')
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    args = parser.parse_args()

    return args


def main() -> None:
    # =========================
    # Step1：加载数据集
    # =========================

    train_dataset = MRIDataset(
        root_dir=root_dir,
        mode='train'
    )
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # =========================
    # Step2：加载模型和分类器
    # =========================

    if args.model == 'vgg3d':
        model = VGG3D(
            type='vgg11'  # ['vgg11', 'vgg13', 'vgg16', 'vgg19']
        ).to(device)
    elif args.model == 'resnet3d':
        model = ResNet3D(
            type='resnet18'  # ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnet200']
        ).to(device)
    elif args.model == 'swinunet3d':
        model = SwinUnet3D(
            window_size=[4, 4, 4]  # [4, 4, 4]
        ).to(device)
    else:
        raise Exception
    model.load_state_dict(torch.load(model_weight_path, weights_only=True))
    # 替换分类头为恒等映射
    model.classifier = nn.Identity()
    # 冻结所有层的参数
    for param in model.parameters():
        param.requires_grad = False
    model.to(device)

    classifier = joblib.load(str(classifier_weight_path))

    # =========================
    # Step3：提取特征
    # =========================

    train_features = []
    train_labels = []

    with torch.no_grad():
        model.eval()

        for batch_index, batch_data in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
            inputs, targets = batch_data
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)

            train_features.append(outputs.cpu())
            train_labels.append(targets.cpu())

    train_features = torch.cat(train_features).numpy()
    train_labels = torch.cat(train_labels).numpy()

    # =========================
    # Step4：测试分类器
    # =========================

    result_dict = {}
    result_dict['model'] = args.model
    result_dict['classifier'] = args.classifier

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    pred_labels = classifier.predict(train_features)

    pred_classes = []
    for pred_label in pred_labels:
        pred_classes.append(classes[pred_label])
    print(f'预测类别：\n{str(pred_classes)}')

    train_classes = []
    for train_label in train_labels:
        train_classes.append(classes[train_label])
    print(f'真实类别：\n{str(train_classes)}')

    train_classification_report = classification_report(train_labels, pred_labels)
    result_dict['classification_report'] = str(train_classification_report)
    print(f'分类报告：\n{str(train_classification_report)}')

    train_confusion_matrix = confusion_matrix(train_labels, pred_labels)
    result_dict['confusion_matrix'] = str(train_confusion_matrix)
    print(f'混淆矩阵：\n{str(train_confusion_matrix)}')

    plt.matshow(train_confusion_matrix)
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(str(confusion_matrix_figure_path), bbox_inches='tight', dpi=300)
    plt.show()

    # MCIc 0
    # MCInc 1
    TP = train_confusion_matrix[0][0]
    FN = train_confusion_matrix[0][1]
    FP = train_confusion_matrix[1][0]
    TN = train_confusion_matrix[1][1]
    accuracy = (TP + TN) / (TP + FN + FP + TN)
    sensitivity = TP / (TP + FN)
    specificity = TN / (TN + FP)
    FPR = FP / (FP + TN)
    FNR = FN / (TP + FN)
    result_dict['TP'] = str(TP)
    print(f'真阳性（TP）：{TP}')
    result_dict['FN'] = str(FN)
    print(f'假阴性（FN）：{FN}')
    result_dict['FP'] = str(FP)
    print(f'假阳性（FP）：{FP}')
    result_dict['TN'] = str(TN)
    print(f'真阴性（TN）：{TN}')
    result_dict['Accuracy'] = str(accuracy)
    print(f'准确率（Accuracy）：{accuracy}')
    result_dict['Sensitivity'] = str(sensitivity)
    print(f'敏感性（Sensitivity）：{sensitivity}')
    result_dict['Specificity'] = str(specificity)
    print(f'特异性（Specificity）：{specificity}')
    result_dict['FPR'] = str(FPR)
    print(f'假阳性率（FPR）：{FPR}')
    result_dict['FNR'] = str(FNR)
    print(f'假阴性率（FNR）：{FNR}')

    pred_probs = classifier.predict_proba(train_features)
    print(f'预测概率：\n{str(pred_probs)}')
    fpr, tpr, thresholds = roc_curve(train_labels, pred_probs[:, 1])
    roc_auc = auc(fpr, tpr)  # 计算 ROC 的 AUC
    result_dict['AUC'] = str(roc_auc)
    print(f'AUC：{roc_auc}')
    plt.title('AUC-ROC')
    plt.plot(fpr, tpr, marker='.', label='AUC = %0.2f' % roc_auc)
    plt.legend(loc='lower right')
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.savefig(str(auc_roc_figure_path), bbox_inches='tight', dpi=300)
    plt.show()

    with open(str(result_path), mode='w', encoding='utf-8') as file:
        json.dump(result_dict, file, ensure_ascii=False, indent=2)

    test_mlp = False
    if test_mlp:
        if args.model == 'vgg3d':
            model = VGG3D(
                type='vgg11'  # ['vgg11', 'vgg13', 'vgg16', 'vgg19']
            ).to(device)
        elif args.model == 'resnet3d':
            model = ResNet3D(
                type='resnet18'  # ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnet200']
            ).to(device)
        elif args.model == 'swinunet3d':
            model = SwinUnet3D(
                window_size=[4, 4, 4]  # [4, 4, 4]
            ).to(device)
        else:
            raise Exception
        model.load_state_dict(torch.load(model_weight_path, weights_only=True))
        # 冻结所有层的参数
        for param in model.parameters():
            param.requires_grad = False
        model.to(device)

        from torchnet import meter

        with torch.no_grad():
            model.eval()

            test_confusion_matrix = meter.ConfusionMeter(k=2)
            for batch_index, batch_data in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
                inputs, targets = batch_data
                inputs, targets = inputs.to(device), targets.to(device)

                outputs = model(inputs)

                test_confusion_matrix.add(outputs.detach(), targets.detach())

                outputs_probabilities = torch.nn.functional.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs_probabilities.data, dim=1)
                predicted_index = predicted.cpu().data.numpy()[0]
                predicted_label = classes[predicted_index]
                print(predicted_label)

        test_accuracy = 100. * (test_confusion_matrix.value()[0][0] + test_confusion_matrix.value()[1][1]) / (test_confusion_matrix.value().sum())

        print(f'Test Confusion Matrix: {str(test_confusion_matrix.value())}')
        print(f'Test Accuracy: {str(test_accuracy)}')


if __name__ == '__main__':
    args = parse_arguments()

    matplotlib.use('TkAgg')

    root_dir = Path(__file__).parent / Path('data') / Path('train')
    weight_dir = Path(__file__).parent / Path('weights')
    model_weight_path = weight_dir / Path(args.model_weight)
    classifier_weight_path = weight_dir / Path(args.classifier_weight)
    result_dir = Path(__file__).parent / Path('results')

    result_path = result_dir / Path(f'{args.model}_{args.classifier}_result.json')
    confusion_matrix_figure_path = result_dir / Path(f'{args.model}_{args.classifier}_confusion_matrix.png')
    auc_roc_figure_path = result_dir / Path(f'{args.model}_{args.classifier}_auc_roc.png')

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    classes = ['MCIc', 'MCInc']

    main()
