"""
产生比赛结果专用
"""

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
    parser.add_argument('--classifier', type=str, default='rf', choices=['lr', 'rf', 'svm'])
    parser.add_argument('--model_weight', type=str, default='resnet3d_best_validation_loss_0.89.pth')
    parser.add_argument('--classifier_weight', type=str, default='resnet3d_rf_0.89.joblib')
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    args = parser.parse_args()

    return args


def main() -> None:
    # =========================
    # Step1：加载数据集
    # =========================

    test_dataset = MRIDataset(
        root_dir=root_dir,
        mode='test'
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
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

    test_features = []

    with torch.no_grad():
        model.eval()

        for batch_index, batch_data in tqdm(enumerate(test_dataloader), total=len(test_dataloader)):
            inputs = batch_data
            inputs = inputs.to(device)

            outputs = model(inputs)

            test_features.append(outputs.cpu())

    test_features = torch.cat(test_features).numpy()

    # =========================
    # Step4：测试分类器
    # =========================

    scaler = StandardScaler()
    test_features = scaler.fit_transform(test_features)
    pred_labels = classifier.predict(test_features)
    print(f'预测标签：\n{str(pred_labels)}')

    pred_classes = []
    for pred_label in pred_labels:
        pred_classes.append(classes[pred_label])
    print(f'预测类别：\n{str(pred_classes)}')


if __name__ == '__main__':
    args = parse_arguments()

    matplotlib.use('TkAgg')

    root_dir = Path(__file__).parent / Path('data') / Path('test')
    weight_dir = Path(__file__).parent / Path('weights')
    model_weight_path = weight_dir / Path(args.model_weight)
    classifier_weight_path = weight_dir / Path(args.classifier_weight)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    classes = ['MCIc', 'MCInc']

    main()
