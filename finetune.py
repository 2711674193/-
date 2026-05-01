import time
import torch
import joblib
import argparse
import numpy as np
import torch.nn as nn

from tqdm import tqdm
from pathlib import Path
from loguru import logger
from sklearn.svm import SVC
from argparse import Namespace
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

from models.vgg3d import VGG3D
from data.dataset import MRIDataset
from models.resnet3d import ResNet3D
from models.swinunet3d import SwinUnet3D


def parse_arguments() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet3d', choices=['vgg3d', 'resnet3d', 'swinunet3d'])
    parser.add_argument('--classifier', type=str, default='rf', choices=['lr', 'rf', 'svm'])
    parser.add_argument('--weight', type=str, default='resnet3d_best_validation_accuracy_25_05_08_13_52_11.pth')
    parser.add_argument('--batch_size', default=8, type=int)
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
    valid_dataset = MRIDataset(
        root_dir=root_dir,
        mode='valid'
    )
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    valid_dataloader = DataLoader(
        dataset=valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    logger.info(f'Setting Datasets')
    logger.info(f'Total Samples of Training Data: {len(train_dataset)}')
    logger.info(f'Total Samples of Validation Data: {len(valid_dataset)}')

    # =========================
    # Step2：加载模型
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

    logger.info(f'Setting 3D Model: {args.model}')
    logger.info(model)

    # =========================
    # Step3：提取特征
    # =========================

    train_features = []
    train_labels = []
    valid_features = []
    valid_labels = []

    with torch.no_grad():
        model.eval()

        for batch_index, batch_data in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
            inputs, targets = batch_data
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)

            train_features.append(outputs.cpu())
            train_labels.append(targets.cpu())

        for batch_index, batch_data in tqdm(enumerate(valid_dataloader), total=len(valid_dataloader)):
            inputs, targets = batch_data
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)

            valid_features.append(outputs.cpu())
            valid_labels.append(targets.cpu())

    train_features = torch.cat(train_features).numpy()
    train_labels = torch.cat(train_labels).numpy()
    valid_features = torch.cat(valid_features).numpy()
    valid_labels = torch.cat(valid_labels).numpy()

    # =========================
    # Step4：训练分类器
    # =========================
    if args.classifier == 'lr':
        classifier = LogisticRegression(
            penalty='l2',
            C=10,
            solver='liblinear',
            max_iter=1000
        )
    elif args.classifier == 'rf':
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='log2'
        )
    elif args.classifier == 'svm':
        classifier = SVC(
            C=1.0,
            gamma=0.01,
            probability=True
        )
    else:
        raise Exception

    # =========================
    # Step5：网格搜索最优参数
    # =========================

    skip_code = True
    if not skip_code:
        if args.classifier == 'lr':
            pipeline = Pipeline(
                steps=[
                    ('scaler', StandardScaler()),  # 标准化特征
                    ('lr', LogisticRegression(max_iter=1000, solver='liblinear'))  # LR分类器
                ]
            )
            parameters = {
                'lr__penalty': ('l1', 'l2'),
                'lr__C': (0.01, 0.1, 1, 10, 100),
            }
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameters,
                n_jobs=-1,
                scoring='accuracy'
            )
            grid_search.fit(train_features, train_labels)
            logger.info('Best score: %0.3f' % grid_search.best_score_)
            logger.info('Best parameters set:')
            best_parameters = grid_search.best_estimator_.get_params()
            for param_name in sorted(parameters.keys()):
                logger.info('t%s: %r' % (param_name, best_parameters[param_name]))
            predictions = grid_search.predict(valid_features)
            logger.info(classification_report(valid_labels, predictions))
            logger.info(confusion_matrix(valid_labels, predictions))
        elif args.classifier == 'rf':
            pipeline = Pipeline(
                steps=[
                    ('scaler', StandardScaler()),  # 标准化特征
                    ('rf', RandomForestClassifier(n_estimators=1000))  # RF分类器
                ]
            )
            parameters = {
                'rf__max_depth': [None, 10, 20, 30, 50],
                'rf__min_samples_split': [2, 5, 10],
                'rf__min_samples_leaf': [1, 2, 4],
                'rf__max_features': ['log2', 'sqrt']
            }
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameters,
                n_jobs=-1,
                scoring='accuracy'
            )
            grid_search.fit(train_features, train_labels)
            logger.info('Best score: %0.3f' % grid_search.best_score_)
            logger.info('Best parameters set:')
            best_parameters = grid_search.best_estimator_.get_params()
            for param_name in sorted(parameters.keys()):
                logger.info('t%s: %r' % (param_name, best_parameters[param_name]))
            predictions = grid_search.predict(valid_features)
            logger.info(classification_report(valid_labels, predictions))
            logger.info(confusion_matrix(valid_labels, predictions))
        elif args.classifier == 'svm':
            pipeline = Pipeline(
                steps=[
                    ('scaler', StandardScaler()),  # 标准化特征
                    ('svm', SVC())  # SVM 分类器
                ]
            )
            parameters = {
                'svm__gamma': (0.01, 0.03, 0.1, 0.3, 1),
                'svm__C': (0.1, 0.3, 1, 3, 10, 30, 100),
            }
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameters,
                n_jobs=-1,
                scoring='accuracy'
            )
            grid_search.fit(train_features, train_labels)
            logger.info('Best score: %0.3f' % grid_search.best_score_)
            logger.info('Best parameters set:')
            best_parameters = grid_search.best_estimator_.get_params()
            for param_name in sorted(parameters.keys()):
                logger.info('t%s: %r' % (param_name, best_parameters[param_name]))
            predictions = grid_search.predict(valid_features)
            logger.info(classification_report(valid_labels, predictions))
            logger.info(confusion_matrix(valid_labels, predictions))
        else:
            raise Exception

    # =========================
    # Step6：训练分类器
    # =========================

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)

    scores = cross_val_score(
        estimator=classifier,
        X=train_features,
        y=train_labels,
        cv=5
    )
    logger.info(f'Cross validation accuracies: {str(scores)}')
    logger.info(f'Average cross validation accuracy: {str(np.mean(scores))}')

    classifier.fit(train_features, train_labels)

    joblib.dump(classifier, str(classifier_weight_path))


if __name__ == '__main__':
    args = parse_arguments()

    root_dir = Path(__file__).parent / Path('data') / Path('train')
    log_dir = Path(__file__).parent / Path('logs')
    log_path = log_dir / Path(time.strftime(f'{args.model}_{args.classifier}_%y_%m_%d_%H_%M_%S.log'))
    weight_dir = Path(__file__).parent / Path('weights')
    model_weight_path = weight_dir / Path(args.weight)
    classifier_weight_path = weight_dir / Path(time.strftime(f'{args.model}_{args.classifier}_%y_%m_%d_%H_%M_%S.joblib'))

    logger.add(
        sink=str(log_path),
        level='INFO'
    )

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    classes = ['MCIc', 'MCInc']

    main()
