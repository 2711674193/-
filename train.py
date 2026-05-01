import time
import torch
import argparse
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from pathlib import Path
from loguru import logger
from torchnet import meter
from argparse import Namespace
from torch.utils.data import DataLoader

from models.vgg3d import VGG3D
from data.dataset import MRIDataset
from models.resnet3d import ResNet3D
from models.swinunet3d import SwinUnet3D


def parse_arguments() -> Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet3d', choices=['vgg3d', 'resnet3d', 'swinunet3d'])
    parser.add_argument('--batch_size', default=8, type=int)  # 4
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--epochs', default=200, type=int)  # 200
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--weight_decay', default=0e-5, type=float)
    parser.add_argument('--step_size', default=50, type=int)
    parser.add_argument('--gamma', default=0.1, type=float)
    parser.add_argument('--print_frequency', default=10, type=int)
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
        )
    elif args.model == 'resnet3d':
        model = ResNet3D(
            type='resnet18'  # ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnet200']
        )
    elif args.model == 'swinunet3d':
        model = SwinUnet3D(
            window_size=[4, 4, 4]  # [4, 4, 4]
        )
    else:
        raise Exception
    model.to(device)

    logger.info(f'Setting 3D Model: {args.model}')
    logger.info(model)

    # =========================
    # Step3：训练相关配置
    # =========================

    criterion = nn.CrossEntropyLoss()#损失函数
    optimizer = optim.Adam(#优化器
        params=model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.StepLR(#学习率调整器
        optimizer=optimizer,
        step_size=args.step_size,
        gamma=args.gamma
    )
    train_loss_meter = meter.AverageValueMeter()
    train_confusion_matrix = meter.ConfusionMeter(k=2)
    valid_loss_meter = meter.AverageValueMeter()
    valid_confusion_matrix = meter.ConfusionMeter(k=2)

    # =========================
    # Step4：训练模型
    # =========================

    logger.info('Started Training')

    best_valid_loss = float('inf')
    best_valid_accuracy = 0
    # 早停策略
    # patience = 10
    # patience_counter = 0

    for epoch in tqdm(range(args.epochs)):
        # 训练
        model.train()
        train_loss_meter.reset()
        train_confusion_matrix.reset()

        for batch_index, batch_data in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
            inputs, targets = batch_data
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.cpu(), targets.cpu())
            loss.backward()
            optimizer.step()

            train_loss_meter.add(loss.item())
            train_confusion_matrix.add(outputs.detach(), targets.detach())

            if (batch_index + 1) % args.print_frequency == 0:
                logger.info(f'Batch: [{batch_index}/{len(train_dataloader)}]\tTrain Loss: {train_loss_meter.value()[0]}')

        train_accuracy = 100. * (train_confusion_matrix.value()[0][0] + train_confusion_matrix.value()[1][1]) / (train_confusion_matrix.value().sum())

        # 验证
        with torch.no_grad():
            model.eval()
            valid_loss_meter.reset()
            valid_confusion_matrix.reset()

            for batch_index, batch_data in tqdm(enumerate(valid_dataloader), total=len(valid_dataloader)):
                inputs, targets = batch_data
                inputs, targets = inputs.to(device), targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs.cpu(), targets.cpu())

                valid_loss_meter.add(loss.item())
                valid_confusion_matrix.add(outputs.detach(), targets.detach())

                if (batch_index + 1) % args.print_frequency == 0:
                    logger.info(f'Batch: [{batch_index}/{len(valid_dataloader)}]\tValid Loss: {valid_loss_meter.value()[0]}')

        valid_accuracy = 100. * (valid_confusion_matrix.value()[0][0] + valid_confusion_matrix.value()[1][1]) / (valid_confusion_matrix.value().sum())

        logger.info(
            f'Epoch: [{epoch}/{args.epochs}]\t'
            f'Learning Rate: {scheduler.get_last_lr()[0]}\t'
            f'Train Loss: {train_loss_meter.value()[0]}\t'
            f'Train Confusion Matrix: {str(train_confusion_matrix.value())}\t'
            f'Train Accuracy: {train_accuracy}\t'
            f'Valid Loss: {valid_loss_meter.value()[0]}\t'
            f'Valid Confusion Matrix:{str(valid_confusion_matrix.value())}\t'
            f'Valid Accuracy: {valid_accuracy}'
        )

        # 调整学习率
        scheduler.step()

        # 早停策略
        if valid_loss_meter.value()[0] < best_valid_loss:
            best_valid_loss = valid_loss_meter.value()[0]
            logger.info('Saved new lowest validation loss model')
            torch.save(model.state_dict(), weight_path_1)
        #     patience_counter = 0
        # else:
        #     patience_counter += 1
        #     if patience_counter >= patience:
        #         logger.warning('Early Stopped')
        #         break

        # 保存模型
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            logger.info('Saved new highest validation accuracy model')
            torch.save(model.state_dict(), weight_path_2)

    logger.info('Finished Training')


if __name__ == '__main__':
    args = parse_arguments()

    root_dir = Path(__file__).parent / Path('data') / Path('train')
    log_dir = Path(__file__).parent / Path('logs')
    log_path = log_dir / Path(time.strftime(f'{args.model}_%y_%m_%d_%H_%M_%S.log'))
    weight_dir = Path(__file__).parent / Path('weights')
    weight_path_1 = weight_dir / Path(time.strftime(f'{args.model}_best_validation_loss_%y_%m_%d_%H_%M_%S.pth'))
    weight_path_2 = weight_dir / Path(time.strftime(f'{args.model}_best_validation_accuracy_%y_%m_%d_%H_%M_%S.pth'))

    logger.add(
        sink=str(log_path),
        level='INFO'
    )

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    main()
