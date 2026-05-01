import os
import torch
import nibabel as nib

from pathlib import Path
from typing import Tuple
from torch.utils.data import Dataset

from data.visualize import visualize_mri
from data.augmentation import data_augmentation


class MRIDataset(Dataset):
    """
    定义 MRI 数据集
    """

    def __init__(
            self,
            root_dir: Path,
            input_H: int = 128,
            input_W: int = 128,
            input_D: int = 128,
            mode: str = 'train',
            train_ratio: float = 0.9
    ) -> None:
        """
        初始化 MRI 数据集，获取所有 3D MRI 图像路径和标签
        """
        assert mode in ['train', 'valid', 'test']

        self.input_H = input_H  # 高度
        self.input_W = input_W  # 宽度
        self.input_D = input_D  # 深度
        self.mode = mode
        self.image_path_list = []
        self.label_list = []

        if mode in ['train', 'valid']:
            mci_c_dir = root_dir / Path('MCIc')
            mci_nc_dir = root_dir / Path('MCInc')
            mci_c_samples = []
            mci_nc_samples = []

            for image_name in os.listdir(str(mci_c_dir)):
                image_path = mci_c_dir / Path(str(image_name)) / Path('brian_pve_1.nii.gz')
                mci_c_samples.append((image_path, 0))

            for image_name in os.listdir(str(mci_nc_dir)):
                image_path = mci_nc_dir / Path(str(image_name)) / Path('brian_pve_1.nii.gz')
                mci_nc_samples.append((image_path, 1))

            split_index_mci_c = int(len(mci_c_samples) * train_ratio)
            split_index_mci_nc = int(len(mci_nc_samples) * train_ratio)

            if mode == 'train':
                self.image_path_list = [_[0] for _ in mci_c_samples[:split_index_mci_c]] + [_[0] for _ in mci_nc_samples[:split_index_mci_nc]]
                self.label_list = [_[1] for _ in mci_c_samples[:split_index_mci_c]] + [_[1] for _ in mci_nc_samples[:split_index_mci_nc]]
            elif mode == 'valid':
                self.image_path_list = [_[0] for _ in mci_c_samples[split_index_mci_c:]] + [_[0] for _ in mci_nc_samples[split_index_mci_nc:]]
                self.label_list = [_[1] for _ in mci_c_samples[split_index_mci_c:]] + [_[1] for _ in mci_nc_samples[split_index_mci_nc:]]
        else:
            for image_name in os.listdir(str(root_dir)):
                image_path = root_dir / Path(str(image_name)) / Path('brian_pve_1.nii.gz')
                self.image_path_list.append(image_path)

    def __len__(self) -> int:
        """
        返回数据集长度
        """
        return len(self.image_path_list)

    def __getitem__(
            self,
            index: int
    ) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        返回指定的 3D MRI 图像数据和标签
        """
        image_path = self.image_path_list[index]
        image_object = nib.load(image_path)
        image_data = image_object.get_fdata()  # [W, H, D]
        image_data = data_augmentation(image_data, self.input_H, self.input_W, self.input_D, self.mode)
        if self.mode in ['train', 'valid']:
            label = self.label_list[index]
            label = torch.tensor(label).long()
            return image_data, label
        else:
            return image_data


if __name__ == '__main__':
    root_dir = Path(__file__).parent / Path('train')
    mode = 'valid'
    dataset = MRIDataset(
        root_dir=root_dir,
        mode=mode
    )
    print(dataset.__len__())
    image = dataset.__getitem__(0)[0]
    print(image.shape)
    visualize_mri(image)
