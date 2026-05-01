import torch

from volumentations import *


def data_augmentation(
        image_data: np.ndarray,
        input_H: int,
        input_W: int,
        input_D: int,
        mode: str
) -> torch.Tensor:
    """
    3D MRI 图像数据增强
    """
    image_data = np.transpose(image_data, (1, 0, 2))  # [W, H, D] => [H, W, D]

    if mode == 'train':
        augmentation = Compose(
            transforms=[
                Resize(
                    shape=(input_H, input_W, input_D),
                    interpolation=1,
                    resize_type=0,
                    p=1.0
                ),
                RandomCrop(
                    shape=(input_H, input_W, input_D),
                    p=0.5
                ),
                Rotate(
                    x_limit=(-15, 15),
                    y_limit=(-15, 15),
                    z_limit=(-15, 15),
                    interpolation=1,
                    p=0.5
                ),
                Flip(
                    axis=0,
                    p=0.5
                ),
                Flip(
                    axis=1,
                    p=0.5
                ),
                Flip(
                    axis=2,
                    p=0.5
                ),
                RandomRotate90(
                    axes=(1, 2),
                    p=0.5
                ),
                GaussianNoise(
                    var_limit=(0, 5),
                    p=0.2
                )
            ],
            p=1.0
        )
    else:
        augmentation = Compose(
            transforms=[
                Resize(
                    shape=(input_H, input_W, input_D),
                    interpolation=1,
                    resize_type=0,
                    p=1.0
                )
            ],
            p=1.0
        )
    data_structure = {'image': image_data}
    augmentation_data = augmentation(**data_structure)
    image_data = augmentation_data['image']

    image_data = np.expand_dims(image_data, axis=0)  # [H, W, D] => [C, H, W, D]
    image_data = np.transpose(image_data, (0, 3, 1, 2))  # [C, H, W, D] => [C, D, H, W]
    image_data = torch.from_numpy(image_data).float()  # Ndarray => Tensor

    return image_data
