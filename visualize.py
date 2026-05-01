import torch
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

matplotlib.use('TkAgg')


def visualize_mri(image_data: torch.Tensor) -> None:
    """
    3D MRI 图像可视化
    """
    slice_d_n, slice_h_n, slice_w_n = int(image_data.shape[1] / 2), int(image_data.shape[2] / 2), int(image_data.shape[3] / 2)
    slice_h = image_data[:, slice_h_n, :, :].cpu().numpy()
    slice_d = image_data[:, :, slice_d_n, :].cpu().numpy()
    slice_w = image_data[:, :, :, slice_w_n].cpu().numpy()
    slice_h = Image.fromarray(np.squeeze(slice_h))
    slice_d = Image.fromarray(np.squeeze(slice_d))
    slice_w = Image.fromarray(np.squeeze(slice_w))

    plt.figure(figsize=(18, 7))
    plt.subplot(1, 3, 1)
    plt.imshow(slice_h)
    plt.title(str(slice_h.size))
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(slice_d)
    plt.title(str(slice_d.size))
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.imshow(slice_w)
    plt.title(str(slice_w.size))
    plt.axis('off')
    plt.show()
