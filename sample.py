import matplotlib
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

matplotlib.use('TkAgg')

image_path = 'data/test/MCIc/137_S_4815/brian_pve_1.nii.gz'
image_object = nib.load(image_path)
print(f'Type of the image {type(image_object)}')

print(image_object.header)  # 头信息

image_data = image_object.get_fdata()  # 获取3D的numpy数组
print(type(image_data))
print(image_data.shape)
height, width, depth = image_data.shape
print(f'The image object height: {height}, width:{width}, depth:{depth}')

slices = [image_data[:, :, i] for i in range(depth)]  # 轴向切片示例
slices = np.stack(slices, axis=0)  # 堆叠为(num_slices, height, width)
print(slices.shape)

for i in range(depth):
    image_array = image_data[:, :, i]
    plt.subplot(10, 20, i + 1)
    plt.imshow(image_array, cmap='gray')
    plt.axis('off')

plt.show()
