import numpy as np
from noise import pnoise3

# 测试噪声生成函数
def generate_custom_perlin_noise(size=(128, 7, 14), octaves=4, scaling_factor=0.5, periods=(1, 6, 6)):
    """
    生成定制的Perlin噪声。

    :param size: 生成噪声的尺寸，格式为(channel, latitude, longitude)
    :param octaves: 噪声的倍频数
    :param scaling_factor: 噪声的缩放因子
    :param periods: 沿每个轴的周期数，格式为(channel周期数, latitude周期数, longitude周期数)
    :return: 生成的Perlin噪声矩阵
    """
    noise_data = np.zeros(size, dtype=np.float32)

    channel_period, lat_period, lon_period = periods

    # 遍历每个像素点生成噪声
    for i in range(size[0]):  # 对于每个channel
        for j in range(size[1]):  # 对于每个latitude
            for k in range(size[2]):  # 对于每个longitude
                # 计算在噪声函数中的实际位置
                x = i / channel_period
                y = j / lat_period
                z = k / lon_period

                # 生成并应用噪声
                noise_value = pnoise3(x, y, z, octaves=octaves) * scaling_factor
                noise_data[i, j, k] = noise_value

    return noise_data

# 设置参数
