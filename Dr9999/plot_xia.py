import pickle

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from mpl_toolkits.basemap import Basemap
import os

import numpy as np
from config import get_args

def lon_transform(x):
    x_new = np.zeros(x.shape)
    x_new[:, :, :int(x.shape[2] / 2)] = x[:, :, int(x.shape[2] / 2):]
    x_new[:, :, int(x.shape[2] / 2):] = x[:, :, :int(x.shape[2] / 2)]
    return x_new


def two_dim_lon_transform(x):
    x_new = np.zeros(x.shape)
    x_new[:, :int(x.shape[1] / 2)] = x[:, int(x.shape[1] / 2):]
    x_new[:, int(x.shape[1] / 2):] = x[:, :int(x.shape[1] / 2)]
    return x_new


cfg = get_args()
PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'
file_name_mask = 'Mask with {sr} spatial resolution.npy'.format(sr=cfg['spatial_resolution'])
mask = np.load(PATH + file_name_mask)
mask = two_dim_lon_transform(mask)

out_path = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/' + cfg['workname'] + '/' + \
           cfg['modelname'] + '/focast_time ' + str(cfg['forcast_time']) + '/'
y_pred = np.load(out_path + '_predictions.npy', allow_pickle=True)
y_pred_single1 = np.load(out_path + '_predictions_single1.npy', allow_pickle=True)
y_pred_single2 = np.load(out_path + '_predictions_single2.npy', allow_pickle=True)
y_pred_single = []

y_pred_single1 = lon_transform(y_pred_single1)
y_pred_single2 = lon_transform(y_pred_single2)
y_pred_single.append(y_pred_single1)
y_pred_single.append(y_pred_single2)



name_pred = cfg['modelname']
label = cfg['label']




y_test = np.load(out_path + 'observations.npy', allow_pickle=True)
# 任务选取
y_test = lon_transform(y_test[0])
y_pred_single = y_pred_single[0]
y_pred = lon_transform(y_pred[0])

mask[-int(mask.shape[0] / 5.4):, :] = 0
min_map = np.min(y_test, axis=0)
max_map = np.max(y_test, axis=0)
mask[min_map == max_map] = 0

name_test = 'Observations'
name_pred = cfg['modelname']
pltday = 135  # used for plt spatial distributions at 'pltday' day
# np.savetxt("/data/test/y_test.csv",y_test[0],delimiter=",")

# r_ = np.load(out_path+'r_'+cfg['modelname'] +'.npy')
# r_ = np.squeeze(r_)


PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'

# 取了三个点  分别是热带 沙漠 和 亚寒带大陆湿润气候
q = [98,75,25]
w = [110,180,270]
season = ['AM', 'BWH', 'DFC']

# 季节选取
# y_test = y_test[150:270, :, :]
# y_pred = y_pred[150:270, :, :]
# y_pred_single = y_pred_single[150:270, :, :]


for i in range(3):
    plt.figure
    plt.figure(figsize=(24, 8))
    # 筛选季节
    # months = ['Jun', 'Jul', 'Aug', 'Sep']
    # x = np.arange(1, 121)
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    x = np.arange(1, 366)

    plt.plot(x,y_test[:,q[i],w[i]],color="black",linestyle='--', label='Observation')
    plt.plot(x,y_pred[:,q[i],w[i]],color="blue", label='multi-task')


    # task 1
    plt.plot(x,y_pred_single[:,q[i],w[i]],color="#FFD700", label='Single-task')

    # 使用annotate函数在图片上添加文字
    # plt.xlabel('2020',fontsize=24)
    ax = plt.subplot(111)
    plt.legend(loc='upper right',fontsize=18)
    # my_x_ticks = np.arange(1, 14, 1)
    # 年
    plt.xticks(np.arange(1, 360, 30), months,fontsize=18)
    # 夏秋季
    # plt.xticks(np.arange(1, 120, 30), months,fontsize=18)
    plt.yticks(fontsize=24)
    plt.savefig(cfg['Loss_path'] + '/' + '_{}.png'.format(season[i]))
    plt.show()