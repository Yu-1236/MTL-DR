import matplotlib.pyplot as plt
import pickle

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from mpl_toolkits.basemap import Basemap
import os

import numpy as np
from config import get_args
# ---------------------------------# ---------------------------------

def lon_transform(x):
  x_new = np.zeros(x.shape)
  x_new[:,:,:int(x.shape[2]/2)] = x[:,:,int(x.shape[2]/2):]
  x_new[:,:,int(x.shape[2]/2):] = x[:,:,:int(x.shape[2]/2)]
  return x_new

def two_dim_lon_transform(x):
  x_new = np.zeros(x.shape)
  x_new[:,:int(x.shape[1]/2)] = x[:,int(x.shape[1]/2):]
  x_new[:,int(x.shape[1]/2):] = x[:,:int(x.shape[1]/2)]
  return x_new

# configures
cfg = get_args()
PATH = cfg['inputs_path']+cfg['product']+'/'+str(cfg['spatial_resolution'])+'/'
file_name_mask = 'Mask with {sr} spatial resolution.npy'.format(sr=cfg['spatial_resolution'])
mask = np.load(PATH+file_name_mask)
mask = two_dim_lon_transform(mask)


out_path = cfg['inputs_path']+cfg['product']+'/'+str(cfg['spatial_resolution'])+'/' + cfg['workname'] + '/' + cfg['modelname'] +'/focast_time '+ str(cfg['forcast_time']) +'/'
y_pred = np.load(out_path+'_predictions_s.npy',allow_pickle=True)



out_path_process = cfg['inputs_path']+cfg['product']+'/'+str(cfg['spatial_resolution'])+'/' + cfg['workname'] + '/' + 'Process' +'/focast_time '+ str(cfg['forcast_time']) +'/'

name_pred = cfg['modelname']

y_test = np.load(out_path+'observations_s.npy',allow_pickle=True)


r2 = []
kge = []
rmse = []
bias = []
nse = []
if cfg['label'][1] in ['total_evaporation']:
    with open(out_path+'r2_'+cfg['modelname'] +'.npy', 'rb') as f:
        r2_ = pickle.load(f)
    with open(out_path+'kge_'+cfg['modelname'] +'.npy', 'rb') as f:
        kge_ = pickle.load(f)
    with open(out_path+'rmse_'+cfg['modelname'] +'.npy', 'rb') as f:
        rmse_ = pickle.load(f)
    with open(out_path+'bias_'+cfg['modelname'] +'.npy', 'rb') as f:
        bias_ = pickle.load(f)
    with open(out_path+'nse_'+cfg['modelname'] +'.npy', 'rb') as f:
        nse_ = pickle.load(f)
else:
	r2_ = np.load(out_path+'r2_'+cfg['modelname'] +'.npy')

	kge_ = np.load(out_path+'kge_'+cfg['modelname'] +'.npy')

	rmse_ = np.load(out_path+'rmse_'+cfg['modelname'] +'.npy')

	bias_ = np.load(out_path+'bias_'+cfg['modelname'] +'.npy')

	nse_ = np.load(out_path+'nse_'+cfg['modelname'] +'.npy')

if cfg['num_repeat'] == 2:
	r2_1 = np.load(out_path + 'r2_' + 'LSTM1' + '.npy')
	kge_1 = np.load(out_path + 'kge_' + 'LSTM1'+ '.npy')
	rmse_1 = np.load(out_path + 'rmse_' + 'LSTM1' + '.npy')
	bias_1 = np.load(out_path + 'bias_' + 'LSTM1' + '.npy')
	nse_1 = np.load(out_path + 'nse_' + 'LSTM1' + '.npy')

	r2_2 = np.load(out_path + 'r2_' + 'LSTM2' + '.npy')
	kge_2 = np.load(out_path + 'kge_' + 'LSTM2' + '.npy')
	rmse_2 = np.load(out_path + 'rmse_' + 'LSTM2' + '.npy')
	bias_2 = np.load(out_path + 'bias_' + 'LSTM2' + '.npy')
	nse_2 = np.load(out_path + 'nse_' + 'LSTM2' + '.npy')
for num_repeat in range(cfg['num_repeat']):

	# y_test[num_repeat] = lon_transform(y_test[num_repeat])
	# y_pred[num_repeat] = lon_transform(y_pred[num_repeat])
	# mask[-int(mask.shape[0]/5.4):,:]=0
	# min_map = np.min(y_test[num_repeat],axis=0)
	# max_map = np.max(y_test[num_repeat],axis=0)
	# mask[min_map==max_map] = 0

	if num_repeat == 0:
		bias_times = bias_1[num_repeat]
		rmse_times = rmse_1[num_repeat]
		kge_times = kge_1[num_repeat]
		r2_times = r2_1[num_repeat]
		nse_times = nse_1[num_repeat]

		r2.append(r2_times)
		kge.append(kge_times)
		rmse.append(rmse_times)
		bias.append(bias_times)
		nse.append(nse_times)
		# r.append(r_1[num_repeat])
		# kge.append(kge_1[num_repeat])
		# rmse.append(rmse_1[num_repeat])
		# bias.append(bias_1[num_repeat])
		# nse.append(nse_1[num_repeat])
	if num_repeat == 1:
		bias_times = bias_2[0]
		rmse_times = rmse_2[0]
		kge_times = kge_2[0]
		r2_times = r2_2[0]
		nse_times = nse_2[0]

		r2.append(r2_times)
		kge.append(kge_times)
		rmse.append(rmse_times)
		bias.append(bias_times)
		nse.append(nse_times)


	bias_time= (bias_[num_repeat])
	rmse_time = (rmse_[num_repeat])
	kge_time = (kge_[num_repeat])
	r2_time = (r2_[num_repeat])
	nse_time = (nse_[num_repeat])
	r2.append(r2_time)
	kge.append(kge_time)
	rmse.append(rmse_time)
	bias.append(bias_time)
	nse.append(nse_time)

data11 =[]
data22 =[]
data33 =[]



for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
	data11.append(kge[num_repeat][~np.isnan(kge[num_repeat])])
	data22.append(nse[num_repeat][~np.isnan(nse[num_repeat])])
	data33.append(r2[num_repeat][~np.isnan(r2[num_repeat])])
# data是acc中三个箱型图的参数
# data = [data11[0],data11[1]]
data = [data11[2],data11[3]]
# data = [kge_2,nse_2,r_2]
#
# data2 是F1 score中三个箱型图的参数
# data2 =[data22[0],data22[1]]
data2 =[data22[2],data22[3]]
# data3 是IoU中三个箱型图的参数
# data3 = [data33[0],data33[1]]
data3 = [data33[2],data33[3]]
# 箱型图名称
labels = ["Sin", "MTL"]
# 三个箱型图的颜色 RGB （均为0~1的数据）
colors = [(202 / 255., 96 / 255., 17 / 255.), (255 / 255., 217 / 255., 102 / 255.)]
# 绘制箱型图
plt.figure(figsize=(12, 8))
# patch_artist=True-->箱型可以更换颜色，positions=(1,1.4,1.8)-->将同一组的三个箱间隔设置为0.4，widths=0.3-->每个箱宽度为0.3
bplot = plt.boxplot(data, patch_artist=True, labels=labels, positions=(1, 1.4), widths=0.3,showfliers=False,medianprops=dict(color='black'))
# bplot = plt.boxplot(*data, patch_artist=True, labels=labels, positions=(1, 1.4, 1.8), widths=0.3)

# 将三个箱分别上色
for patch, color in zip(bplot['boxes'], colors):
    patch.set_facecolor(color)

bplot2 = plt.boxplot(data2,showfliers=False, patch_artist=True, labels=labels, positions=(2.5, 2.9), widths=0.3,medianprops=dict(color='black'))
# bplot2 = plt.boxplot(*data2, patch_artist=True, labels=labels, positions=(2.5, 2.9, 3.3), widths=0.3)

for patch, color in zip(bplot2['boxes'], colors):
    patch.set_facecolor(color)

bplot3 = plt.boxplot(data3, patch_artist=True, labels=labels, positions=(4, 4.4), widths=0.3,showfliers=False,medianprops=dict(color='black'))
# bplot3 = plt.boxplot(*data3, patch_artist=True, labels=labels, positions=(4, 4.4, 4.8), widths=0.3)

for patch, color in zip(bplot3['boxes'], colors):
    patch.set_facecolor(color)

x_position = [1, 2.5, 4]
x_position_fmt = ["KGE", "NSE", "R2"]
plt.xticks([i + 0.8 / 2 for i in x_position], x_position_fmt, fontsize=24)


plt.yticks(fontsize = 24)
plt.grid(linestyle="--", alpha=0.3)  # 绘制图中虚线 透明度0.3
plt.legend(bplot['boxes'], labels, loc='lower right', fontsize=20)  # 绘制表示框，右下角绘制
# plt.savefig(fname="pic.png", figsize=[10, 10])
plt.show()

