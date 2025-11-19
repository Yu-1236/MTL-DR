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


r = []
kge = []
rmse = []
bias = []
nse = []
if cfg['label'][1] in ['total_evaporation']:
    with open(out_path+'r_'+cfg['modelname'] +'.npy', 'rb') as f:
        r_ = pickle.load(f)
    with open(out_path+'kge_'+cfg['modelname'] +'.npy', 'rb') as f:
        kge_ = pickle.load(f)
    with open(out_path+'rmse_'+cfg['modelname'] +'.npy', 'rb') as f:
        rmse_ = pickle.load(f)
    with open(out_path+'bias_'+cfg['modelname'] +'.npy', 'rb') as f:
        bias_ = pickle.load(f)
    with open(out_path+'nse_'+cfg['modelname'] +'.npy', 'rb') as f:
        nse_ = pickle.load(f)
else:
	r_ = np.load(out_path+'r_'+cfg['modelname'] +'.npy')

	kge_ = np.load(out_path+'kge_'+cfg['modelname'] +'.npy')

	rmse_ = np.load(out_path+'rmse_'+cfg['modelname'] +'.npy')

	bias_ = np.load(out_path+'bias_'+cfg['modelname'] +'.npy')

	nse_ = np.load(out_path+'nse_'+cfg['modelname'] +'.npy')

if cfg['num_repeat'] == 2:
	r_1 = np.load(out_path + 'r_' + 'LSTM1' + '.npy')
	kge_1 = np.load(out_path + 'kge_' + 'LSTM1'+ '.npy')
	rmse_1 = np.load(out_path + 'rmse_' + 'LSTM1' + '.npy')
	bias_1 = np.load(out_path + 'bias_' + 'LSTM1' + '.npy')
	nse_1 = np.load(out_path + 'nse_' + 'LSTM1' + '.npy')

	r_2 = np.load(out_path + 'r_' + 'LSTM2' + '.npy')
	kge_2 = np.load(out_path + 'kge_' + 'LSTM2' + '.npy')
	rmse_2 = np.load(out_path + 'rmse_' + 'LSTM2' + '.npy')
	bias_2 = np.load(out_path + 'bias_' + 'LSTM2' + '.npy')
	nse_2 = np.load(out_path + 'nse_' + 'LSTM2' + '.npy')

if cfg['num_repeat'] == 3:
	r_1 = np.load(out_path + 'r_' + 'LSTM1' + '.npy')
	kge_1 = np.load(out_path + 'kge_' + 'LSTM1'+ '.npy')
	rmse_1 = np.load(out_path + 'rmse_' + 'LSTM1' + '.npy')
	bias_1 = np.load(out_path + 'bias_' + 'LSTM1' + '.npy')
	nse_1 = np.load(out_path + 'nse_' + 'LSTM1' + '.npy')

	r_2 = np.load(out_path + 'r_' + 'LSTM2' + '.npy')
	kge_2 = np.load(out_path + 'kge_' + 'LSTM2' + '.npy')
	rmse_2 = np.load(out_path + 'rmse_' + 'LSTM2' + '.npy')
	bias_2 = np.load(out_path + 'bias_' + 'LSTM2' + '.npy')
	nse_2 = np.load(out_path + 'nse_' + 'LSTM2' + '.npy')

	r_3 = np.load(out_path + 'r_' + 'LSTM3' + '.npy')
	kge_3 = np.load(out_path + 'kge_' + 'LSTM3' + '.npy')
	rmse_3 = np.load(out_path + 'rmse_' + 'LSTM3' + '.npy')
	bias_3 = np.load(out_path + 'bias_' + 'LSTM3' + '.npy')
	nse_3 = np.load(out_path + 'nse_' + 'LSTM3' + '.npy')


# 第一行是去掉南极部分，后三行应该是去掉值不发生变化的地区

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
		r_times = r_1[num_repeat]
		nse_times = nse_1[num_repeat]

		r.append(r_times)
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
		r_times = r_2[0]
		nse_times = nse_2[0]

		r.append(r_times)
		kge.append(kge_times)
		rmse.append(rmse_times)
		bias.append(bias_times)
		nse.append(nse_times)

	if num_repeat == 2:
		bias_timed = (bias_3[0])
		rmse_timed = (rmse_3[0])
		kge_timed = (kge_3[0])
		r_timed = (r_3[0])
		nse_timed = (nse_3[0])

		r.append(r_timed)
		kge.append(kge_timed)
		rmse.append(rmse_timed)
		bias.append(bias_timed)
		nse.append(nse_timed)

	bias_time= (bias_[num_repeat])
	rmse_time = (rmse_[num_repeat])
	kge_time = (kge_[num_repeat])
	r_time = (r_[num_repeat])
	nse_time = (nse_[num_repeat])
	r.append(r_time)
	kge.append(kge_time)
	rmse.append(rmse_time)
	bias.append(bias_time)
	nse.append(nse_time)

print('the average r of', cfg['label'][0], 'model is :', np.nanmedian(r[0]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[0]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[0]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[0]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[0]))
print('the average r of', cfg['label'][1], 'model is :', np.nanmedian(r[1]))
print('the average kge of', cfg['label'][1], 'model is :', np.nanmedian(kge[1]))
print('the average nse of', cfg['label'][1], 'model is :', np.nanmedian(nse[1]))
print('the average rmse of', cfg['label'][1], 'model is :', np.nanmedian(rmse[1]))
print('the average bias of', cfg['label'][1], 'model is :', np.nanmedian(bias[1]))

print('the average r of', cfg['label'][0], 'model is :', np.nanmedian(r[2]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[2]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[2]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[2]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[2]))
print('the average r of', cfg['label'][1], 'model is :', np.nanmedian(r[3]))
print('the average kge of', cfg['label'][1], 'model is :', np.nanmedian(kge[3]))
print('the average nse of', cfg['label'][1], 'model is :', np.nanmedian(nse[3]))
print('the average rmse of', cfg['label'][1], 'model is :', np.nanmedian(rmse[3]))
print('the average bias of', cfg['label'][1], 'model is :', np.nanmedian(bias[3]))

# print('the average r of', cfg['label'][0], 'model is :', np.nanmedian(r[4]))
# print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[4]))
# print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[4]))
# print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[4]))
# print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[4]))
# print('the average r of', cfg['label'][0], 'model is :', np.nanmedian(r[5]))
# print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[5]))
# print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[5]))
# print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[5]))
# print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[5]))

name_test = 'observations_s'
pltday =  135 # used for plt spatial distributions at 'pltday' day
#np.savetxt("/data/test/y_test.csv",y_test[0],delimiter=",")
# r2_s  = np.load(out_path+'r2_s'+cfg['modelname'] +'.npy')
# r2_v  = np.load(out_path+'r2_v'+cfg['modelname'] +'.npy')
# r2_s = two_dim_lon_transform(r2_s)
# r2_v = two_dim_lon_transform(r2_v)






PATH = cfg['inputs_path']+cfg['product']+'/'+str(cfg['spatial_resolution'])+'/'

lat_file_name = 'lat_{s}.npy'.format(s=cfg['spatial_resolution'])
lon_file_name = 'lon_{s}.npy'.format(s=cfg['spatial_resolution'])

# gernate lon and lat
# lat_ = np.load(PATH+lat_file_name)
# lon_ = np.load(PATH+lon_file_name)
# lon_ = np.linspace(-180,179,int(y_pred.shape[2]))
#print(lon_)
# Figure 6： configure for time series plot
#sites_lon_index=[120,80,220,280,270]
#sites_lat_index=[110,40,50,55,60]
sites_lon_index=[100,100,100,100,100]
sites_lat_index=[55,50,45,43,42]
plt_f='Fig.1'
if plt_f == 'Fig.6' and cfg['label'] == ["surface_sensible_heat_flux"]:
	y_pred_process = np.load(out_path_process+'_predictions_s.npy')
	y_pred_process = lon_transform(y_pred_process)
	y_pred_process = -(y_pred_process[1:])/(86400*cfg['forcast_time'])
# ---------------------------------
# Staitic 1：R2,ubrmse
# ---------------------------------
# mask_data1 = r2_s[mask==1]
# mask_data2 = r2_v[mask==1]
# total_data1 = mask_data1.shape[0]
# total_data2 = mask_data2.shape[0]
#print('total_data  shape is', total_data.shape)



# ---------------------------------
# Figure 1： box plot
# ---------------------------------
if plt_f in ['Fig.1']:
	# rmse
	# do mask
	# 映射字典 减少label长度
	label_mapping = {
		'total_evaporation': 'e',
		'surface_solar_radiation_downwards_w_m2': 'ssrd',
		'surface_sensible_heat_flux': 'sshf',
		'soil_temperature_level_1': 'stl1',
		'surface_pressure': 'sp',
		'specific_humidity': 'Q',
		'surface_thermal_radiation_downwards_w_m2': 'strd',
		'total_runoff': 'ro',
		'volumetric_soil_water_layer_1': 'swvl1',
		'surface_net_solar_radiation': 'ssr',
		'surface_net_thermal_radiation': 'str',
		'skin_temperature': 'skt'
		# 添加更多的映射
	}
	if cfg['num_repeat'] == 2:
		label1 = [cfg['label'][0]]
		label2 = [cfg['label'][1]]
		labels = label1 + cfg['label'] + label2
	if cfg['num_repeat'] == 3:
		label1 = [cfg['label'][0]]
		label2 = [cfg['label'][1]]
		label3 = [cfg['label'][2]]
		labels = label1 + label1 +label2 +label2 +label3 +label3
	labels = [label_mapping.get(label, label) for label in labels]



	rmse_box = []
	fig = plt.figure(figsize=(8,6))
	for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
		rmse_box.append(rmse[num_repeat][~np.isnan(rmse[num_repeat])])
	ax = plt.subplot(111)
	# two
	# colors = ['#8b0000', '#EE9A49', '#8b0000', '#EE9A49','#8b0000', '#EE9A49']
	# three
	colors = ['#8b0000', '#EE9A49', '#8b0000', '#EE9A49','#8b0000', '#EE9A49','#8b0000', '#EE9A49']

	# plt.ylabel('RMSE')
	ax.set_title('Rmse',fontsize=20)
	ax.spines['left'].set_linewidth(2)
	ax.spines['bottom'].set_linewidth(2)
	ax.spines['right'].set_linewidth(2)
	ax.spines['top'].set_linewidth(2)
	f = ax.boxplot(rmse_box,
            	notch=True,
            	patch_artist=True,
            	showfliers=False,
				   medianprops={'color': 'black'},
            	boxprops=dict(facecolor='lightblue', color='black'))
	for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
		box.set(color=c, linewidth=2)
		box.set(facecolor=c)
	ax.set_xticks(range(1, len(labels) + 1))
	ax.set_xticklabels(labels,fontsize=20)
	plt.yticks(fontsize=20)
	plt.savefig(cfg['Loss_path'] +'/'+ '_boxRmse.png')
	# bias
	# do mask
	fig = plt.figure(figsize=(8,6))
	bias_box = []
	for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
		bias_box.append(bias[num_repeat][~np.isnan(bias[num_repeat])])
	ax = plt.subplot(111)
	# plt.ylabel("Bias")
	ax.set_title('Bias',fontsize=20)
	# 添加Y轴中心线，即0位置的水平线
	ax.axhline(0, color='blue', linestyle='--', linewidth=2)
	ax.spines['left'].set_linewidth(2)
	ax.spines['bottom'].set_linewidth(2)
	ax.spines['right'].set_linewidth(2)
	ax.spines['top'].set_linewidth(2)
	f = ax.boxplot(bias_box,
           	 notch=True,
           	 patch_artist=True,
           	 showfliers=False,
				   medianprops={'color': 'black'},
           	 boxprops=dict(facecolor='red', color='black'))
	for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
		box.set(color=c, linewidth=2)
		box.set(facecolor=c)
	ax.set_xticks(range(1, len(labels) + 1))
	plt.yticks(fontsize=20)
	ax.set_xticklabels(labels,fontsize=20)
	# ax.set_ylim([-1, 1])
	plt.savefig(cfg['Loss_path'] +'/'+ '_boxBias.png')

	# 对比箱型图
	# -------------------------------------------------------------------
	# fig, axes = plt.subplots(2, 2, figsize=(10, 6))
	#
	# # 第一个子图：前两个箱型图
	# bias_box1 = [bias[num_repeat][~np.isnan(bias[num_repeat])] for num_repeat in range(cfg['num_repeat'])]
	# axes[0, 0].set_ylabel("Bias")
	# axes[0, 0].axhline(0, color='black', linestyle='--', linewidth=2)
	# axes[0, 0].spines['left'].set_linewidth(2)
	# axes[0, 0].spines['bottom'].set_linewidth(2)
	# axes[0, 0].spines['right'].set_linewidth(2)
	# axes[0, 0].spines['top'].set_linewidth(2)
	# axes[0, 0].boxplot(bias_box1, notch=True, patch_artist=True, showfliers=False,
	# 				   boxprops=dict(facecolor='red', color='black'))
	# axes[0, 0].set_xticks(range(1, len(cfg['label']) + 1))
	# axes[0, 0].set_xticklabels(cfg['label'])
	# axes[0, 0].set_ylim([-0.1, 0.1])
	#
	# # 第二个子图：后两个箱型图
	# bias_box2 = [bias[num_repeat][~np.isnan(bias[num_repeat])] for num_repeat in
	# 			 range(cfg['num_repeat'], 2 * cfg['num_repeat'])]
	# axes[0, 1].set_ylabel("Bias")
	# axes[0, 1].axhline(0, color='black', linestyle='--', linewidth=2)
	# axes[0, 1].spines['left'].set_linewidth(2)
	# axes[0, 1].spines['bottom'].set_linewidth(2)
	# axes[0, 1].spines['right'].set_linewidth(2)
	# axes[0, 1].spines['top'].set_linewidth(2)
	# axes[0, 1].boxplot(bias_box2, notch=True, patch_artist=True, showfliers=False,
	# 				   boxprops=dict(facecolor='red', color='black'))
	# axes[0, 1].set_xticks(range(1, len(cfg['label']) + 1))
	# axes[0, 1].set_xticklabels(cfg['label'])
	# axes[0, 1].set_ylim([-0.1, 0.1])
	#
	# # 隐藏多余的子图
	# axes[1, 0].axis('off')
	# axes[1, 1].axis('off')
	#
	# # 调整布局
	# plt.tight_layout()
	#
	# # 保存图形
	# plt.savefig(cfg['Loss_path'] + '_boxBias.png')
	# -----------------------------------------------

	# r
	# do mask
	r_box = []
	fig = plt.figure(figsize=(8,6))
	for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
		r_box.append(r[num_repeat][~np.isnan(r[num_repeat])])
	data_r2 = r_box
	ax = plt.subplot(111)
	# plt.ylabel('R')
	ax.set_title('R',fontsize=20)
	ax.spines['left'].set_linewidth(2)
	ax.spines['bottom'].set_linewidth(2)
	ax.spines['right'].set_linewidth(2)
	ax.spines['top'].set_linewidth(2)
	f = ax.boxplot(data_r2,
			   notch=True,
			   patch_artist=True,
			   showfliers=False,
				   medianprops={'color': 'black'},
			   boxprops=dict(facecolor='lightblue', color='black'))

	for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
		box.set(color=c, linewidth=2)
		box.set(facecolor=c)
	ax.set_xticks(range(1, len(labels) + 1))
	ax.set_xticklabels(labels,fontsize=20)
	plt.yticks(fontsize=20)
	plt.savefig(cfg['Loss_path'] +'/'+ '_boxR.png')

	kge_box = []
	fig = plt.figure(figsize=(8,6))
	for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
		kge_box.append(kge[num_repeat][~np.isnan(kge[num_repeat])])
	ax = plt.subplot(111)
	# plt.ylabel('Kge')
	ax.set_title('Kge',fontsize=20)
	ax.spines['left'].set_linewidth(2)
	ax.spines['bottom'].set_linewidth(2)
	ax.spines['right'].set_linewidth(2)
	ax.spines['top'].set_linewidth(2)
	f = ax.boxplot(kge_box,
			   notch=True,
			   patch_artist=True,
			   showfliers=False,
				   medianprops={'color': 'black'},
			   boxprops=dict(facecolor='lightblue', color='black'))
	for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
		box.set(color=c, linewidth=2)
		box.set(facecolor=c)
	ax.set_xticks(range(1, len(labels) + 1))
	ax.set_xticklabels(labels,fontsize=20)
	plt.yticks(fontsize=20)
	plt.savefig(cfg['Loss_path'] +'/'+ '_boxKge.png')


	nse_box = []
	fig = plt.figure(figsize=(8,6))
	for num_repeat in range(cfg['num_repeat']+cfg['num_repeat']):
		nse_box.append(nse[num_repeat][~np.isnan(nse[num_repeat])])
	ax = plt.subplot(111)
	# plt.ylabel('Nse')
	ax.set_title('Nse',fontsize=20)
	ax.spines['left'].set_linewidth(2)
	ax.spines['bottom'].set_linewidth(2)
	ax.spines['right'].set_linewidth(2)
	ax.spines['top'].set_linewidth(2)
	f = ax.boxplot(nse_box,
			   notch=True,
			   patch_artist=True,
			   showfliers=False,
				   medianprops={'color': 'black'},
			   boxprops=dict(facecolor='lightblue', color='black'))
	for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
		box.set(color=c, linewidth=2)
		box.set(facecolor=c)
	ax.set_xticks(range(1, len(labels) + 1))
	ax.set_xticklabels(labels,fontsize=20)
	plt.yticks(fontsize=20)
	plt.savefig(cfg['Loss_path'] +'/'+ '_boxNse.png')

	plt.show()
	plt.close('all')

	print('Figure 1 : box plot completed!')

# ------------------------------------------------------------------
# Figure 2： spatial distributions for predictions and observations_s
# ------------------------------------------------------------------

