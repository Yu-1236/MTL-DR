import pickle
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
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
if cfg['label'][0] in ['volumetric_soil_water_layer_1'] and cfg['label'][1] in ['total_evaporation']:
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

if cfg['num_repeat'] == 3:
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

	r2_3 = np.load(out_path + 'r2_' + 'LSTM3' + '.npy')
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

	if num_repeat == 2:
		bias_timed = (bias_3[0])
		rmse_timed = (rmse_3[0])
		kge_timed = (kge_3[0])
		r2_timed = (r2_3[0])
		nse_timed = (nse_3[0])

		r2.append(r2_timed)
		kge.append(kge_timed)
		rmse.append(rmse_timed)
		bias.append(bias_timed)
		nse.append(nse_timed)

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

print('the average r2 of', cfg['label'][0], 'model is :', np.nanmedian(r2[0]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[0]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[0]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[0]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[0]))
print('the average r2 of', cfg['label'][1], 'model is :', np.nanmedian(r2[1]))
print('the average kge of', cfg['label'][1], 'model is :', np.nanmedian(kge[1]))
print('the average nse of', cfg['label'][1], 'model is :', np.nanmedian(nse[1]))
print('the average rmse of', cfg['label'][1], 'model is :', np.nanmedian(rmse[1]))
print('the average bias of', cfg['label'][1], 'model is :', np.nanmedian(bias[1]))

print('the average r2 of', cfg['label'][0], 'model is :', np.nanmedian(r2[2]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[2]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[2]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[2]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[2]))
print('the average r2 of', cfg['label'][1], 'model is :', np.nanmedian(r2[3]))
print('the average kge of', cfg['label'][1], 'model is :', np.nanmedian(kge[3]))
print('the average nse of', cfg['label'][1], 'model is :', np.nanmedian(nse[3]))
print('the average rmse of', cfg['label'][1], 'model is :', np.nanmedian(rmse[3]))
print('the average bias of', cfg['label'][1], 'model is :', np.nanmedian(bias[3]))

print('the average r2 of', cfg['label'][0], 'model is :', np.nanmedian(r2[4]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[4]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[4]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[4]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[4]))
print('the average r2 of', cfg['label'][0], 'model is :', np.nanmedian(r2[5]))
print('the average kge of', cfg['label'][0], 'model is :', np.nanmedian(kge[5]))
print('the average nse of', cfg['label'][0], 'model is :', np.nanmedian(nse[5]))
print('the average rmse of', cfg['label'][0], 'model is :', np.nanmedian(rmse[5]))
print('the average bias of', cfg['label'][0], 'model is :', np.nanmedian(bias[5]))

name_test = 'observations_s'






PATH = cfg['inputs_path']+cfg['product']+'/'+str(cfg['spatial_resolution'])+'/'

lat_file_name = 'lat_{s}.npy'.format(s=cfg['spatial_resolution'])
lon_file_name = 'lon_{s}.npy'.format(s=cfg['spatial_resolution'])


sites_lon_index=[100,100,100,100,100]
sites_lat_index=[55,50,45,43,42]
plt_f='Fig.1'


# ---------------------------------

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
    labels = label1 +label2 +label3
labels = [label_mapping.get(label, label) for label in labels]

labels = ["SM1","ST1","SSHF"]

# r


men_means = [np.nanmedian(r2[0]), np.nanmedian(r2[2]), np.nanmedian(r2[4])]
women_means = [np.nanmedian(r2[1]), np.nanmedian(r2[3]), np.nanmedian(r2[5])]

x = np.arange(len(labels))  # the label locations
width = 0.35  # the width of the bars
plt.figure(figsize=(12, 8))
fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x - width/2, men_means, width, label='Single')
rects2 = ax.bar(x + width/2, women_means, width, label='Multi')

for i, rect in enumerate(rects1 + rects2):
    height = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, height,
            f'{height:.2f}', ha='center', va='bottom',fontsize = 18)
# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('R2',fontsize = 20)
# ax.set_title('Display of Three Task Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels,fontsize=18)
ax.legend()
plt.yticks(fontsize=18)
plt.show()

# kge
men_means = [np.nanmedian(kge[0]), np.nanmedian(kge[2]), np.nanmedian(kge[4])]
women_means = [np.nanmedian(kge[1]), np.nanmedian(kge[3]), np.nanmedian(kge[5])]

x = np.arange(len(labels))  # the label locations
width = 0.35  # the width of the bars
plt.figure(figsize=(12, 8))

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, men_means, width, label='Single')
rects2 = ax.bar(x + width/2, women_means, width, label='Multi')

for i, rect in enumerate(rects1 + rects2):
    height = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, height,
            f'{height:.2f}', ha='center', va='bottom',fontsize = 18)
# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('KGE',fontsize = 20)
# ax.set_title('Display of Three Task Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels,fontsize=18)
ax.legend()
plt.yticks(fontsize=18)
plt.show()

# nse
men_means = [np.nanmedian(nse[0]), np.nanmedian(nse[2]), np.nanmedian(nse[4])]
women_means = [np.nanmedian(nse[1]), np.nanmedian(nse[3]), np.nanmedian(nse[5])]

x = np.arange(len(labels))  # the label locations
width = 0.35  # the width of the bars
plt.figure(figsize=(12, 8))

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, men_means, width, label='Single')
rects2 = ax.bar(x + width/2, women_means, width, label='Multi')

for i, rect in enumerate(rects1 + rects2):
    height = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, height,
            f'{height:.2f}', ha='center', va='bottom',fontsize = 18)
# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('NSE',fontsize = 20)
# ax.set_title('Display of Three Task Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels,fontsize=18)
ax.legend()
plt.yticks(fontsize=18)
plt.show()

# rmse
men_means = [np.nanmedian(rmse[0]), np.nanmedian(rmse[2]), np.nanmedian(rmse[4])]
women_means = [np.nanmedian(rmse[1]), np.nanmedian(rmse[3]), np.nanmedian(rmse[5])]

x = np.arange(len(labels))  # the label locations
width = 0.35  # the width of the bars
plt.figure(figsize=(12, 8))

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, men_means, width, label='Single')
rects2 = ax.bar(x + width/2, women_means, width, label='Multi')

for i, rect in enumerate(rects1 + rects2):
    height = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, height,
            f'{height:.2f}', ha='center', va='bottom')
# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('RMSE',fontsize = 20)
# ax.set_title('Display of Three Task Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels,fontsize=18)
ax.legend()
plt.yticks(fontsize=18)
plt.show()

# bias
men_means = [np.nanmedian(bias[0]), np.nanmedian(bias[2]), np.nanmedian(bias[4])]
women_means = [np.nanmedian(bias[1]), np.nanmedian(bias[3]), np.nanmedian(bias[5])]

x = np.arange(len(labels))  # the label locations
width = 0.35  # the width of the bars
plt.figure(figsize=(12, 8))

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, men_means, width, label='Single')
rects2 = ax.bar(x + width/2, women_means, width, label='Multi')

for i, rect in enumerate(rects1 + rects2):
    height = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, height,
            f'{height:.2f}', ha='center', va='bottom')
# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Bias',fontsize = 20)
# ax.set_title('Display of Three Task Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels,fontsize=18)
ax.legend()
plt.yticks(fontsize=18)
plt.show()