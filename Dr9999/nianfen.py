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


cfg = get_args()

out_path = cfg['eval_path']+"/"


name_pred = cfg['modelname']



r = []
kge = []
rmse = []
bias = []
nse = []
if cfg['label'][0] in ['volumetric_soil_water_layer_1'] and cfg['label'][1] in ['total_evaporation']:
    for i in range(5):
        with open(out_path+'r_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            r.append(pickle.load(f))
        with open(out_path+'kge_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            kge.append(pickle.load(f))
        with open(out_path+'rmse_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            rmse.append(pickle.load(f))
        with open(out_path+'bias_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            bias.append(pickle.load(f))
        with open(out_path+'nse_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            nse.append(pickle.load(f))

else:
    for i in range(5):
        r.append(np.load(out_path+'r_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        kge.append(np.load(out_path+'kge_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        rmse.append(np.load(out_path+'rmse_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        bias.append(np.load(out_path+'bias_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        nse.append(np.load(out_path+'nse_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

# if cfg['num_repeat'] == 2:
#     r_1 = np.load(out_path + 'r_' + 'LSTM1' + '.npy')
#     kge_1 = np.load(out_path + 'kge_' + 'LSTM1' + '.npy')
#     rmse_1 = np.load(out_path + 'rmse_' + 'LSTM1' + '.npy')
#     bias_1 = np.load(out_path + 'bias_' + 'LSTM1' + '.npy')
#     nse_1 = np.load(out_path + 'nse_' + 'LSTM1' + '.npy')
#
#     r_2 = np.load(out_path + 'r_' + 'LSTM2' + '.npy')
#     kge_2 = np.load(out_path + 'kge_' + 'LSTM2' + '.npy')
#     rmse_2 = np.load(out_path + 'rmse_' + 'LSTM2' + '.npy')
#     bias_2 = np.load(out_path + 'bias_' + 'LSTM2' + '.npy')
#     nse_2 = np.load(out_path + 'nse_' + 'LSTM2' + '.npy')
#
# if cfg['num_repeat'] == 3:
#     r_1 = np.load(out_path + 'r_' + 'LSTM1' + '.npy')
#     kge_1 = np.load(out_path + 'kge_' + 'LSTM1' + '.npy')
#     rmse_1 = np.load(out_path + 'rmse_' + 'LSTM1' + '.npy')
#     bias_1 = np.load(out_path + 'bias_' + 'LSTM1' + '.npy')
#     nse_1 = np.load(out_path + 'nse_' + 'LSTM1' + '.npy')
#
#     r_2 = np.load(out_path + 'r_' + 'LSTM2' + '.npy')
#     kge_2 = np.load(out_path + 'kge_' + 'LSTM2' + '.npy')
#     rmse_2 = np.load(out_path + 'rmse_' + 'LSTM2' + '.npy')
#     bias_2 = np.load(out_path + 'bias_' + 'LSTM2' + '.npy')
#     nse_2 = np.load(out_path + 'nse_' + 'LSTM2' + '.npy')
#
#     r_3 = np.load(out_path + 'r_' + 'LSTM3' + '.npy')
#     kge_3 = np.load(out_path + 'kge_' + 'LSTM3' + '.npy')
#     rmse_3 = np.load(out_path + 'rmse_' + 'LSTM3' + '.npy')
#     bias_3 = np.load(out_path + 'bias_' + 'LSTM3' + '.npy')
#     nse_3 = np.load(out_path + 'nse_' + 'LSTM3' + '.npy')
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


labels = ['1year','5years','10years','15years','20years']
colors = ['#EE9A49', '#EE9A49', '#EE9A49', '#EE9A49','#EE9A49', '#EE9A49']

# R

fig = plt.figure()
for i in range(cfg['num_repeat']):
    r_box=[]
    # if i==0:
    #     r_box.append(r_1[0][~np.isnan(r_1[0])])
    # elif i==1:
    #     r_box.append(r_2[0][~np.isnan(r_2[0])])
    # else:
    #     r_box.append(r_3[0][~np.isnan(r_3[0])])
    for num_repeat in range(5):
        r_box.append(r[num_repeat][i][~np.isnan(r[num_repeat][i])])
    data_r2 = r_box
    ax = plt.subplot(111)
    plt.ylabel('R')

    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)

    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(r_box[1])
    # ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    plt.savefig(cfg['Loss_path'] +'/'+ '_boxR{}.png'.format(i+1))
    plt.show()




#Nse

    nse_box=[]
    # if i==0:
    #     nse_box.append(nse_1[0][~np.isnan(nse_1[0])])
    # elif i==1:
    #     nse_box.append(nse_2[0][~np.isnan(nse_2[0])])
    # else:
    #     nse_box.append(nse_3[0][~np.isnan(nse_3[0])])
    for num_repeat in range(5):
        nse_box.append(nse[num_repeat][i][~np.isnan(nse[num_repeat][i])])
    data_r2 = nse_box
    ax = plt.subplot(111)
    plt.ylabel('Nse')

    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)

    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(nse_box[1])
    # ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    plt.savefig(cfg['Loss_path'] +'/'+ '_boxNse{}.png'.format(i+1))
    plt.show()


#Kge



    kge_box=[]
    # if i==0:
    #     kge_box.append(kge_1[0][~np.isnan(kge_1[0])])
    # elif i==1:
    #     kge_box.append(kge_2[0][~np.isnan(kge_2[0])])
    # else:
    #     kge_box.append(kge_3[0][~np.isnan(kge_3[0])])
    for num_repeat in range(5):
        kge_box.append(kge[num_repeat][i][~np.isnan(kge[num_repeat][i])])
    data_r2 = kge_box
    ax = plt.subplot(111)
    plt.ylabel('Kge')

    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)

    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(kge_box[1])
    # ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    plt.savefig(cfg['Loss_path'] +'/'+ '_boxKge{}.png'.format(i+1))
    plt.show()


#Rmse

    rmse_box=[]
    # if i==0:
    #     rmse_box.append(rmse_1[0][~np.isnan(rmse_1[0])])
    # elif i==1:
    #     rmse_box.append(rmse_2[0][~np.isnan(rmse_2[0])])
    # else:
    #     rmse_box.append(rmse_3[0][~np.isnan(rmse_3[0])])
    for num_repeat in range(5):
        rmse_box.append(rmse[num_repeat][i][~np.isnan(rmse[num_repeat][i])])
    data_r2 = rmse_box
    ax = plt.subplot(111)
    plt.ylabel('Rmse')

    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)

    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(rmse_box[1])
    # ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    plt.savefig(cfg['Loss_path'] +'/'+ '_boxRmse{}.png'.format(i+1))
    plt.show()



#Bias

    bias_box=[]
    # if i == 0:
    #     bias_box.append(bias_1[0][~np.isnan(bias_1[0])])
    # elif i == 1:
    #     bias_box.append(bias_2[0][~np.isnan(bias_2[0])])
    # else:
    #     bias_box.append(bias_3[0][~np.isnan(bias_3[0])])
    for num_repeat in range(5):
        bias_box.append(bias[num_repeat][i][~np.isnan(bias[num_repeat][i])])
    data_r2 = bias_box
    ax = plt.subplot(111)
    plt.ylabel('Bias')

    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)

    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(bias_box[1])

    # ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    plt.savefig(cfg['Loss_path'] +'/'+ '_boxBias{}.png'.format(i+1))

    plt.show()


print('Figure 1 : box plot completed!')