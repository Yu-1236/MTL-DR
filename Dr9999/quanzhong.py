import pickle

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from mpl_toolkits.basemap import Basemap
import os
from matplotlib.ticker import FuncFormatter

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



r2 = []
kge = []
rmse = []
bias = []
nse = []


def y_formatter(x, pos):
    return f"{x * 100:.2f}e-2"
if cfg['label'][0] in ['volumetric_soil_water_layer_1'] and cfg['label'][1] in ['total_evaporation']:
    for i in range(5):
        with open(out_path+'r2_'+cfg['modelname'] +'{}.npy'.format(i + 1), 'rb') as f:
            r2.append(pickle.load(f))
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
        r2.append(np.load(out_path+'r2_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        kge.append(np.load(out_path+'kge_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        rmse.append(np.load(out_path+'rmse_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        bias.append(np.load(out_path+'bias_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

        nse.append(np.load(out_path+'nse_'+cfg['modelname'] +'{}.npy'.format(i + 1), allow_pickle=True))

if cfg['num_repeat'] == 2:
    r2_1 = np.load(out_path + 'r2_' + 'LSTM1' + '.npy')
    kge_1 = np.load(out_path + 'kge_' + 'LSTM1' + '.npy')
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
    kge_1 = np.load(out_path + 'kge_' + 'LSTM1' + '.npy')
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
    'volumetric_soil_water_layer2_1': 'swvl1',
    'surface_net_solar_radiation': 'ssr',
    'surface_net_thermal_radiation': 'str',
    'skin_temperature': 'skt'
    # 添加更多的映射
}


labels = ['Single','28','37','55','73','82']
colors = ['#8b0000','#EE9A49', '#EE9A49', '#EE9A49', '#EE9A49','#EE9A49', '#EE9A49']

# R2


for i in range(cfg['num_repeat']):
    plt.figure(figsize=(12, 8))
    r2_box=[]
    if i==0:
        r2_box.append(r2_1[0][~np.isnan(r2_1[0])])
    elif i==1:
        r2_box.append(r2_2[0][~np.isnan(r2_2[0])])
    else:
        r2_box.append(r2_3[0][~np.isnan(r2_3[0])])
    for num_repeat in range(5):
        r2_box.append(r2[num_repeat][i][~np.isnan(r2[num_repeat][i])])
    data_r2 = r2_box
    ax = plt.subplot(111)
    # plt.ylabel('R')
    ax.set_title('R2',fontsize=24)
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
    median = np.nanmedian(r2_box[0])
    ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels,fontsize=24)

    patch_color = ['#8b0000','#EE9A49']
    patch_label = ['STL','MTL']
    legend_elements = [Patch(facecolor=color, edgecolor='black', label=label) for color, label in zip(patch_color, patch_label)]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=20)

    plt.yticks(fontsize=24)
    # plt.savefig(cfg['Loss_path'] +'/'+ '_boxR{}.png'.format(i+1))
    plt.show()




#NSE
    plt.figure(figsize=(12, 8))
    nse_box=[]
    if i==0:
        nse_box.append(nse_1[0][~np.isnan(nse_1[0])])
    elif i==1:
        nse_box.append(nse_2[0][~np.isnan(nse_2[0])])
    else:
        nse_box.append(nse_3[0][~np.isnan(nse_3[0])])
    for num_repeat in range(5):
        nse_box.append(nse[num_repeat][i][~np.isnan(nse[num_repeat][i])])
    data_r2 = nse_box
    ax = plt.subplot(111)
    plt.yticks(fontsize=24)
    # plt.ylabel('NSE')
    ax.set_title('NSE',fontsize=24)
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
    median = np.nanmedian(nse_box[0])
    ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels,fontsize=24)

    legend_elements = [Patch(facecolor=color, edgecolor='black', label=label) for color, label in zip(patch_color, patch_label)]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=20)

    # plt.savefig(cfg['Loss_path'] +'/'+ '_boxNse{}.png'.format(i+1))
    plt.show()


#KGE

    plt.figure(figsize=(12, 8))
    kge_box=[]
    if i==0:
        kge_box.append(kge_1[0][~np.isnan(kge_1[0])])
    elif i==1:
        kge_box.append(kge_2[0][~np.isnan(kge_2[0])])
    else:
        kge_box.append(kge_3[0][~np.isnan(kge_3[0])])
    for num_repeat in range(5):
        kge_box.append(kge[num_repeat][i][~np.isnan(kge[num_repeat][i])])
    data_r2 = kge_box
    ax = plt.subplot(111)
    # plt.ylabel('KGE')
    ax.set_title('KGE',fontsize=24)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['top'].set_linewidth(2)
    plt.yticks(fontsize=24)
    f = ax.boxplot(data_r2,
               notch=None,
               widths=0.5,
               patch_artist=True,
               showfliers=False,
               medianprops={'color': 'black'},
                   boxprops={'edgecolor': 'black', 'linewidth': 2}
                   )
    median = np.nanmedian(kge_box[0])
    ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels,fontsize=24)

    legend_elements = [Patch(facecolor=color, edgecolor='black', label=label) for color, label in zip(patch_color, patch_label)]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=20)

    # plt.savefig(cfg['Loss_path'] +'/'+ '_boxKge{}.png'.format(i+1))
    plt.show()


#RMSE
    plt.figure(figsize=(12, 8))
    rmse_box=[]
    if i==0:
        rmse_box.append(rmse_1[0][~np.isnan(rmse_1[0])])
    elif i==1:
        rmse_box.append(rmse_2[0][~np.isnan(rmse_2[0])])
    else:
        rmse_box.append(rmse_3[0][~np.isnan(rmse_3[0])])
    for num_repeat in range(5):
        rmse_box.append(rmse[num_repeat][i][~np.isnan(rmse[num_repeat][i])])


    data_r2 = rmse_box
    ax = plt.subplot(111)
    # plt.ylabel('RMSE')
    ax.set_title('RMSE',fontsize=24)
    plt.yticks(fontsize=24)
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
    median = np.nanmedian(rmse_box[0])
    if median < 0.01:
        formatter = FuncFormatter(y_formatter)
        ax.yaxis.set_major_formatter(formatter)
    ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels,fontsize=24)

    legend_elements = [Patch(facecolor=color, edgecolor='black', label=label) for color, label in zip(patch_color, patch_label)]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=20)

    # plt.savefig(cfg['Loss_path'] +'/'+ '_boxRmse{}.png'.format(i+1))
    plt.show()



#bias
    plt.figure(figsize=(12, 8))
    bias_box=[]
    if i == 0:
        bias_box.append(bias_1[0][~np.isnan(bias_1[0])])
    elif i == 1:
        bias_box.append(bias_2[0][~np.isnan(bias_2[0])])
    else:
        bias_box.append(bias_3[0][~np.isnan(bias_3[0])])
    for num_repeat in range(5):
        bias_box.append(bias[num_repeat][i][~np.isnan(bias[num_repeat][i])])


    data_r2 = bias_box
    ax = plt.subplot(111)
    # plt.ylabel('bias')
    ax.set_title('bias',fontsize=24)
    plt.yticks(fontsize=24)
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
    median = np.nanmedian(bias_box[0])
    if median < 0.01:
        formatter = FuncFormatter(y_formatter)
        ax.yaxis.set_major_formatter(formatter)
    ax.axhline(y=median, color='blue', linestyle='--', label='Median Line')  # 延长中位线

    for box, c in zip(f['boxes'], colors):  # 对箱线图设置颜色
        box.set(color=c, linewidth=2)
        box.set(facecolor=c)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels,fontsize=24)

    legend_elements = [Patch(facecolor=color, edgecolor='black', label=label) for color, label in zip(patch_color, patch_label)]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=20)

    # plt.savefig(cfg['Loss_path'] +'/'+ '_boxBias{}.png'.format(i+1))

    plt.show()


print('Figure 1 : box plot completed!')