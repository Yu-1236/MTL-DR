
import os
import pickle

import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import unbiased_rmse, _bias, r2_score, _mse
from config import get_args
from utils import GetKGE, GetNSE, GetPCC, _plotloss, _plotbox, _boxkge, _boxnse, _boxpcc, GetMAE, GetRMSE, _boxbias
from loss import NaNMSELoss
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from mpl_toolkits.basemap import Basemap
import os

import numpy as np
from config import get_args

cfg = get_args()
out_path = cfg['eval_path']+'/'

r = []
r2 = []
kge = []
rmse = []
bias = []
nse = []
if cfg['num_repeat']!=1:
    if cfg['label'][1] in ['total_evaporation']:
        with open(out_path+'r_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            r_1 = pickle.load(f)
        with open(out_path+'r2_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            r2_1 = pickle.load(f)
        with open(out_path+'kge_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            kge_1 = pickle.load(f)
        with open(out_path+'rmse_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            rmse_1 = pickle.load(f)
        with open(out_path+'bias_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            bias_1 = pickle.load(f)
        with open(out_path+'nse_'+cfg['modelname'] +'1'+'.npy', 'rb') as f:
            nse_1 = pickle.load(f)

        with open(out_path+'r_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            r_2 = pickle.load(f)
        with open(out_path+'r2_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            r2_2 = pickle.load(f)
        with open(out_path+'kge_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            kge_2 = pickle.load(f)
        with open(out_path+'rmse_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            rmse_2 = pickle.load(f)
        with open(out_path+'bias_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            bias_2 = pickle.load(f)
        with open(out_path+'nse_'+cfg['modelname'] +'2'+'.npy', 'rb') as f:
            nse_2 = pickle.load(f)

        with open(out_path+'r_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            r_3 = pickle.load(f)
        with open(out_path+'r2_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            r2_3 = pickle.load(f)
        with open(out_path+'kge_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            kge_3 = pickle.load(f)
        with open(out_path+'rmse_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            rmse_3 = pickle.load(f)
        with open(out_path+'bias_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            bias_3 = pickle.load(f)
        with open(out_path+'nse_'+cfg['modelname'] +'3'+'.npy', 'rb') as f:
            nse_3 = pickle.load(f)

        with open(out_path+'r_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            r_4 = pickle.load(f)
        with open(out_path+'r2_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            r2_4 = pickle.load(f)
        with open(out_path+'kge_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            kge_4 = pickle.load(f)
        with open(out_path+'rmse_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            rmse_4 = pickle.load(f)
        with open(out_path+'bias_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            bias_4 = pickle.load(f)
        with open(out_path+'nse_'+cfg['modelname'] +'4'+'.npy', 'rb') as f:
            nse_4 = pickle.load(f)

        with open(out_path+'r_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            r_5 = pickle.load(f)
        with open(out_path+'r2_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            r2_5 = pickle.load(f)
        with open(out_path+'kge_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            kge_5 = pickle.load(f)
        with open(out_path+'rmse_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            rmse_5 = pickle.load(f)
        with open(out_path+'bias_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            bias_5 = pickle.load(f)
        with open(out_path+'nse_'+cfg['modelname'] +'5'+'.npy', 'rb') as f:
            nse_5 = pickle.load(f)

    else:
        r_1 = np.load(out_path+'r_'+cfg['modelname'] +'1'+'.npy',encoding='bytes', allow_pickle=True)
        r2_1 = np.load(out_path+'r2_'+cfg['modelname'] +'1'+'.npy',encoding='bytes', allow_pickle=True)
        kge_1 = np.load(out_path+'kge_'+cfg['modelname'] +'1'+'.npy',encoding='bytes', allow_pickle=True)
        rmse_1 = np.load(out_path+'rmse_'+cfg['modelname']+'1' +'.npy',encoding='bytes', allow_pickle=True)
        bias_1 = np.load(out_path+'bias_'+cfg['modelname'] +'1'+'.npy',encoding='bytes', allow_pickle=True)
        nse_1 = np.load(out_path+'nse_'+cfg['modelname'] +'1'+'.npy',encoding='bytes', allow_pickle=True)

        r_2 = np.load(out_path+'r_'+cfg['modelname'] +'2'+'.npy',encoding='bytes', allow_pickle=True)
        r2_2 = np.load(out_path+'r2_'+cfg['modelname'] +'2'+'.npy',encoding='bytes', allow_pickle=True)
        kge_2 = np.load(out_path+'kge_'+cfg['modelname'] +'2'+'.npy',encoding='bytes', allow_pickle=True)
        # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_2[2]))
        rmse_2 = np.load(out_path+'rmse_'+cfg['modelname']+'2' +'.npy',encoding='bytes', allow_pickle=True)
        bias_2 = np.load(out_path+'bias_'+cfg['modelname'] +'2'+'.npy',encoding='bytes', allow_pickle=True)
        nse_2 = np.load(out_path+'nse_'+cfg['modelname'] +'2'+'.npy',encoding='bytes', allow_pickle=True)

        r_3 = np.load(out_path+'r_'+cfg['modelname'] +'3'+'.npy',encoding='bytes', allow_pickle=True)
        r2_3 = np.load(out_path+'r2_'+cfg['modelname'] +'3'+'.npy',encoding='bytes', allow_pickle=True)
        kge_3 = np.load(out_path+'kge_'+cfg['modelname'] +'3'+'.npy',encoding='bytes', allow_pickle=True)
        # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_3[2]))

        rmse_3 = np.load(out_path+'rmse_'+cfg['modelname']+'3' +'.npy',encoding='bytes', allow_pickle=True)
        bias_3 = np.load(out_path+'bias_'+cfg['modelname'] +'3'+'.npy',encoding='bytes', allow_pickle=True)
        nse_3 = np.load(out_path+'nse_'+cfg['modelname'] +'3'+'.npy',encoding='bytes', allow_pickle=True)

        r_4 = np.load(out_path+'r_'+cfg['modelname'] +'4'+'.npy',encoding='bytes', allow_pickle=True)
        r2_4 = np.load(out_path+'r2_'+cfg['modelname'] +'4'+'.npy',encoding='bytes', allow_pickle=True)
        kge_4 = np.load(out_path+'kge_'+cfg['modelname'] +'4'+'.npy',encoding='bytes', allow_pickle=True)
        # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_4[2]))

        rmse_4 = np.load(out_path+'rmse_'+cfg['modelname']+'4' +'.npy',encoding='bytes', allow_pickle=True)
        bias_4 = np.load(out_path+'bias_'+cfg['modelname'] +'4'+'.npy',encoding='bytes', allow_pickle=True)
        nse_4 = np.load(out_path+'nse_'+cfg['modelname'] +'4'+'.npy',encoding='bytes', allow_pickle=True)

        r_5 = np.load(out_path+'r_'+cfg['modelname'] +'5'+'.npy',encoding='bytes', allow_pickle=True)
        r2_5 = np.load(out_path+'r2_'+cfg['modelname'] +'5'+'.npy',encoding='bytes', allow_pickle=True)
        kge_5 = np.load(out_path+'kge_'+cfg['modelname'] +'5'+'.npy',encoding='bytes', allow_pickle=True)
        # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_5[2]))

        rmse_5 = np.load(out_path+'rmse_'+cfg['modelname']+'5' +'.npy',encoding='bytes', allow_pickle=True)
        bias_5 = np.load(out_path+'bias_'+cfg['modelname'] +'5'+'.npy',encoding='bytes', allow_pickle=True)
        nse_5 = np.load(out_path+'nse_'+cfg['modelname'] +'5'+'.npy',encoding='bytes', allow_pickle=True)
else :
    r_1 = np.load(out_path + 'r_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)
    r2_1 = np.load(out_path + 'r2_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)
    kge_1 = np.load(out_path + 'kge_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)
    rmse_1 = np.load(out_path + 'rmse_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)
    bias_1 = np.load(out_path + 'bias_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)
    nse_1 = np.load(out_path + 'nse_' + cfg['modelname'] + '1' + '.npy', encoding='bytes', allow_pickle=True)

    r_2 = np.load(out_path + 'r_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)
    r2_2 = np.load(out_path + 'r2_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)
    kge_2 = np.load(out_path + 'kge_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)
    # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_2[2]))
    rmse_2 = np.load(out_path + 'rmse_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)
    bias_2 = np.load(out_path + 'bias_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)
    nse_2 = np.load(out_path + 'nse_' + cfg['modelname'] + '2' + '.npy', encoding='bytes', allow_pickle=True)

    r_3 = np.load(out_path + 'r_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)
    r2_3 = np.load(out_path + 'r2_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)
    kge_3 = np.load(out_path + 'kge_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)
    # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_3[2]))

    rmse_3 = np.load(out_path + 'rmse_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)
    bias_3 = np.load(out_path + 'bias_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)
    nse_3 = np.load(out_path + 'nse_' + cfg['modelname'] + '3' + '.npy', encoding='bytes', allow_pickle=True)

    r_4 = np.load(out_path + 'r_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)
    r2_4 = np.load(out_path + 'r2_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)
    kge_4 = np.load(out_path + 'kge_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)
    # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_4[2]))

    rmse_4 = np.load(out_path + 'rmse_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)
    bias_4 = np.load(out_path + 'bias_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)
    nse_4 = np.load(out_path + 'nse_' + cfg['modelname'] + '4' + '.npy', encoding='bytes', allow_pickle=True)

    r_5 = np.load(out_path + 'r_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)
    r2_5 = np.load(out_path + 'r2_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)
    kge_5 = np.load(out_path + 'kge_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)
    # print('the average kge of', cfg['label'][2], 'model is :', np.nanmedian(kge_5[2]))

    rmse_5 = np.load(out_path + 'rmse_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)
    bias_5 = np.load(out_path + 'bias_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)
    nse_5 = np.load(out_path + 'nse_' + cfg['modelname'] + '5' + '.npy', encoding='bytes', allow_pickle=True)


for i in range(cfg["num_repeat"]):
    rt = r_1[i]+r_2[i]+r_3[i]+r_4[i]+r_5[i]
    r2t = r2_1[i]+r2_2[i]+r2_3[i]+r2_4[i]+r2_5[i]
    kget=kge_1[i]+kge_2[i]+kge_3[i]+kge_4[i]+kge_5[i]
    rmset = rmse_1[i]+rmse_2[i]+rmse_3[i]+rmse_4[i]+rmse_5[i]
    biast = bias_1[i]+bias_2[i]+bias_3[i]+bias_4[i]+bias_5[i]
    nset = nse_1[i]+nse_2[i]+nse_3[i]+nse_4[i]+nse_5[i]

    # print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r_1[i]))
    # print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r_2[i]))
    # print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r_3[i]))
    # print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r_4[i]))
    # print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r_5[i]))

    rt = rt /5
    r2t = r2t /5
    kget = kget/5
    rmset = rmset/5
    biast = biast/5
    nset = nset/5
    r.append(rt)
    r2.append(r2t)
    kge.append(kget)
    rmse.append(rmset)
    bias.append(biast)
    nse.append(nset)
    if cfg['num_repeat'] != 1:
        if cfg['label'][1] in ['total_evaporation']:
            with open(out_path + 'r_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(r, f)
            with open(out_path + 'r2_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(r2, f)
            with open(out_path + 'kge_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(kge, f)
            with open(out_path + 'bias_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(bias, f)
            with open(out_path + 'rmse_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(rmse, f)
            with open(out_path + 'nse_' + cfg['modelname'] + '.npy', 'wb') as f:
                pickle.dump(nse, f)
        else:
            np.save(out_path + 'r_' + cfg['modelname'] + '.npy', r)
            np.save(out_path + 'r2_' + cfg['modelname'] + '.npy', r2)
            np.save(out_path + 'kge_' + cfg['modelname'] + '.npy', kge)
            np.save(out_path + 'bias_' + cfg['modelname'] + '.npy', bias)
            np.save(out_path + 'rmse_' + cfg['modelname'] + '.npy', rmse)
            np.save(out_path + 'nse_' + cfg['modelname'] + '.npy', nse)
    else:
        np.save(out_path + 'r_' + cfg['modelname'] + '.npy', r)
        np.save(out_path + 'r2_' + cfg['modelname'] + '.npy', r2)
        np.save(out_path + 'kge_' + cfg['modelname'] + '.npy', kge)
        np.save(out_path + 'bias_' + cfg['modelname'] + '.npy', bias)
        np.save(out_path + 'rmse_' + cfg['modelname'] + '.npy', rmse)
        np.save(out_path + 'nse_' + cfg['modelname'] + '.npy', nse)
    print('the average r of', cfg['label'][i], 'model is :', np.nanmedian(r[i]))
    print('the average r2 of', cfg['label'][i], 'model is :', np.nanmedian(r2[i]))
    print('the average kge of', cfg['label'][i], 'model is :', np.nanmedian(kge[i]))
    print('the average nse of', cfg['label'][i], 'model is :', np.nanmedian(nse[i]))
    print('the average rmse of', cfg['label'][i], 'model is :', np.nanmedian(rmse[i]))
    print('the average bias of', cfg['label'][i], 'model is :', np.nanmedian(bias[i]))



average_data = np.zeros((365, 45, 90))
