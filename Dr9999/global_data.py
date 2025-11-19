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

p1 = np.load(out_path + '_predictions' + '1' + '.npy', encoding='bytes', allow_pickle=True)
p2 = np.load(out_path + '_predictions' + '2' + '.npy', encoding='bytes', allow_pickle=True)
p3 = np.load(out_path + '_predictions' + '3' + '.npy', encoding='bytes', allow_pickle=True)
p4 = np.load(out_path + '_predictions' + '4' + '.npy', encoding='bytes', allow_pickle=True)
p5 = np.load(out_path + '_predictions' + '5' + '.npy', encoding='bytes', allow_pickle=True)

o1 = np.load(out_path + 'observations' + '1' + '.npy', encoding='bytes', allow_pickle=True)
o2 = np.load(out_path + 'observations' + '2' + '.npy', encoding='bytes', allow_pickle=True)
o3 = np.load(out_path + 'observations' + '3' + '.npy', encoding='bytes', allow_pickle=True)
o4 = np.load(out_path + 'observations' + '4' + '.npy', encoding='bytes', allow_pickle=True)
o5 = np.load(out_path + 'observations' + '5' + '.npy', encoding='bytes', allow_pickle=True)
#
# m1 = np.load(out_path + 'Mask with 1 spatial resolution' + '1' + '.npy', encoding='bytes', allow_pickle=True)
# m2 = np.load(out_path + 'Mask with 1 spatial resolution' + '2' + '.npy', encoding='bytes', allow_pickle=True)
# m3 = np.load(out_path + 'Mask with 1 spatial resolution' + '3' + '.npy', encoding='bytes', allow_pickle=True)
# m4 = np.load(out_path + 'Mask with 1 spatial resolution' + '4' + '.npy', encoding='bytes', allow_pickle=True)
# m5 = np.load(out_path + 'Mask with 1 spatial resolution' + '5' + '.npy', encoding='bytes', allow_pickle=True)



pre=[]
out=[]
# 单任务
p = p1+p2+p3+p4+p5
p = p/5
o = o1+o2+o3+o4+o5
o = o/5


# 多任务
# pt1 = p1[0]+p2[0]+p3[0]+p4[0]+p5[0]
# pt2 = p1[1]+p2[1]+p3[1]+p4[1]+p5[1]
# pt1 = pt1/5
# pt2 = pt2/5
#
# pre.append(pt1)
# pre.append(pt2)

# ot = o1+o2+o3+o4+o5
# ot = ot/5
#
# mt = m1+m2+m3+m4+m5
# mt = mt/5
# 单任务
np.save(out_path + '_predictions' + '.npy', p)
np.save(out_path + 'observations' + '.npy', o)

# 多任务
# np.save(out_path + '_predictions' + '.npy', pre)
# np.save(out_path + 'observations' + '.npy', ot)
# np.save(out_path + 'Mask with 1 spatial resolution' + '.npy', mt)