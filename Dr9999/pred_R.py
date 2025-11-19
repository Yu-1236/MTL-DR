import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import unbiased_rmse, _bias, r2_score, _mse
from config import get_args
from utils import GetKGE, GetNSE, GetPCC, _plotloss, _plotbox, _boxkge, _boxnse, _boxpcc, GetMAE, GetRMSE, _boxbias
from loss import NaNMSELoss


def R(cfg):
    PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'
    file_name_mask = 'Mask with {sr} spatial resolution.npy'.format(sr=cfg['spatial_resolution'])
    mask = np.load(PATH + file_name_mask)
    diff_pred = []


    for day in range(1,15):

        out_path_mhl = cfg['inputs_path'] + cfg['product']  + '/' +"different_day"+'/'+"v"+str(day)+'/'+ cfg[
            'workname'] + '/' + cfg['modelname'] + '/focast_time ' + str(day - 1) + '/'

        y_pred_mhls = np.load(out_path_mhl + '_predictions.npy')
        diff_pred.append(y_pred_mhls)
    pred_1 = diff_pred[0]
    nt, nlat, nlon = pred_1.shape
    all_r = []
    for day in range(1,14):
        pred_other = diff_pred[day]

        r_mhls = np.full((nlat, nlon), np.nan)
        for i in range(nlat):
            for j in range(nlon):
                if not (np.isnan(pred_1[:, i, j]).any()):
                    r_mhls[i, j] = np.corrcoef(pred_1[:, i, j], pred_other[:, i, j])[0, 1]
        all_r.append(r_mhls)
        print('the average r between day 1 an day ',day+1,' is :', np.nanmedian(all_r[day-1]))


#     for dayy in range(14):
#         pred_1 = diff_pred[dayy]
#         nt, nlat, nlon = pred_1.shape
#         all_r = []
#         for day in range(14):
#             if dayy != day:
#                 pred_other = diff_pred[day]
#
#                 r_mhls = np.full((nlat, nlon), np.nan)
#                 for i in range(nlat):
#                     for j in range(nlon):
#                         if not (np.isnan(pred_1[:, i, j]).any()):
#                             r_mhls[i, j] = np.corrcoef(pred_1[:, i, j], pred_other[:, i, j])[0, 1]
#                 all_r.append(r_mhls)
#                 print('the average r between day',dayy+1,' an day ',day+1,' is :', np.nanmedian(all_r[day-1]))
#         print("new group")
if __name__ == '__main__':
    cfg = get_args()
    R(cfg)