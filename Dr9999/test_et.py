import numpy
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
    diff_ture = []

    for day in range(1,15):

        out_path_mhl = cfg['inputs_path'] + cfg['product']  + '/' +"different_day"+'/'+"v"+str(day)+'/'+ cfg[
            'workname'] + '/' + cfg['modelname'] + '/focast_time ' + str(day - 1) + '/'

        y_pred_mhls = np.load(out_path_mhl + '_predictions_s.npy', allow_pickle=True)
        y_test_mhls = np.load(out_path_mhl + 'observations_s.npy', allow_pickle=True)
        diff_pred.append(y_pred_mhls[0])
        diff_ture.append(numpy.array(y_test_mhls[0]))
    print("Ddd")

if __name__ == '__main__':
    cfg = get_args()
    R(cfg)