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

def lon_transform(x):
    x_new = np.zeros(x.shape)
    x_new[:, :, :int(x.shape[2] / 2)] = x[:, :, int(x.shape[2] / 2):]
    x_new[:, :, int(x.shape[2] / 2):] = x[:, :, :int(x.shape[2] / 2)]
    return x_new

def two_dim_lon_transform(x):
  x_new = np.zeros(x.shape)
  x_new[:,:int(x.shape[1]/2)] = x[:,int(x.shape[1]/2):]
  x_new[:,int(x.shape[1]/2):] = x[:,:int(x.shape[1]/2)]
  return x_new

def postprocess(cfg):
    PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'
    file_name_mask = 'Mask with {sr} spatial resolution.npy'.format(sr=cfg['spatial_resolution'])
    mask = np.load(PATH + file_name_mask)
    # ------------------------------------------------------------------------------------------------------------------------------
    if cfg['modelname'] in ['MHLSTMModel', 'MSLSTMModel', 'SoftMTLv1','MMOE','LSTM','MTLCNN','MTLConvLSTMModel','MTANmodel','CrossStitchNet','CNN','ConvLSTM']:
        # if cfg['modelname'] == 'KDE_LSTM':
        print('KDE_MTLModel ---> ')
        out_path_mhl = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/' + cfg[
            'workname'] + '/' + cfg['modelname'] + '/focast_time ' + str(cfg['forcast_time']) + '/'
        # y_pred_mhls = np.load(out_path_mhl + '_predictions_s.npy')
        # y_test_mhls = np.load(out_path_mhl + 'observations_s.npy')
        if cfg['modelname'] in ['LSTM','CNN','ConvLSTM']:
            y_pred_mhls = np.load(out_path_mhl + '_predictions.npy')
            y_test_mhls = np.load(out_path_mhl + 'observations.npy')
        elif cfg['label'][0] in ['volumetric_soil_water_layer_1'] and cfg['label'][1] in ['total_evaporation']:
            with open(out_path_mhl + '_predictions_s.npy', 'rb') as f:
                y_pred_mhls = pickle.load(f)
            with open(out_path_mhl + 'observations_s.npy', 'rb') as f:
                y_test_mhls = pickle.load(f)

        else:
            y_pred_mhls = np.load(out_path_mhl + '_predictions_s.npy',allow_pickle=True)
            y_test_mhls = np.load(out_path_mhl + 'observations_s.npy',allow_pickle=True)

        model = torch.load((out_path_mhl + cfg['modelname'] + '_para.pkl'),map_location=torch.device('cuda:0'))

        y_pred_mhls = np.array(y_pred_mhls)
        y_test_mhls = np.array(y_test_mhls)


        # if cfg['modelname'] in ['CrossStitchNet']:
        #     for i in range(2):
        #         mask = y_test_mhls[i] == y_test_mhls[i]
        #         y_pred_mhls[i] = y_pred_mhls[i][mask]
        #         y_test_mhls[i] = y_test_mhls[i][mask]
        if cfg['modelname'] in ['LSTM','CNN','ConvLSTM']:
            nt, nlat, nlon = y_test_mhls.shape
        else:
            nt, nlat, nlon = y_test_mhls[0].shape
            # y_test_mhls[1] = np.array(y_test_mhls)[1]
            # y_test_mhls[0] = np.array(y_test_mhls)[0]

        # 将数组或者矩阵存储为csv文件可以使用如下代码实现：
        #
        # numpy.savetxt('new.csv', my_matrix, delimiter=',')


        # y_pred_mhle = np.load(out_path_mhl + '_predictions_e.npy')
        # y_test_mhle = np.load(out_path_mhl + 'observations_e.npy')

        # print('y_pred_mhls='+y_pred_mhls.shape,'y_pred_mhlv'+y_pred_mhlv.shape,'y_est'+ y_test_mhl.shape)
        # get shape

        # mask
        # mask=y_test_mhl==y_test_mhl
        # cal perf
        # r2_mhls = np.full((nlat, nlon), np.nan)
        # urmse_mhls = np.full((nlat, nlon), np.nan)
        print(model)


        r_step = []
        r2_step = []
        kge_step = []
        nse_step = []
        rmse_step = []
        bias_step = []
        lossmse = torch.nn.MSELoss()
        if cfg['multi_step'] == 7:
            for step in range(cfg['multi_step']):
                r = []
                kge = []
                nse = []
                pcc = []
                loss_test = []
                r2 = []
                rmse = []
                bias = []
                for num_repeat in range(cfg['num_repeat']):
                    r_mhls = np.full((nlat, nlon), np.nan)
                    loss_time = np.full((nlat, nlon), np.nan)
                    kge_time = np.full((nlat, nlon), np.nan)
                    pcc_time = np.full((nlat, nlon), np.nan)
                    nse_time = np.full((nlat, nlon), np.nan)
                    r2_time = np.full((nlat, nlon), np.nan)
                    rmse_time = np.full((nlat, nlon), np.nan)
                    bias_time = np.full((nlat, nlon), np.nan)
                    for i in range(nlat):
                        for j in range(nlon):
                            if not (np.isnan((y_test_mhls[num_repeat,step:, i, j]).any())):
                                r_mhls[i, j] = np.corrcoef(y_test_mhls[num_repeat,step:, i, j], y_pred_mhls[:-step or None, i, j, num_repeat, step])[0, 1]
                                r2_time[i, j] = r2_score(y_test_mhls[num_repeat,step:, i, j], y_pred_mhls[:-step or None, i, j, num_repeat, step])
                                kge_time[i, j] = GetKGE(y_pred_mhls[:-step or None, i, j, num_repeat, step], y_test_mhls[num_repeat,step:, i, j])
                                nse_time[i, j] = GetNSE(y_pred_mhls[:-step or None, i, j, num_repeat, step], y_test_mhls[num_repeat,step:, i, j])
                                rmse_time[i, j] = GetRMSE(y_pred_mhls[:-step or None, i, j, num_repeat, step], y_test_mhls[num_repeat,step:, i, j])
                                bias_time[i, j] = _bias(y_pred_mhls[:-step or None, i, j, num_repeat, step], y_test_mhls[num_repeat,step:, i, j])

                    kge.append(kge_time)
                    nse.append(nse_time)
                    r2.append(r2_time)
                    rmse.append(rmse_time)
                    bias.append(bias_time)
                    r.append(r_mhls)
                r_step.append(r)
                r2_step.append(r2)
                kge_step.append(kge)
                rmse_step.append(rmse)
                bias_step.append(bias)
                nse_step.append(nse)

        for step in range(cfg['multi_step']):
            for i in range(cfg['num_repeat']):
                # 第一行是去掉南极部分，后三行应该是去掉值不发生变化的地区
                y_test_lstm = lon_transform(y_test_mhls[i])
                mask[-int(mask.shape[0] / 5.4):, :] = 0
                min_map = np.min(y_test_lstm, axis=0)
                max_map = np.max(y_test_lstm, axis=0)
                mask[min_map == max_map] = 0
                r_step[step][i] = r_step[step][i][mask[:, :, i] == 1]
                kge_step[step][i] = kge_step[step][i][mask[:, :, i] == 1]
                nse_step[step][i] = nse_step[step][i][mask[:, :, i] == 1]
                r2_step[step][i] = r2_step[step][i][mask[:, :, i] == 1]
                rmse_step[step][i] = rmse_step[step][i][mask[:, :, i] == 1]
                bias_step[step][i] =  bias_step[step][i][mask[:, :, i] == 1]
                print('the average r in day ',step + 1,'of', cfg['label'][i], 'model is :', np.nanmedian(r_step[step][i]))
                print('the average kge in day ',step + 1,' of', cfg['label'][i], 'model is :', np.nanmedian(kge_step[step][i]))
                print('the average nse in day ',step + 1,'of', cfg['label'][i], 'model is :', np.nanmedian(nse_step[step][i]))
                print('the average r2 in day ',step + 1,'of', cfg['label'][i], 'model is :', np.nanmedian(r2_step[step][i]))
                print('the average rmse  in day ',step + 1,'of', cfg['label'][i], 'model is :', np.nanmedian(rmse_step[step][i]))
                print('the average bias  in day ',step + 1,'of', cfg['label'][i], 'model is :', np.nanmedian(bias_step[step][i]))
            if cfg['label'][1] in ['total_evaporation']:
                with open(out_path_mhl + 'r_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(r_step, f)
                with open(out_path_mhl + 'r2_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(r2_step, f)
                with open(out_path_mhl + 'kge_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(kge_step, f)
                with open(out_path_mhl + 'bias_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(bias_step, f)
                with open(out_path_mhl + 'rmse_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(rmse_step, f)
                with open(out_path_mhl + 'nse_' + cfg['modelname'] + '.npy', 'wb') as f:
                    pickle.dump(nse_step, f)
            else:
                np.save(out_path_mhl + 'r_' + cfg['modelname'] + '.npy', r_step)
                np.save(out_path_mhl + 'r2_' + cfg['modelname'] + '.npy', r2_step)
                np.save(out_path_mhl + 'kge_' + cfg['modelname'] + '.npy', kge_step)
                np.save(out_path_mhl + 'bias_' + cfg['modelname'] + '.npy', bias_step)
                np.save(out_path_mhl + 'rmse_' + cfg['modelname'] + '.npy', rmse_step)
                np.save(out_path_mhl + 'nse_' + cfg['modelname'] + '.npy', nse_step)

if __name__ == '__main__':
    cfg = get_args()
    postprocess(cfg)