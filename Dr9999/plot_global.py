import pickle

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from mpl_toolkits.basemap import Basemap
import os
import numpy as np
from config import get_args
from sklearn.metrics import r2_score
from utils import GetKGE, GetNSE, GetPCC, _plotloss, _plotbox, _boxkge, _boxnse, _boxpcc, GetMAE, GetRMSE, _boxbias

def lon_transform(x):
    x_new = np.zeros(x.shape)
    x_new[:, :, :int(x.shape[2] / 2)] = x[:, :, int(x.shape[2] / 2):]
    x_new[:, :, int(x.shape[2] / 2):] = x[:, :, :int(x.shape[2] / 2)]
    return x_new


def two_dim_lon_transform(x):
    x_new = np.zeros(x.shape)
    x_new[:, :int(x.shape[1] / 2)] = x[:, int(x.shape[1] / 2):]
    x_new[:, int(x.shape[1] / 2):] = x[:, :int(x.shape[1] / 2)]
    return x_new




cfg = get_args()
PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'
file_name_mask = 'Mask with {sr} spatial resolution.npy'.format(sr=cfg['spatial_resolution'])
mask = np.load(PATH + file_name_mask)
mask = two_dim_lon_transform(mask)

out_path = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/' + cfg['workname'] + '/' + \
           cfg['modelname'] + '/focast_time ' + str(cfg['forcast_time']) + '/'
y_pred = np.load(out_path + '_predictions.npy', allow_pickle=True)



out_path_process = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/' + cfg[
    'workname'] + '/' + 'Process' + '/focast_time ' + str(cfg['forcast_time']) + '/'

name_pred = cfg['modelname']



y_test = np.load(out_path + 'observations.npy', allow_pickle=True)


name_test = 'Observations'
name_pred = cfg['modelname']

pltday = 135  # used for plt spatial distributions at 'pltday' day
# np.savetxt("/data/test/y_test.csv",y_test[0],delimiter=",")

# r_ = np.load(out_path+'r_'+cfg['modelname'] +'.npy')
# r_ = np.squeeze(r_)
y_pred_single = []
y_obs_single = []

y_pred_single1 = np.load(out_path + '_predictions_single1.npy', allow_pickle=True)
y_pred_single2 = np.load(out_path + '_predictions_single2.npy', allow_pickle=True)
y_pred_single.append(y_pred_single1)
y_pred_single.append(y_pred_single2)
y_obs_single1 = np.load(out_path + 'observations_single1.npy', allow_pickle=True)
y_obs_single2 = np.load(out_path + 'observations_single2.npy', allow_pickle=True)
y_obs_single.append(y_obs_single1)
y_obs_single.append(y_obs_single2)
PATH = cfg['inputs_path'] + cfg['product'] + '/' + str(cfg['spatial_resolution']) + '/'

y_test = lon_transform(y_test[0])
y_pred = lon_transform(y_pred[0])
y_pred_single = lon_transform(y_pred_single[0])
y_obs_single = lon_transform(y_obs_single[0])
label = "V"


mask[-int(mask.shape[0] / 5.4):, :] = 0
min_map = np.min(y_test, axis=0)
max_map = np.max(y_test, axis=0)
mask[min_map == max_map] = 0

lat_file_name = 'lat_{s}.npy'.format(s=cfg['spatial_resolution'])
lon_file_name = 'lon_{s}.npy'.format(s=cfg['spatial_resolution'])

# gernate lon and lat
lat_ = np.load(PATH + lat_file_name)
lon_ = np.load(PATH + lon_file_name)
lon_ = np.linspace(-180, 179, int(y_pred.shape[2]))



# global

plt.figure
plt.figure(figsize=(8, 6))

lon, lat = np.meshgrid(lon_, lat_)
mask = mask[:,:,0]

m = Basemap(llcrnrlon=np.min(lon),
            llcrnrlat=np.min(lat),
            urcrnrlon=np.max(lon),
            urcrnrlat=np.max(lat))
m.drawcoastlines()
m.drawcountries()
parallels = np.arange(-90., 90., 18.)
meridians = np.arange(-180., 179., 36.)
m.drawparallels(parallels, labels=[False, True, True, False], dashes=[1, 400])
m.drawmeridians(meridians, labels=[True, False, False, True], dashes=[1, 400])
xi, yi = m(lon, lat)
print('xi is', xi)
nlat, nlon = y_test[0].shape
r2_time = np.full((nlat, nlon), np.nan)
kge_time = np.full((nlat, nlon), np.nan)
pcc_time = np.full((nlat, nlon), np.nan)
nse_time = np.full((nlat, nlon), np.nan)
mae_time = np.full((nlat, nlon), np.nan)
rmse_time = np.full((nlat, nlon), np.nan)

r2_single = np.full((nlat, nlon), np.nan)
kge_single = np.full((nlat, nlon), np.nan)
pcc_single = np.full((nlat, nlon), np.nan)
nse_single = np.full((nlat, nlon), np.nan)
mae_single = np.full((nlat, nlon), np.nan)
rmse_single = np.full((nlat, nlon), np.nan)


for q in range(nlat):
    for j in range(nlon):
        if not (np.isnan(y_test[:,q, j]).any()):
            y1 = y_pred[:, q, j]
            y2 = y_test[:, q, j]
            y1[np.isnan(y1)] = -9999
            y2[np.isnan(y2)] = -9999
            r2_time[q, j] = r2_score(y1,y2)
            kge_time[q, j] = GetKGE(y1, y2)
            nse_time[q, j] = GetNSE(y1, y2)
            rmse_time[q, j] = GetRMSE(y1, y2)

for s in range(nlat):
    for w in range(nlon):
        if not (np.isnan(y_obs_single[:, s, w]).any()):
            y2 = y_obs_single[:, s, w]
            y_single = y_pred_single[:, s, w]
            # y_single = y_pred_single2[:,q.j]
            y_single[np.isnan(y_single)] = -9999
            r2_single[s, w] = r2_score(y_single,y2)
            kge_single[s, w] = GetKGE(y_single, y2)
            nse_single[s, w] = GetNSE(y_single, y2)
            rmse_single[s, w] = GetRMSE(y_single, y2)




print('the average r2  is :', np.nanmedian(r2_time))
# r2_time[mask == 0] = -9999
# kge_time[mask == 0] = -9999
# nse_time[mask == 0] = -9999
# rmse_time[mask == 0] = -9999
#
# r2_single[mask == 0] = -9999
# kge_single[mask == 0] = -9999
# nse_single[mask == 0] = -9999
# rmse_single[mask == 0] = -9999
kge = (kge_time-kge_single)/np.abs(kge_single)*100
r2 = (r2_time - r2_single)/np.abs(r2_single)*100
nse = (nse_time-nse_single)/np.abs(nse_single)*100
rmse = (rmse_time-rmse_single)/np.abs(rmse_single)*100

r2[mask == 0] = -9999
kge[mask == 0] = -9999
nse[mask == 0] = -9999
rmse[mask == 0] = -9999




# kge
cs = m.contourf(xi, yi, kge, np.arange(-100, 100, 0.2), cmap='bwr')
# temp
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(200, 330, 10), cmap='jet')
# v
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(0, 0.6, 0.05), cmap='YlGnBu')
# e
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-0.06, 0.02, 0.005), cmap='YlGnBu')

#sshf
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-140, 141, 20), cmap='jet')
cbar = m.colorbar(cs, location='bottom', pad="10%")
# cbar.set_label('W/m$^{2}$')
# cbar.set_label('m$^{3}$/m$^{3}$')
# plt.title("Kge", fontsize=24)
plt.savefig(cfg['Loss_path'] + '/' + '{}_kge.png'.format(label))
# plt.savefig(out_path + name_test + '_spatial distributions.png')
print('Figure 2 : spatial distributions for predictions and observations completed!')
# plt.subplot(1, 4, 2)

plt.figure
plt.figure(figsize=(8, 6))
m = Basemap(llcrnrlon=np.min(lon),
            llcrnrlat=np.min(lat),
            urcrnrlon=np.max(lon),
            urcrnrlat=np.max(lat))
m.drawcoastlines()
m.drawcountries()
parallels = np.arange(-90., 90., 18.)
meridians = np.arange(-180., 179., 36.)
m.drawparallels(parallels, labels=[False, True, True, False], dashes=[1, 400])
m.drawmeridians(meridians, labels=[True, False, False, True], dashes=[1, 400])
xi, yi = m(lon, lat)
print('xi is', xi)

# r2

cs = m.contourf(xi, yi, r2, np.arange(-100, 100, 0.2), cmap='bwr')

# dif
# cs = m.contourf(xi, yi, y_mid, np.arange(-5, 5, 0.5), cmap='bwr')
# v
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(0, 0.6, 0.05), cmap='YlGnBu')
# e
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-0.06, 0.02, 0.005), cmap='YlGnBu')
#sshf
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-140, 141, 20), cmap='jet')

cbar = m.colorbar(cs, location='bottom', pad="10%")
# cbar.set_label('W/m$^{2}$')
# cbar.set_label('m$^{3}$/m$^{3}$')
# plt.title('Difference')
# plt.title('R2', fontsize=24)
plt.savefig(cfg['Loss_path'] + '/' + '{}_r2.png'.format(label))
# plt.savefig(out_path + name_test + '_spatial distributions.png')


# plt.subplot(1, 4, 3)
plt.figure
plt.figure(figsize=(8, 6))
m = Basemap(llcrnrlon=np.min(lon),
            llcrnrlat=np.min(lat),
            urcrnrlon=np.max(lon),
            urcrnrlat=np.max(lat))
m.drawcoastlines()
m.drawcountries()
parallels = np.arange(-90., 90., 18.)
meridians = np.arange(-180., 179., 36.)
m.drawparallels(parallels, labels=[False, True, True, False], dashes=[1, 400])
m.drawmeridians(meridians, labels=[True, False, False, True], dashes=[1, 400])
xi, yi = m(lon, lat)
print('xi is', xi)

# rmse

cs = m.contourf(xi, yi, rmse, np.arange(-100, 100, 0.2), cmap='bwr')

# temp
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(200, 330, 10), cmap='jet')
# v
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(0, 0.6, 0.05), cmap='YlGnBu')
# e
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-0.06, 0.02, 0.005), cmap='YlGnBu')
# sshf
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(-140, 141, 20), cmap='jet')
cbar = m.colorbar(cs, location='bottom', pad="10%")
# cbar.set_label('m$^{3}$/m$^{3}$')
print('the average rmse  is :', np.nanmedian(rmse))

# cbar.set_label('W/m$^{2}$')
# plt.title("RMSE", fontsize=24)
plt.savefig(cfg['Loss_path'] + '/' + '{}_rmse.png'.format(label))
# plt.subplot(1, 4, 4)
plt.figure
plt.figure(figsize=(8, 6))
m = Basemap(llcrnrlon=np.min(lon),
            llcrnrlat=np.min(lat),
            urcrnrlon=np.max(lon),
            urcrnrlat=np.max(lat))
m.drawcoastlines()
m.drawcountries()
parallels = np.arange(-90., 90., 18.)
meridians = np.arange(-180., 179., 36.)
m.drawparallels(parallels, labels=[False, True, True, False], dashes=[1, 400])
m.drawmeridians(meridians, labels=[True, False, False, True], dashes=[1, 400])
xi, yi = m(lon, lat)
print('xi is', xi)

# nse

cs = m.contourf(xi, yi, nse, np.arange(-100, 100, 0.2), cmap='bwr')

# temp
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(200, 330, 10), cmap='jet')
# v
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(0, 0.6, 0.05), cmap='YlGnBu')
# e
# cs = m.contourf(xi, yi, y_pred_pltday, np.arange(-0.06, 0.02, 0.005), cmap='YlGnBu')
# sshf
# cs = m.contourf(xi, yi, y_test_pltday, np.arange(-140, 141, 20), cmap='jet')
cbar = m.colorbar(cs, location='bottom', pad="10%")
# cbar.set_label('m$^{3}$/m$^{3}$')
print('the average nse_time  is :', np.nanmedian(nse))

# cbar.set_label('W/m$^{2}$')
# plt.title("Nse", fontsize=24)
# plt.savefig(out_path + name_test + '_spatial distributions.png')
print('Figure 2 : spatial distributions for predictions and observations completed!')
plt.savefig(cfg['Loss_path'] + '/' + '{}_nse.png'.format(label))
plt.show()
