#%%
#%%
import xarray as xr
import pandas as pd
import numpy as np
# import proplot as pplot
import matplotlib.pyplot as plt
import cmaps
import matplotlib as mpl
#import cnmaps

import cartopy.crs as ccrs
import cartopy.feature as cfeature

import cartopy.io.shapereader as shpreader
from cartopy.feature import ShapelyFeature
from matplotlib.colors import ListedColormap
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


import warnings
warnings.filterwarnings('ignore')
#%%
def mask_ocean(data,label = 'ocean'):
    '''
    根据海陆分布数据中海洋或陆地的值，提取掩膜数据
    '''
    landsea = xr.open_dataset('/home/Fujian/hwjstu/landsea.nc')
    landsea = landsea['LSMASK']
    # --ds和地形数据分辨率不一致，需将地形数据插值
    landsea = landsea.interp(lat = data.lat.values,lon = data.lon.values)
    #np.savetxt('D:/python/non-uniform warming/dets.txt', landsea,fmt='%f',delimiter=',')
    # --利用地形掩盖海陆数据
    data.coords['mask'] = (('lat','lon'),landsea.values)
    if label =='land':
        data = data.where(data.mask<0.8)
    elif label == 'ocean':
        data = data.where(data.mask==1)  #需根据精确度的不同进行调整
    #print(data)
    return data

def mask_land_sea(data, mask_type='sea'):
    """
    使用NCL的landsea.nc掩膜文件来掩膜数据
    
    参数:
    data: xarray.DataArray - 输入数据，必须包含lat和lon坐标
    mask_type: str - 掩膜类型，'sea'表示mask海洋点，'land'表示mask陆地点
    """

    # 读取掩膜数据
    landsea_path         = r'/home/Fujian/hwjstu/landsea.nc'
    mask_ds              = xr.open_dataset(landsea_path)
    lsmask               = mask_ds['LSMASK']
    #print('lsmask',lsmask.values[3,:])
    
    # 将掩膜数据插值到目标数据的网格上,这里使用最近邻插值，因为掩膜是分类数据
    lsmask_regridded     = lsmask.interp(lat=data.lat, lon=data.lon, method='nearest', kwargs={"fill_value": "extrapolate"})
    #print('lsmask_regridded',lsmask_regridded.values[3,:])
    
    # 检查并处理NaN值
    nan_count            = np.isnan(lsmask_regridded.values).sum()
    print('nan_count',nan_count)
    if nan_count > 0:
        print(f"警告: 插值后出现 {nan_count} 个NaN值")     
        # 使用前向填充或后向填充
        lsmask_regridded = lsmask_regridded.ffill(dim='lon').bfill(dim='lon')
        lsmask_regridded = lsmask_regridded.ffill(dim='lat').bfill(dim='lat')
        print('lsmask处理NaN后:', lsmask_regridded.values[3,:])

    # 根据掩膜类型创建布尔掩膜
    if mask_type.lower()   == 'sea':
        # 保留陆地
        mask = lsmask_regridded.isin([1, 3, 4])
    elif mask_type.lower() == 'land':
        # 保留海洋
        mask = lsmask_regridded.isin([0, 2])
    else:
        raise ValueError("mask_type must be 'sea' or 'land'")
    
    # 再次检查掩码中的NaN
    #if np.isnan(mask.values).any():
    #    print("警告: 掩码中仍然存在NaN值")
    #    mask = mask.fillna(False)

    # 应用掩膜
    masked_data = data.where(mask)
    
    # 关闭掩膜文件
    mask_ds.close()
    
    return masked_data
# %%
pre_data = xr.open_dataset('/home/Fujian/hwjstu/Observations/CMAP/CMAP.precip.mon.mean.remap1.0.nc')
Pre_hua_series = np.loadtxt('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/Pre/pre_SCm_data_260130.txt')
Pre_hua = Pre_hua_series[:,1]
Pre_hua_detrend =  Pre_hua_series[:,2]
pre = pre_data.precip.loc['1979-04':'2024-06',10:60,60:180]
clim_pre = pre_data.precip.loc['1991-04':'2020-06',10:60,60:180]

pre_mask = mask_land_sea(pre, mask_type='sea')
pre_land = pre_mask.assign_coords(
    lon=(((pre_mask.lon + 180) % 360) - 180)
).sortby('lon')
 
clim_pre_mask = mask_land_sea(clim_pre, mask_type='sea')
clim_pre_land = clim_pre_mask.assign_coords(
    lon=(((clim_pre_mask.lon + 180) % 360) - 180)
).sortby('lon')
pre_lat = clim_pre_land['lat']
pre_lon = clim_pre_land['lon']

pre_mask_AMJ = (np.array(pre_land.loc[pre_land.time.dt.month.isin([4,5,6])])).reshape(46,3,len(pre_lat),len(pre_lon))
clim_pre_mask_AMJ = (np.array(clim_pre_land.loc[clim_pre_land.time.dt.month.isin([4,5,6])])).reshape(30,3,len(pre_lat),len(pre_lon))

pre_ano = pre_mask_AMJ[:,:,...]-np.nanmean(clim_pre_mask_AMJ[:,:,...],axis=0)
pre_ano_AMJ = np.nanmean(pre_ano,axis = 1)

#%%
SC_lat = pre_lat[12:20]
SC_lon = pre_lon[45:60]
pre_ano_SC_AMJ = pre_ano_AMJ[:,12:20,45:60]
year = np.arange(1979,2025)
pre_ano_AMJ_array = xr.DataArray(pre_ano_AMJ, coords=[year,pre_lat,pre_lon],dims=['time','lat','lon'])

def lat_mean(data, lat,lon):#3D
    ####对存在nan值的数据计算纬偏值
    cal_coslat = np.array(np.cos(np.deg2rad(lat))).reshape((1,len(lat),1))
    actual_lat = np.ones((len(lat),len(lon))) * cal_coslat
    ####挑选出原始数据中存在nan值的部分，并在coslat中体现
    actual_coslat = np.where(np.isnan(data),np.nan,actual_lat)
    actual_coslat = np.nansum(actual_coslat,axis=(1))####纬度平均
    ####coslat在中纬度地区不可能为0，且均大于0，那么可以直接将coslat中求和为0（均为np.nan值）部分再记为np.nan
    ####得到值为0的原因则是按axis计算，数据全是np.nan
    actual_coslat = np.where(actual_coslat==1,np.nan,actual_coslat)
    data_weight = np.nansum(data*cal_coslat,axis=(1))/actual_coslat#对纬度处理
    #对纬度进行求和，类似∑(a*s)/∑s(s为面积，a为变量)
    data_series = np.nanmean(data_weight,axis=(1))
    return data_series

def lat_mean_equiv(data, lat, lon):
    
    lat = np.asarray(lat)
    lon = np.asarray(lon)

    coslat = np.cos(np.deg2rad(lat))[None, :, None]

    weights = np.where(np.isnan(data), np.nan, coslat)

    num = np.nansum(data * weights, axis=(1, 2))
    den = np.nansum(weights, axis=(1, 2))

    result = np.where(den == 0, np.nan, num / den)
    return result



def calc_region_wgtmean(data, latS, latN, lonL, lonR):

    region_data       = data.sel(lat=slice(latS, latN), lon=slice(lonL, lonR))
    weights           = np.cos(np.deg2rad(region_data.lat))
    # 应用加权
    weighted_data     = region_data.weighted(weights)
    # 计算平均值
    result            = weighted_data.mean(dim=['lat', 'lon'])
    return result



latS_SC    = 22.           
latN_SC    = 30.
lonL_SC    = 105.       
lonR_SC    = 120.
pre_ano_SC_try = calc_region_wgtmean(pre_ano_AMJ_array, latS_SC, latN_SC, lonL_SC, lonR_SC)
pre_ano_SC_series = lat_mean_equiv(pre_ano_SC_AMJ,SC_lat,SC_lon)
new_pre_ano_SC_series = lat_mean(pre_ano_SC_AMJ,SC_lat,SC_lon)

# %%
import matplotlib.ticker as mticker
years = np.arange(1979,2025,1)
fig = plt.figure(figsize=(20,12))
ax = fig.add_axes([0.1, 0.1, 0.5, 0.4])
ax.plot(years,pre_ano_SC_try.values,color='k',linewidth=2.5, markersize=3,label='calc_region_wgtmean')
ax.plot(years,new_pre_ano_SC_series,color='blue',linewidth=2.5, markersize=3,label='lat_mean')
ax.plot(years,pre_ano_SC_series,color='red',linewidth=2.5, markersize=3,label='lat_mean_equiv')


ax.set_ylim(-2.2,4.4)
ax.set_yticks(np.arange(-2.2,4.6,0.2))
ax.minorticks_on()
ticklabels = ['','','-1.8','','','-1.2','','','-0.6','','','0','','','0.6','','','1.2','','','1.8','','','2.4','','','3','','','3.6','','','4.2','']
ax.yaxis.set_ticklabels(ticklabels)
lw=2
ax=plt.gca();#获得坐标轴的句柄
ax.spines['bottom'].set_linewidth(lw) 
ax.spines['left'].set_linewidth(lw)
ax.spines['right'].set_linewidth(lw)
ax.spines['top'].set_linewidth(lw)
size=20
bwith =2
ax.minorticks_on()
ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.5))
ax.tick_params(axis='both',which='major',labelsize=size-5,direction='in',length=6,width = bwith,pad=8,top=True,right=True)
ax.tick_params(axis='both',which='minor',direction='in',length=3,top=True,right=True,width = bwith-0.5)
    

ax.tick_params(axis='both',labelsize = 15,direction = 'in',pad = 2,top = True,right = True)
plt.xticks(fontsize=12,weight='bold')
plt.yticks(fontsize=12,weight='bold')
# plt.fill_between(years[0:51],-0.6,1.4,facecolor='gray', alpha=0.3)
plt.grid(linestyle='-.')
ax.axhline(y = 0, linestyle = "--", color = "black")
legend = plt.legend(loc='upper left',
                    fontsize=15,
                    handlelength=3,      # marker+线长
                    handletextpad=1,     # 线与文字间距
                    borderaxespad=1,
                    frameon=True,
                    framealpha=1,
                    edgecolor='black')
ax.set_title('Pre Anomaly',family = 'Arial',weight = 'bold',fontsize = 18)
# ax.set_ylabel("°C",fontsize=15,weight = 'bold')
ax.set_xlabel("Year",fontsize=15,weight = 'bold')
#%%