#%%
import sys
sys.path.append('../')
from read_data_functions import *
from plot_functions import *
from calculations import *
from grouping import *
plt.style.use('../Style.mplstyle')
plt.rcParams['font.family'] = 'Arial'
import warnings
warnings.filterwarnings('ignore')
pd.options.mode.chained_assignment = None  # suppress warnings
#%%
# # Paths, AU PC
# path = '../../../Data/Processed data/2026_vanillin-campaign/'
# parent_path_raw = '../../../Data/2026/'
# save_path = '../../../Figures/Vanillin/'
# folders = file_list(parent_path_raw, '')
# VL_folders = [f'{f}/' for f in folders if 'Vanillin' in f or 'vanillin' in f][3:-4]
# skiprows_raw = [52]*len(VL_folders)

# Paths, own PC
path = '../../../PhD/Data/2026_vanillin-campaign/'
parent_path_raw = f'{path}Raw/'
save_path = '../../Part-A/Figures/Results/Vanillin/'
VL_folders = ['']
skiprows_raw = [52]*26

# Timestamps
## Experiment duration
t_exp = [['2026-05-01 10:17', '2026-05-01 15:38'],
         ['2026-04-29 08:52', '2026-04-29 16:45'],
         ['2026-05-07 11:06', '2026-05-07 18:42'],
         ['2026-05-05 07:40', '2026-05-05 17:59']]
## Vanillin injection start
t_VL_inj = ['2026-05-01 08:40', '2026-04-29 10:02', '2026-05-07 11:17', '2026-05-05 10:45']
## UV on and off
t_UV_on = ['2026-05-01 10:38', '2026-04-29 11:45', '2026-05-07 13:41', '2026-05-05 12:55']
t_UV_off = ['2026-05-01 14:38', '2026-04-29 15:45', '2026-05-07 17:42', '2026-05-05 16:59']
## HEPA measurements on AMS
t_HEPA = [['2026-05-01 08:50', '2026-05-01 09:10'],
          ['2026-04-29 08:40', '2026-04-29 09:00'],
          ['2026-05-07 08:10', '2026-05-07 08:30'],
          ['2026-05-05 07:47', '2026-05-05 08:07']]

# Dataframe keys
SMPS_keys = [['260501_vanillin+UV_dry_number', '260429_vanillin+UV_RH85_number',
              '260507_vanillin+UV+seeds_dry_number', '260505_vanillin+UV+seeds_RH85_number'],
             ['260501_vanillin+UV_dry_mass', '260429_vanillin+UV_RH85_mass',
              '260507_vanillin+UV+seeds_dry_mass', '260505_vanillin+UV+seeds_RH85_mass']]
AMS_keys = ['260501_AMS_vanillin+UV_dry_TS', '260429_AMS_vanillin+UV_85RH_TS', 
            '260507_AMS_vanillin+UV+seeds_dry_TS', '260505_AMS_vanillin+UV+seeds_85RH_TS']
# PTRMS_keys = ['260501_VL+UV_dry_fragments', '260429_VL+UV_RH85_fragments', 
#               '', '']
DAQ_keys = ['DataDAQ_260501', 'DataDAQ_260429', 'DataDAQ_260507', 'DataDAQ_260505']

# Read data
SMPS = import_SMPS([''], path, 0, [0]*20 + [52]*16)
SMPS_raw = import_SMPS(VL_folders, parent_path_raw, 0, skiprows_raw)
# PTRMS = import_PTRMS([''], path)
AMS = import_AMS([''], path, '%Y-%m-%d %H:%M:%S', 0)
AMS_raw = import_AMS(VL_folders, parent_path_raw, '%d-%m-%Y %H:%M:%S', 0)
DAQ = import_DAQ([''], path, 0)

# Remove spikes from data
for i, key in enumerate(DAQ_keys):
    # SMPS
    for row, min_conc in zip(SMPS_keys, [10, 0.01]):
        temp = SMPS_raw[row[i]]
        temp.loc[temp['Total concentration'] <= min_conc, ['Median (nm)', 'Mean (nm)', 'Geo. Mean (nm)', 'Mode (nm)']] = np.nan
        SMPS_raw[row[i]] = remove_spikes_up(temp, ['Median (nm)', 'Mean (nm)', 'Geo. Mean (nm)', 'Mode (nm)'], 20)
    # DAQ
    DAQ[key] = remove_spikes(DAQ[key], ['Temp_C'], 5)
    if 'dry' in SMPS_keys[0][i]:
        RH_mask = DAQ[key]['RH_Percent'] < 0.005
        DAQ[key] = DAQ[key][RH_mask]

RH = ['dry', '85% RH', 'seeds, dry', 'seeds, 85% RH']

cmap = mpl.colormaps['viridis']
colors = cmap(np.linspace(0, 1, 6))
line_styles = ['-', (0, (1, 5)), (0, (5, 6)), (0, (3, 6, 1, 6))]

fig1, ax1 = plot_AURA_overview(DAQ, DAQ_keys, SMPS_raw, SMPS_keys[0], AMS_raw, AMS_keys, 
                               t_exp, t_HEPA, t_UV_on, 4, 4, RH, [(5, 100), (-0.5, 1.5)], save_path)

fig2, ax2 = plt.subplots(1, 2, figsize = (6.3, 3))
for ax in ax2:
    ax.axvspan(0, 240, color = 'yellow', alpha = 0.15, lw = 0, label = None)
for t_zero, t_off, number_key, mass_key, clr, label in zip(t_UV_on, t_UV_off, SMPS_keys[0], SMPS_keys[1], colors[:-2], RH):
    time = (SMPS_raw[number_key]['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    ax2[0].plot(time, SMPS_raw[number_key]['Total concentration'], color = clr, label = label, lw = 1.2)
    ax2[1].plot(time, SMPS_raw[mass_key]['Total concentration'], color = clr, label = label, lw = 1.2)
handles, labels = ax2[1].get_legend_handles_labels()
fig2.legend(handles, labels, loc='upper center', ncol = 4)
ax2[0].set(ylabel = 'N (# cm$^{-3}$)', xlim = (-100, 300), xlabel = 'Time (min)')
ax2[1].set(ylabel = 'M ($\mu$g m$^{-3}$)', xlim = (-100, 300), xlabel = 'Time (min)')
fig2.tight_layout()
fig2.savefig(f"{save_path}SMPS_timeseries.jpg", dpi = 600)

def color_yax(ax, clr, ylabel, twin_ax):
    if twin_ax == None:
        ax.tick_params(axis = 'y', labelcolor = clr, color = clr, which = 'both')
        ax.spines['left'].set_color(clr)
        ax.set_ylabel(ylabel, color = clr)
    else:
        ax.tick_params(axis = 'y', labelcolor = clr[0], color = clr[0], which = 'both')
        ax.spines['left'].set_color(clr[0])
        ax.spines['right'].set_color(clr[1])
        ax.set_ylabel(ylabel[0], color = clr[0])
        twin_ax.tick_params(axis = 'y', labelcolor = clr[1], color = clr[1], which = 'both')
        twin_ax.spines['left'].set_color(clr[0])
        twin_ax.spines['right'].set_color(clr[1])
        twin_ax.set_ylabel(ylabel[1], color = clr[1])
    return ax, twin_ax

fig3, ax3 = plt.subplots(2, 2, figsize = (6.3, 6))
for ax, bg_time, t_zero, t_off, key, label in zip(ax3.flatten(), t_HEPA, t_UV_on, t_UV_off, AMS_keys, ['a)', 'b)', 'c)', 'd)']):
    bg_df = time_filtered_conc(AMS_raw[key], 
                               ['HROrg', 'HRSO4', 'familyCHO1', 'familyCHOgt1', 'familyCH', 'familyCHN'], 
                               bg_time)
    ax.axvspan(0, 240, color = 'yellow', alpha = 0.15, lw = 0, label = None)
    ax.set(xlim = (-100, 300), xlabel = 'Time (min)', ylabel = 'Concentration ($\mu$g m$^{-3}$)')
    time = (AMS_raw[key]['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    ax.plot(time, AMS_raw[key]['HROrg'] - bg_df['HROrg'].mean(), 
            color = '#00cc00', label = 'Total SOA', lw = 0.9)
    ax.plot(time, AMS_raw[key]['HRSO4'] - bg_df['HRSO4'].mean(), 
            color = '#ff0000', label = 'SO$_{4}^{2-}$', lw = 0.9)
    ax.plot(time, AMS_raw[key]['familyCHO1'] - bg_df['familyCHO1'].mean(), 
            color = '#7f0073', label = 'C$_{x}$H$_{y}$O$_{1}$', lw = 0.9)
    ax.plot(time, AMS_raw[key]['familyCHOgt1'] - bg_df['familyCHOgt1'].mean(), 
            color = '#ff00e6', label = 'C$_{x}$H$_{y}$O$_{>1}$', lw = 0.9)
    ax.plot(time, AMS_raw[key]['familyCH'] - bg_df['familyCH'].mean(), 
            color = '#009900', label = 'C$_{x}$H$_{y}$', lw = 0.9)
    ax.plot(time, AMS_raw[key]['familyCHN'] - bg_df['familyCHN'].mean(), 
            color = '#9039e6', label = 'C$_{x}$H$_{y}$N$_{z}$', lw = 0.9)
    ax.text(0.05, 0.9, label, transform = ax.transAxes, fontsize = 12)
handles, labels = ax3[0][0].get_legend_handles_labels()
fig3.legend(handles, labels, loc='upper center', ncol = 6, borderpad = -0.1) #, handlelength = 2.25, columnspacing = 1.9
# color_yax(ax3[0][0], '#00cc00', 'Total SOA ($\mu$g m$^{-3}$)', None)
# color_yax(ax3[0][1], '#ff0000', 'SO$_{4}^{2-}$ ($\mu$g m$^{-3}$)', None)
# color_yax(ax3[1][0], '#7f0073', 'C$_{x}$H$_{y}$O$_{1}$ ($\mu$g m$^{-3}$)', None)
# color_yax(ax3[1][1], '#ff00e6', 'C$_{x}$H$_{y}$O$_{>1}$ ($\mu$g m$^{-3}$)', None)
# color_yax(ax3[2][0], '#009900', 'C$_{x}$H$_{y}$ ($\mu$g m$^{-3}$)', None)
# color_yax(ax3[2][1], '#9039e6', 'C$_{x}$H$_{y}$N$_{z}$ ($\mu$g m$^{-3}$)', None)
fig3.tight_layout(pad = 2)
fig3.savefig(f"{save_path}AMS_timeseries_v2.jpg", dpi = 600)

#%%
timestamps = [#['2026-01-13 14:36', '2026-01-13 18:25'],
              #['2026-01-15 11:10', '2026-01-15 17:10'],
              #['2026-01-16 12:44', '2026-01-16 17:56'],
              ['2026-04-21 11:28', '2026-04-21 17:01'],
              ['2026-04-22 10:42', '2026-04-22 16:14'],
              ['2026-04-23 11:58', '2026-04-23 15:59'],
              ['2026-04-27 12:16', '2026-04-27 16:21'],
              ['2026-04-28 12:35', '2026-04-28 16:36'],
              ['2026-04-29 11:45', '2026-04-29 15:45'],
              ['2026-04-30 12:47', '2026-04-30 16:47'],
              ['2026-05-01 10:38', '2026-05-01 14:38'],
              ['2026-05-04 10:10', '2026-05-04 14:11'],
              ['2026-05-05 12:55', '2026-05-05 16:59'],
              ['2026-05-06 11:16', '2026-05-06 15:23'],
              ['2026-05-07 13:41', '2026-05-07 17:42'],
              ['2026-05-08 11:20', '2026-05-08 15:20']]

SMPS_number = [#'260113-vanillin_number', '260115-vanillin+UV_number', '260116_vanillin+apinene+UV_number',
               '260421_vanillin+UV_dry_number', '260422_vanillin+UV_dry_number', '260423_Vanillin70ppb_UV_RH70_number',
               '260427_vanillin+UV_RH70_number', '260428_vanillin+UV_RH70_number', '260429_vanillin+UV_RH85_number', '260430_vanillin+UV_RH85_number', '260501_vanillin+UV_dry_number', '260504_vanillin+UV_dry_number',
               '260505_vanillin+UV+seeds_RH85_number', '260506_vanillin+UV+seeds_RH85_number', 
               '260507_vanillin+UV+seeds_dry_number', '260508_vanillin+UV+seeds_dry_number']

SMPS_mass = [#'260113-vanillin_mass', '260115-vanillin+UV_mass', '260116_vanillin+apinene+UV_mass',
             '260421_vanillin+UV_dry_mass', '260422_vanillin+UV_dry_mass', '260423_Vanillin70ppb_UV_RH70_mass',
             '260427_vanillin+UV_RH70_mass', '260428_vanillin+UV_RH70_mass', '260429_vanillin+UV_RH85_mass', '260430_vanillin+UV_RH85_mass', '260501_vanillin+UV_dry_mass', '260504_vanillin+UV_dry_mass', 
             '260505_vanillin+UV+seeds_RH85_mass', '260506_vanillin+UV+seeds_RH85_mass', 
             '260507_vanillin+UV+seeds_dry_mass', '260508_vanillin+UV+seeds_dry_mass']

for number_key, mass_key, ams_key, t in zip(SMPS_number, SMPS_mass, AMS_raw.keys(), timestamps):
    number = time_filtered_conc(SMPS_raw[number_key], ['Total concentration'], t)
    mass = time_filtered_conc(SMPS_raw[mass_key], ['Total concentration'], t)
    soa_mass = time_filtered_conc(AMS_raw[ams_key], ['HROrg'], t)

    t_max_number = number.loc[number['Total concentration'] == max(number['Total concentration']), 'Time']
    t_max_number = pd.to_datetime(t_max_number.iloc[0])
    t_max_number = [t_max_number - pd.Timedelta(minutes = 5), t_max_number + pd.Timedelta(minutes = 5)]
    number = time_filtered_conc(number, ['Total concentration'], t_max_number)
    max_number, number_std = number['Total concentration'].mean(), number['Total concentration'].std()

    t_max_mass = mass.loc[mass['Total concentration'] == max(mass['Total concentration']), 'Time']
    t_max_mass = pd.to_datetime(t_max_mass.iloc[0])
    t_max_mass = [t_max_mass - pd.Timedelta(minutes = 5), t_max_mass + pd.Timedelta(minutes = 5)]
    mass = time_filtered_conc(mass, ['Total concentration'], t_max_mass)
    max_mass, mass_std = mass['Total concentration'].mean(), mass['Total concentration'].std()

    t_max_soa = soa_mass.loc[soa_mass['HROrg'] == max(soa_mass['HROrg']), 'Time']
    t_max_soa = pd.to_datetime(t_max_soa.iloc[0])
    t_max_soa = [t_max_soa - pd.Timedelta(minutes = 5), t_max_soa + pd.Timedelta(minutes = 5)]
    soa_mass = time_filtered_conc(soa_mass, ['HROrg'], t_max_soa)
    max_soa, soa_std = soa_mass['HROrg'].mean(), soa_mass['HROrg'].std()

    print(f"{t[0].split(' ')[0]}")
    print(f"Max number concentration: N_max = {max_number:.1f} +- {number_std:.2f} cm^-3")
    print(f"Max mass concentration: M_max = {max_mass:.2f} +- {mass_std:.4f} ug m^-3")
    print(f"Max SOA mass concentration: SOA_max = {max_soa:.2f} +- {soa_std:.4f} ug m^-3")

    daq_key = f"DataDAQ_26{t[0].split('-')[1]}{t[0].split('-')[2].split(' ')[0]}"
    daq = time_filtered_conc(DAQ[daq_key], ['RH_Percent'], t)
    RH_mean, RH_std = daq['RH_Percent'].mean(), daq['RH_Percent'].std()
    print(f'RH = {RH_mean:.1f} +- {RH_std:.3f}')
