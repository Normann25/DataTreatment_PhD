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
# Paths
path = '../../../Data/Processed data/2026_vanillin-campaign/'
parent_path_raw = '../../../Data/2026/'
save_path = '../../../Figures/Vanillin/'
folders = file_list(parent_path_raw, '')
VL_folders = [f'{f}/' for f in folders if 'Vanillin' in f or 'vanillin' in f][3:-4]

# Timestamps
## Experiment duration
t_exp = [['2026-05-01 08:35', '2026-05-01 15:38'],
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
PTRMS_keys = ['260501_VL+UV_dry', '260429_VL+UV_85RH', '260507_VL+UV+seeds_dry', '260505_VL+UV+seeds_85RH']
DAQ_keys = ['DataDAQ_260501', 'DataDAQ_260429', 'DataDAQ_260507', 'DataDAQ_260505']

# Read data
SMPS = import_SMPS([''], path, 0, [0]*20 + [52]*16)
SMPS_raw = import_SMPS(VL_folders, parent_path_raw, 0, [52]*len(VL_folders))
PTRMS = import_PTRMS([''], path, False)
AMS = import_AMS([''], path, 0, '%Y-%m-%d %H:%M:%S')
AMS_raw = import_AMS(VL_folders, path, 0, '%d-%m-%Y %H:%M:%S')
DAQ = import_DAQ([''], path, 0)
timestamps = import_data(path, '', None, None, None)['timestamps']
timestamps = timestamps.drop(timestamps.index[timestamps['Exp ID'].isin([0.1, 0.2, 0.3])])
for key in timestamps.keys()[1:]:
    timestamps[key] = pd.to_datetime(timestamps[key], format = '%d-%m-%Y %H:%M')

for key in PTRMS.keys():
    parent_compound = PTRMS[key].keys()[3]
    fragments = list(PTRMS[key].keys()[:3]) + [PTRMS[key].keys()[5]]
    PTRMS[key]['VOC total'] = PTRMS[key][fragments+[parent_compound]].sum(axis = 1)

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

# AURA overview
fig1, ax1 = plot_AURA_overview(DAQ, DAQ_keys, SMPS_raw, SMPS_keys[0], PTRMS, PTRMS_keys, AMS_raw, AMS_keys, 
                               t_exp, t_HEPA, t_UV_on, 5, 4, RH, [(5, 100), (-0.5, 1.5)], save_path)
#%%
# SMPS number and mass timeseries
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
#%%
# AMS organic and sulfate timeseries
AMS_colors = ['#00cc00', '#ff0000', '#7f0073', '#ff00e6', '#009900', '#9039e6']
AMS_species = ['HROrg', 'HRSO4', 'familyCHO1', 'familyCHOgt1', 'familyCH', 'familyCHN']
species_labels = ['Total SOA', 'SO$_{4}^{2-}$', 'C$_{x}$H$_{y}$O$_{1}$', 'C$_{x}$H$_{y}$O$_{>1}$', 'C$_{x}$H$_{y}$', 'C$_{x}$H$_{y}$N$_{z}$']
fig3, ax3 = plt.subplots(2, 2, figsize = (6.3, 6))
for ax, bg_time, t_zero, t_off, key, label in zip(ax3.flatten(), t_HEPA, t_UV_on, t_UV_off, AMS_keys, ['a)', 'b)', 'c)', 'd)']):
    bg_df = time_filtered_conc(AMS_raw[key], AMS_species, bg_time)
    ax.axvspan(0, 240, color = 'yellow', alpha = 0.15, lw = 0, label = None)
    ax.set(xlim = (-100, 300), xlabel = 'Time (min)', ylabel = 'Concentration ($\mu$g m$^{-3}$)')
    time = (AMS_raw[key]['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    for specie, clr, specie_label in zip(AMS_species, AMS_colors, species_labels):
        ax.plot(time, AMS_raw[key][specie] - bg_df[specie].mean(), color = clr, label = specie_label, lw = 0.9)
    ax.text(0.05, 0.9, label, transform = ax.transAxes, fontsize = 12)
handles, labels = ax3[0][0].get_legend_handles_labels()
fig3.legend(handles, labels, loc='upper center', ncol = 6, borderpad = -0.1)
fig3.tight_layout(pad = 2)
fig3.savefig(f"{save_path}AMS_timeseries_v2.jpg", dpi = 600)
#%%
# Wall loss correction does not completely work
fig4, ax4 = plt.subplots(1, 2, figsize = (6.3, 3))
for ax, ylabel in zip(ax4, ['SMPS conc. ($\mu$g m$^{-3}$)', 'AMS conc. ($\mu$g m$^{-3}$)']):
    ax.axvspan(0, 240, color = 'yellow', alpha = 0.15, lw = 0, label = None)
    ax.set(xlim = (-50, 300), xlabel = 'Time (min)', ylabel = ylabel)
SMPS_minutes = (SMPS_raw[SMPS_keys[1][1]]['Time'] - pd.to_datetime(t_UV_on[1])) / pd.Timedelta(minutes = 1)
ax4[0].plot(SMPS_minutes, SMPS_raw[SMPS_keys[1][1]]['Total concentration'], 
         color = 'purple', lw = 1.2, label = 'Not corrected')
ax4[0].plot(SMPS_minutes, SMPS[SMPS_keys[1][1]]['Total concentration'], 
         color = 'purple', lw = 1.2, label = 'Corrected', ls = ':')
AMS_minutes = (AMS_raw[AMS_keys[1]]['Time'] - pd.to_datetime(t_UV_on[1])) / pd.Timedelta(minutes = 1)
ax4[1].plot(AMS_minutes, AMS_raw[AMS_keys[1]][AMS_species[0]], 
         color = AMS_colors[0], lw = 0.9, label = None)
ax4[1].plot(AMS_minutes, AMS[AMS_keys[1]][AMS_species[0]], 
         color = AMS_colors[0], lw = 0.9, label = None, ls = ':')
handles, labels = ax4[0].get_legend_handles_labels()
fig4.legend(handles, labels, loc='upper center', ncol = 2, borderpad = -0.1)
fig4.tight_layout()
fig4.savefig(f"{save_path}wall_loss_corr.jpg", dpi = 600)
#%%
# Organic to sulfate ratio
def plot_org_sulfate_ratio(nrows, ncols df, t_zero, t_UV_off, x_lim, title):
    if nrows > 1 or ncols > 1:
        fig, axes = plt.subplots(nrows, ncols, figt)
    time = (df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    total_mass = df['HROrg', 'HRSO4'].sum(axis = 1)
    org_fraction = df['HROrg'] / total_mass
    sulfate_fraction = df['HRSO4'] / total_mass

    ax.fill_between(time, 0, sulfate_fraction, facecolor = '#ff0000')
    ax.fill_between(time, np.ones(len(org_fraction)) - org_fraction, 1, facecolor = '#00cc00')
    if t_UV_off is not None:
        UV_off = (pd.to_datetime(t_UV_off) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
        ax.vlines(UV_off, 0, 1, linestyles = '--', color = 'k')
    ax.set(ylim = (0, 1), xlim = x_lim, xlabel = 'Time(min)', ylabel = 'Mass fraction', title = title)
    return

fig, axes = plt.subplots(1, 2, figsize = (6.3, 3))
for ax, key, t_zero, exp_label in zip(axes, AMS_keys[2:], t_UV_on[2:], RH[2:]):
    time = (AMS_raw[key]['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    total_mass = AMS_raw[key][AMS_species[:2]].sum(axis = 1)
    org_fraction = AMS_raw[key][AMS_species[0]] / total_mass
    sulfate_fraction = AMS_raw[key][AMS_species[1]] / total_mass
    ax.fill_between(time, 0, sulfate_fraction, facecolor = AMS_colors[1])
    ax.fill_between(time, np.ones(len(org_fraction))-org_fraction, 1, facecolor = AMS_colors[0])
    ax.vlines(240, 0, 1, linestyles = '--', color = 'k')
    ax.set(ylim = (0, 1), xlim = (-25, 300), xlabel = 'Time (min)', ylabel = 'Mass fraction', 
           title = f"{t_zero.split(' ')[0]} \n {exp_label}")
axes[1].legend(labels = [species_labels[1], 'Org'], bbox_to_anchor = (1.1, 1, 0, 0))
fig.tight_layout()
fig.savefig(f'{save_path}Org-sulfate_ratio.jpg', dpi = 600)
#%%
labels =  ['C$_{8}$H$_{8}$O$_{3}$H$^{+}$', 'C$_{5}$H$_{4}$H$^{+}$', 'C$_{6}$H$_{6}$O$_{2}$H$^{+}$', 
           'C$_{7}$H$_{8}$O$_{2}$H$^{+}$', 'C$_{8}$H$_{10}$O$_{4}$H$^{+}$']
exp_RH = ['dry', 'dry', '70% RH', '70% RH', '70% RH', '85% RH', '85% RH', 'dry', 'dry', '85% RH', '85% RH', 'dry', 'dry']

for key, row, RH in zip(PTRMS.keys(), timestamps.iterrows(), exp_RH):

    parent_compound = PTRMS[key].keys()[3]
    fragments = list(PTRMS[key].keys()[:3]) + [PTRMS[key].keys()[5]]
    if pd.to_datetime(row[1]['exp start']) < pd.to_datetime('2026-04-24'):
        t_exp_end = None
    else:
        t_exp_end = [f"{row[1]['UV off'] + pd.Timedelta(minutes = 10)}", row[1]['exp end']]
    t_fit = [f"{row[1]['UV on'] + pd.Timedelta(hours = 1)}", f"{row[1]['UV off'] - pd.Timedelta(minutes = 5)}"]
    fig, ax = plot_PTRMS_decay(PTRMS[key], parent_compound, fragments, labels, f"{row[1]['UV on']}", 
                               t_fit, t_exp_end, RH)

    fig.tight_layout()
    fig.savefig(f"{save_path}2026_PTRMS/{t_fit[0].split(' ')[0]}_VL_decay.jpg", dpi = 600)
#%%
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

for number_key, mass_key, ams_key, ptr_key, t in zip(SMPS_number, SMPS_mass, AMS_raw.keys(), PTRMS.keys(), timestamps.iterrows()):
    number = time_filtered_conc(SMPS_raw[number_key], ['Total concentration'], [t[1]['UV on'], t[1]['UV off']])
    mass = time_filtered_conc(SMPS_raw[mass_key], ['Total concentration'], [t[1]['UV on'], t[1]['UV off']])
    soa_mass = time_filtered_conc(AMS_raw[ams_key], ['HROrg'], [t[1]['UV on'], t[1]['UV off']])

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

    VOC_start = time_filtered_conc(PTRMS[ptr_key], ['VOC total'], [t[1]['UV on'] - pd.Timedelta(minutes = 5), t[1]['UV on']])
    VL_start, VL_std = VOC_start['VOC total'].mean(), VOC_start['VOC total'].std()

    VOC_end = time_filtered_conc(PTRMS[ptr_key], ['VOC total'],
                                 [t[1]['UV off'] - pd.Timedelta(minutes = 2), t[1]['UV off'] + pd.Timedelta(minutes = 2)])
    VL_end, VL_end_std = VOC_end['VOC total'].mean(), VOC_end['VOC total'].std()

    date = f"{t[1]['UV on']}".split(' ')[0]
    daq_key = f"DataDAQ_26{date.split('-')[1]}{date.split('-')[2]}"
    daq = time_filtered_conc(DAQ[daq_key], ['RH_Percent', 'Temp_C'], [t[1]['UV on'], t[1]['UV off']])
    RH_mean, RH_std = daq['RH_Percent'].mean(), daq['RH_Percent'].std()

    Y_SOA, Delta_VOC = SOA_yield(VL_start, VL_end, max_mass, 152.149, daq['Temp_C'].mean())

    print(date)
    print(f'Max number concentration: N_max = {max_number:.1f} +- {number_std:.2f} cm^-3')
    print(f'Max mass concentration: M_max = {max_mass:.2f} +- {mass_std:.4f} ug m^-3')
    print(f"Max SOA mass concentration: SOA_max = {max_soa:.2f} +- {soa_std:.4f} ug m^-3")
    print(f"VL start concentration: [VL]_0 = {VL_start:.1f} +- {VL_std:.2f} ppb")
    print(f'VOC consumed = {Delta_VOC:.1f} ppb')
    print(f"SOA yeild: Y = {Y_SOA:.1f}%")
    print(f'RH = {RH_mean:.1f} +- {RH_std:.3f}')
    print(f"T = {daq['Temp_C'].mean():.1f}")
