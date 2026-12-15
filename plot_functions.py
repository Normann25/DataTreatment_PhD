import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from matplotlib.colors import BoundaryNorm
import sys
import matplotlib.dates as mdates
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_axes_aligner import align
sys.path.append('..')
from calculations import *
#%%
def plot_inset(ax, height, loc, bb2a, plot_width, xdata, ydata, width, bar, timeseries, timestamps):
    inset_ax = inset_axes(ax,
                            width = plot_width, # width = % of parent_bbox
                            height = height, # height : 1 inch
                            loc = loc,
                            bbox_to_anchor = bb2a,
                            bbox_transform = ax.transAxes) # placement in figure
    if bar:
        artist = inset_ax.bar(xdata, ydata, width)
    
    if timeseries:
        start_time = pd.to_datetime(timestamps[0])
        end_time = pd.to_datetime(timestamps[1])
        time = pd.to_datetime(xdata)
        time_filter = (time >= start_time) & (time <= end_time)

        filtered_time = np.array(time[time_filter])
        conc = np.array(ydata)
        conc = pd.to_numeric(conc, errors='coerce')
        filtered_conc = conc[time_filter]
        artist = inset_ax.plot(filtered_time, filtered_conc)

        # Set the x-axis major formatter to a date format
        inset_ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    inset_ax.set(xlabel = None, ylabel = None)

    return artist, inset_ax

def plot_barchart(ax, means, stds, xticks, ax_label):
    n_lines = len(xticks)
    cmap = mpl.colormaps['viridis']
    colors = cmap(np.linspace(0, 1, n_lines))

    ax.bar(xticks, means, yerr = stds, color = colors)
    ax.set_ylabel(ax_label)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=-45, ha = 'left')
    ax.tick_params(axis = 'x', which = 'minor', bottom = False)

    return

def plot_multi_barchart(axes, means, stds, xticks, ax_label):
    for ax, key in zip(axes, means.keys()):
        plot_barchart(ax, means[key], stds[key], xticks, ax_label)

    return

def plot_heatmap(ax, df, df_keys, time, bin_means, cutpoint, t_zero):

    data = np.array(df[df_keys])
    
    if t_zero is not None:
        time = (pd.to_datetime(time) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)

    # generate 2d meshgrid for the x, y, and z data of the 3D color plot
    y, x = np.meshgrid(bin_means, time)
    
    # Fill the generated mesh with particle concentration data
    p1 = ax.pcolormesh(x, y, data, cmap='viridis', shading='nearest', norm=mpl.colors.LogNorm())  # vmin=y_min, vmax=y_max)

    if cutpoint != None:
        ax.hlines(cutpoint, time[0], time[-1], colors = 'white', linestyles = '--')

    if t_zero is not None:
        ax.set_xlabel('Time (min)')
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xticklabels(ax.get_xticklabels(), rotation=-45, ha="left")
        ax.set_xlabel("Time (HH:MM)")
        plt.subplots_adjust(hspace=0.05)
        
    # Make the y-scal logarithmic and set a label
    ax.set_yscale("log")
    ax.set_ylabel("Dp (nm)")
    return ax, p1

def plot_total(ax, df, conc_key, clr, t_zero):
    if t_zero is not None:
        time = (df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
        ax.plot(time, df[conc_key], lw = 1, color = clr)

        ax.set_xlabel('Time (min)')

    else:
        ax.plot(df['Time'], df[conc_key], lw = 1, color = clr)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xticklabels(ax.get_xticklabels(), rotation=-45, ha="left")
        ax.set_xlabel("Time (HH:MM)")
        plt.subplots_adjust(hspace=0.05)
    return ax

def plot_timeseries(fig, ax, df, df_keys, bin_means, datatype, timestamps, total, cutpoint, t_zero):

    if datatype == 'number and mass':
        df_number, df_mass = df[0], df[1]

        new_df_number = time_filtered_conc(df_number, df_keys, timestamps)
        new_df_mass = time_filtered_conc(df_mass, df_keys, timestamps)

        if total is not None:
            ax1, p1 = plot_heatmap(ax[0][0], new_df_number, df_keys, np.array(new_df_number['Time']), bin_means, cutpoint, t_zero)
            ax2, p2 = plot_heatmap(ax[0][1], new_df_mass, df_keys, np.array(new_df_mass['Time']), bin_means, cutpoint, t_zero)

            total_df_number = time_filtered_conc(df_number, [total], timestamps)
            ax3 = plot_total(ax[1], total_df_number, total, 'purple', t_zero)

            total_df_mass = time_filtered_conc(df_mass, [total], timestamps)    
            ax4 = plot_total(ax[1], total_df_mass, total, 'purple', t_zero)

            ax3.set_ylabel('Total number conc. (# cm$^{-3}$)')
            ax4.set_ylabel('Total mass conc. ($\mu$g m$^{-3}$)')

        else:
            ax1, p1 = plot_heatmap(ax[0], new_df_number, df_keys, np.array(new_df_number['Time']), bin_means, cutpoint, t_zero)
            ax2, p2 = plot_heatmap(ax[1], new_df_mass, df_keys, np.array(new_df_mass['Time']), bin_means, cutpoint, t_zero)

        # Insert coloarbar and label it
        col1 = fig.colorbar(p1, ax=ax1)
        col2 = fig.colorbar(p2, ax=ax2)

        col1.set_label('dN/dlogDp (# cm$^{-3}$)')
        col2.set_label('dM/dlogDp ($\mu$g m$^{-3}$)')

    else:
        new_df = time_filtered_conc(df, df_keys, timestamps)

        if total is not None:
            ax1, p1 = plot_heatmap(ax[0], new_df, df_keys, np.array(new_df['Time']), bin_means, cutpoint, t_zero)

            total_df = time_filtered_conc(df, [total], timestamps)             
            ax2 = plot_total(ax[1], total_df, total, 'purple', t_zero)

        else:
            ax1, p1 = plot_heatmap(ax, new_df, df_keys, np.array(new_df['Time']), bin_means, cutpoint, t_zero)

        # Insert coloarbar and label it
        col = fig.colorbar(p1, ax=ax1)
        if datatype == "number":
            col.set_label('dN/dlogDp (# cm$^{-3}$)')
            if total != None:
                ax2.set_ylabel('Total concentration (# cm$^{-3}$)')
        elif datatype == "mass":
            col.set_label('dM/dlogDp ($\mu$g m$^{-3}$)')
            if total != None:
                ax2.set_ylabel('Total concentration ($\mu$g m$^{-3}$)')


def plot_bin_mean(ax, timestamps, df_number, df_mass, df_keys, timelabel, bin_Dp, cut_point, mass):
    mean_number, std_number = bin_mean(timestamps, df_number, df_keys, timelabel)

    min_std_number = [m - std for m, std in zip(mean_number, std_number)]
    max_std_number = [m + std for m, std in zip(mean_number, std_number)]

    if cut_point == None:
        ax.fill_between(bin_Dp, min_std_number, max_std_number, alpha=0.2, color='tab:blue', linewidth=0)
        ax.plot(bin_Dp, mean_number, color='tab:blue', lw = 1)
    else:
        df_number = pd.DataFrame({'Bin mean': bin_Dp, 'Concentration': mean_number, 'Std min': min_std_number, 'Std max': max_std_number})
        
        lower_cut = df_number['Bin mean'] < cut_point
        upper_cut = df_number['Bin mean'] > cut_point

        ax.fill_between(df_number['Bin mean'][lower_cut], df_number['Std min'][lower_cut], df_number['Std max'][lower_cut], alpha=0.2, color='tab:blue', linewidth=0)
        ax.plot(df_number['Bin mean'][lower_cut], df_number['Concentration'][lower_cut], color='tab:blue', lw = 1.2)

        ax.fill_between(df_number['Bin mean'][upper_cut], df_number['Std min'][upper_cut], df_number['Std max'][upper_cut], alpha=0.2, color='tab:blue', linewidth=0)
        ax.plot(df_number['Bin mean'][upper_cut], df_number['Concentration'][upper_cut], color='tab:blue', lw = 1.2)

    # Explicitly set ylabel color for primary axis
    ax.tick_params(axis = 'y', labelcolor='tab:blue')
    ax.set_ylabel('dN/dlogDp (# cm$^{-3}$)', color='tab:blue')

    ax.set(xlabel='Particle diameter (nm)', xscale='log')

    if mass:
        mean_mass, std_mass = bin_mean(timestamps, df_mass, df_keys, timelabel)

        min_std_mass = [m - std for m, std in zip(mean_mass, std_mass)]
        max_std_mass = [m + std for m, std in zip(mean_mass, std_mass)]

        # Create a secondary y-axis for mass concentration
        ax2 = ax.twinx()
        
        # Plotting for the mass concentration
        if cut_point == None:
            ax2.fill_between(bin_Dp, min_std_mass, max_std_mass, alpha=0.2, color='red', linewidth=0)
            ax2.plot(bin_Dp, mean_mass, color='red', lw = 1)
        else:
            df_mass = pd.DataFrame({'Bin mean': bin_Dp, 'Concentration': mean_mass, 'Std min': min_std_mass, 'Std max': max_std_mass})
            
            lower_cut = df_mass['Bin mean'] < cut_point
            upper_cut = df_mass['Bin mean'] > cut_point

            ax2.fill_between(df_mass['Bin mean'][lower_cut], df_mass['Std min'][lower_cut], df_mass['Std max'][lower_cut], alpha=0.2, color='red', linewidth=0)
            ax2.plot(df_mass['Bin mean'][lower_cut], df_mass['Concentration'][lower_cut], color='red', lw = 1.2)

            ax2.fill_between(df_mass['Bin mean'][upper_cut], df_mass['Std min'][upper_cut], df_mass['Std max'][upper_cut], alpha=0.2, color='red', linewidth=0)
            ax2.plot(df_mass['Bin mean'][upper_cut], df_mass['Concentration'][upper_cut], color='red', lw = 1.2)

        ax2.tick_params(axis = 'y', labelcolor='red')

        # Explicitly set ylabel color for secondary axis
        ax2.set_ylabel('dM/dlogDp ($\mu$g m$^{-3}$)', color='red')  # Use axis_labels[2] for clarity

        # # Adjust the plotting range of two y axes
        # org1 = 0.0  # Origin of first axis
        # org2 = 0.0  # Origin of second axis
        # pos = 0.05  # Position the two origins are aligned
        # align.yaxes(ax, org1, ax2, org2, pos)
    
    else:
        ax2, mean_mass = 0, 0
    
    return mean_number, mean_mass, ax, ax2

def plot_running_sizedist(fig, ax, df, bins, axis_labels, run_length):
    
    data = np.array(df[df.keys()])
    n_lines = len(data)
    cmap = mpl.colormaps['plasma_r']
    colors = cmap(np.linspace(0, 1, n_lines))
    
    for i in range(n_lines):
        ax.plot(bins, data[i], color=colors[i], lw=1.2)

    # Create a scalar mappable for colorbar
    norm = mpl.colors.Normalize(vmin=run_length, vmax=run_length + (n_lines - 1) * run_length)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # Required for colorbar

    # Add colorbar to the figure
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label('Time (min)', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.tick_params(axis='both', labelsize=8)
    ax.set(xlabel=axis_labels[0], ylabel=axis_labels[1], xscale='log')
    
    return ax

def instrument_comparison(ax, x_data, y_data, label, ax_labels, forced_zero):
    x_plot = np.linspace(min(x_data), max(x_data), 1000)

    # ax.plot(x_plot, x_plot, color = 'grey', lw = 1, ls = '--', label = None)

    if forced_zero:
        fit_params, fit_errors, y_fit, y_errors, R2 = least_squares_reg(x_data, y_data, linear_forced_zero, False)
        print(f'f(x) = {fit_params[0]}x, R2 = {R2}')
    else:
        fit_params, fit_errors, y_fit, y_errors, R2 = least_squares_reg(x_data, y_data, linear, True)
        print(f'f(x) = {fit_params[0]}x + {fit_params[1]}, R2 = {R2}')

    ax.plot(x_plot, y_fit, color = 'k', lw = 1.2, label = 'Fit')
    ax.scatter(x_data, y_data, s=10, c='b', label = label)
    ax.legend()
    
    ax.set(xlabel = ax_labels[0], ylabel = ax_labels[1])
    
    return fit_params, fit_errors, R2

def vanKrevelen_OS(ax, rotation):
    O_C_ratio = np.linspace(0, 1.5, 100)

    for OS in np.linspace(-2, 2, 9): # Oxidation states from -2 to 2
        H_C_ratio = 2*O_C_ratio-OS
        ax.plot(O_C_ratio, H_C_ratio, color = 'lightgray', lw = 0.75, ls = '--', zorder = -10)
    
    OS_labels = ['OS = -2', 'OS = -1', 'OS = 0', 'OS = 1']
    OS_placement = [[0.037, 2.255], [0.55, 2.255], [1.05, 2.255], [1.27, 1.7]]
    for label, placement in zip(OS_labels, OS_placement):
        ax.text(placement[0], placement[1], label, rotation = rotation, fontsize = 7, color = 'darkgray')

    # Organic compound lines
    x = np.linspace(0, 1.5, 100)
    y1 = linear(x, 0, 2) # Alcohol/peroxide
    y2 = linear(x, -1, 2) # Carboxylic acid
    y3 = linear(x, -2, 2) # Carbonyls (aldehyde/ketone)

    compound_labels = ['slope = 0 \n + alcohol/peroxide', 'slope = -1 \n + carboxylic acid', 'slope = -2 \n + carbonyls']
    compound_placements = [[0.9, 1.97], [0.8, 1.05], [0.15, 1.05]]

    for i, y in enumerate([y1, y2, y3]):
        ax.plot(x, y, color = 'darkgray', lw = 0.75, zorder = -10)
        ax.text(compound_placements[i][0], compound_placements[i][1], 
                compound_labels[i], 
                bbox=dict(ec = 'gray', fc = 'white', lw = 0.5, pad = 0.5),
                color = 'gray', fontsize = 6)

    ax.set(xlim = (0,1.5), ylim = (1,2.55), xlabel = 'O:C', ylabel = 'H:C')
    return ax

def vanKrevelen_ts(df, df_keys, Org_DL, t_zero, timestamps, run_length, title):
    if Org_DL is not None:
        conc_mask = df[df_keys[2]] >= Org_DL
        df = df[conc_mask]
    HC_mask = df[df_keys[0]] >= 0
    OC_mask = df[df_keys[1]] >= 0
    df = df[HC_mask]
    df = df[OC_mask]

    new_df = time_filtered_conc(df, df_keys, timestamps)

    n_points = len(new_df['Time'])
    cmap = mpl.colormaps['viridis_r']
    if title is not None:
        fig, ax = plt.subplots(1, 2, figsize = (6.3, 3.07))
        fig.suptitle(title, fontsize = 14)
    else:
        fig, ax = plt.subplots(1,2, figsize = (6.3, 3))
    
    vanKrevelen_OS(ax[0], 63.5)

    c_ = np.linspace(1, n_points, n_points)
    ax[0].scatter(new_df[df_keys[1]], new_df[df_keys[0]], c = c_, cmap = cmap, s = 10)
    ax[1].scatter(new_df[df_keys[1]], new_df[df_keys[0]], c = c_, cmap = cmap, s = 10)

    # Create a scalar mappable for colorbar
    if t_zero is not None:
        time = (pd.to_datetime(new_df['Time']) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
        norm = mpl.colors.Normalize(vmin = min(time), vmax = max(time))
    else:
        norm = mpl.colors.Normalize(vmin=run_length, vmax=run_length + (n_points - 1) * run_length)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # Required for colorbar

    # Add colorbar to the figure
    cbar = fig.colorbar(sm, ax=ax[1], orientation='vertical')
    cbar.set_label('Time (min)', fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    ax[1].set(xlabel = 'O:C', ylabel = 'H:C')

    return fig, ax

def vanKrevelen_multi_exp(ax, data_dict, dict_keys, df_keys, Org_DL, timestamps, labels):
    n_exp = len(dict_keys)
    cmap = mpl.colormaps['viridis_r']
    colors = cmap(np.linspace(0, 1, n_exp+1))
    markers = ['o', 'v', '^', '<', '>', '8', 's', 'p', '*', 'h', 'H', 'D', 'd', 'P', 'X']

    for i, key in enumerate(dict_keys):
        conc_mask = data_dict[key][df_keys[2]] >= Org_DL
        df = data_dict[key][conc_mask]

        new_df = time_filtered_conc(df, df_keys, timestamps[i])
        rho = density_from_AMS(new_df[df_keys[0]], new_df[df_keys[1]])

        ax[0].scatter(new_df[df_keys[1]], new_df[df_keys[0]], color = colors[i], s = 10, marker = markers[i])
        ax[1].scatter(new_df[df_keys[2]], rho, color = colors[i], s = 10, marker = markers[i])

    ax[1].legend(labels = labels, fontsize = 8, frameon = True)   #, bbox_to_anchor = (1, 0, 0, 1))
    vanKrevelen_OS(ax[0], 60)
    ax[1].set(xlabel = 'Org conc ($\mu$g m$^{-3}$)', ylabel = 'Density (kg m$^{-3}$)')

    return ax

def plot_org_sulfate_ratio(ax, df, t_zero, t_UV_off, x_lim, title):
    time = (df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    total_mass = df[['HROrg', 'HRSO4']].sum(axis = 1)
    org_fraction = df['HROrg'] / total_mass
    sulfate_fraction = df['HRSO4'] / total_mass

    ax.fill_between(time, 0, sulfate_fraction, facecolor = '#ff0000')
    ax.fill_between(time, np.ones(len(org_fraction)) - org_fraction, 1, facecolor = '#00cc00')
    if t_UV_off is not None:
        UV_off = (pd.to_datetime(t_UV_off) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
        ax.vlines(UV_off, 0, 1, linestyles = '--', color = 'k')
    ax.set(ylim = (0, 1), xlim = x_lim, xlabel = 'Time(min)', ylabel = 'Mass fraction', title = title)

    return ax

def plot_AMS_mass_spec(data, dict_keys, save_path):
    nrows = len(dict_keys)

    colors = ['#009900', '#7f0073', '#ff00e6', '#9039e6', '#205f7f']    # CH, CHO1, CHOgt1, CHN, CHO1N
    labels = ['C$_{x}$H$_{y}$', 'C$_{x}$H$_{y}$O$_{1}$', 'C$_{x}$H$_{y}$O$_{>1}$', 'C$_{x}$H$_{y}$N$_{z}$', 'C$_{x}$H$_{y}$O$_{1}$N$_{z}$']

    fig, axes = plt.subplots(nrows, 1, figsize = (7, 2*nrows))

    for i, key in enumerate(dict_keys):      
        df = data[key].copy().fillna(0)
        for column in df.keys()[1:]:
            df.loc[df[column] < 0, [column]] = 0

        axes[i].text(0.02, 0.85, f'{key.split('_')[-1]}', transform = axes[i].transAxes)

        baseline = np.zeros((len(df[df.keys()[0]])))

        normalize = df[df.keys()[1:]].sum()

        scaled = df[df.keys()[0]] >= 60
        scaled_df = df[scaled]

        inset_ax = inset_axes(axes[i],
                              width = 3.5, 
                              height = 0.6,
                              loc = 'upper right',
                              bbox_to_anchor = (0.97, 0.9, 0, 0),
                              bbox_transform = axes[i].transAxes)

        for j, column in enumerate(df.keys()[1:]):
            df[column] = df[column] / sum(normalize)
            scaled_df[column] = scaled_df[column] / sum(normalize)

            axes[i].bar(df[df.keys()[0]], df[column], 0.75, color = colors[j], label = labels[j], bottom = baseline)
            inset_ax.bar(scaled_df[df.keys()[0]], scaled_df[column], 0.75, color = colors[j], label = labels[j], bottom = baseline[59:])

            baseline += df[column]

        axes[i].set(xlabel = 'm/z', ylabel = 'Relative intensity')

    axes[0].legend(ncols = len(labels), bbox_to_anchor = (1, 1.25, 0, 0))
    fig.tight_layout()
    fig.savefig(f'{save_path}{dict_keys[0].split('_')[0]}_AMS_MassSpec.jpg', dpi = 600)

    return fig, axes

def plot_PTRMS_decay(df, parent_compound, fragments, labels, t_zero, ts_fit, ts_exp_end, RH):
    temp = df

    if ts_exp_end == None:
        fig, axes = plt.subplots(2, 1, figsize = (6.3, 6))
    else:
        fig = plt.figure(figsize = (7, 6.5))
        axes = [plt.subplot(2, 1, 1), plt.subplot(2, 2, 3), plt.subplot(2, 2, 4)]

    if fragments != None:
        temp[parent_compound] = temp[fragments+[parent_compound]].sum(axis = 1)
        n_lines = len(labels) + 1
        cmap = mpl.colormaps['viridis']
        colors = cmap(np.linspace(0, 1, n_lines))
        scatter_color = colors[0]
        for color, compound in zip(colors[:-1], [parent_compound] + fragments):
            plot_total(axes[0], temp, compound, color, t_zero)
        axes[0].legend(labels = labels)
    else:
        scatter_color = 'indigo'
        plot_total(axes[0], temp, parent_compound, 'indigo', t_zero)
    axes[0].set(title = f'{t_zero.split(' ')[0]}, {RH}', ylabel = 'Concentration (ppb)')
    
    UV_on_df = running_mean(temp, [parent_compound], 'Time', '1min', ts_fit)[0]
    UV_on_df['Time'] = (pd.to_datetime(UV_on_df.index) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    UV_on_df = UV_on_df.reset_index(drop = True)
    quantile_UV_on = (UV_on_df[parent_compound] > UV_on_df[parent_compound].quantile(0.01)) & (UV_on_df[parent_compound] < UV_on_df[parent_compound].quantile(0.99))
    UV_on_df = UV_on_df[quantile_UV_on]

    axes[1].scatter(UV_on_df['Time'], np.log(UV_on_df[parent_compound]), color = scatter_color, s = 10)
    on_values, on_errors, on_fit, y_error, on_R2 = least_squares_reg(UV_on_df['Time'], np.log(UV_on_df[parent_compound]), 
                                                                     linear, True)
    axes[1].plot(UV_on_df['Time'], on_fit, color = 'k', lw = 1.2, ls = '--')
    axes[1].text(0.05, 0.075, f'ln[{labels[0]}] = {on_values[0]:.2e}t + {on_values[1]:.2f}', transform = axes[1].transAxes, bbox=dict(ec = 'white', fc = 'white', lw = 0.5, alpha = 0.9))
    axes[1].set_title('UV on', fontsize = 12)
    print(f'{t_zero.split(' ')[0]}, {RH}, UV on: ln[{labels[0]}] = ({on_values[0]:.2e}+-{on_errors[0]:.2e})t + ({on_values[1]:.2f}+-{on_errors[1]:.2f})')

    if ts_exp_end != None:
        UV_off_df = running_mean(temp, [parent_compound], 'Time', '1min', ts_exp_end)[0]
        UV_off_df['Time'] = (pd.to_datetime(UV_off_df.index) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
        UV_off_df = UV_off_df.reset_index(drop = True)
        quantile_UV_on = (UV_off_df[parent_compound] > UV_off_df[parent_compound].quantile(0.01)) & (UV_off_df[parent_compound] < UV_off_df[parent_compound].quantile(0.99))
        UV_off_df = UV_off_df[quantile_UV_on]

        axes[2].scatter(UV_off_df['Time'], np.log(UV_off_df[parent_compound]), color = scatter_color, s = 10)
        off_values, off_errors, off_fit, y_error, off_R2 = least_squares_reg(UV_off_df['Time'], 
                                                                             np.log(UV_off_df[parent_compound]), 
                                                                             linear, True)
        axes[2].plot(UV_off_df['Time'], off_fit, color = 'k', lw = 1.2, ls = '--')
        axes[2].text(0.05, 0.075, f'ln[{labels[0]}] = {off_values[0]:.2e}t + {off_values[1]:.2f}', transform = axes[2].transAxes, bbox=dict(ec = 'white', fc = 'white', lw = 0.5, alpha = 0.9))
        axes[2].set_title('UV off', fontsize = 12)
        print(f'{t_zero.split(' ')[0]}, {RH}, UV off: ln[{labels[0]}] = ({off_values[0]:.2e}+-{off_errors[0]:.2e})t + ({off_values[1]:.2f}+-{off_errors[1]:.2f})')

    for ax in axes[1:]:
        ax.set(xlabel = 'Time (min)', ylabel = f'ln[{labels[0]}]')

    return fig, axes

def plot_D9BuOh_decay(df, d9_key, averaging_time, timestamps):
    filtered_df, vOH, vdOH, fit_result, fit_error = calc_D9BuOH_decay(df, d9_key, averaging_time, timestamps)

    time_minutes = (pd.to_datetime(filtered_df['Time']) - pd.to_datetime(timestamps[0])) / pd.Timedelta(minutes = 1)

    fig, ax = plt.subplots(figsize = (5, 3.5))

    ax.fill_between(time_minutes, filtered_df['y_fit'] + filtered_df['y_error'], 
                    filtered_df['y_fit'] - filtered_df['y_error'],
                        alpha = 0.25, label = 'Error on fit', color = 'k', lw = 0)
    ax.plot(time_minutes, filtered_df['y_fit'], lw = 1, 
            label = ('Fit\n' f'OH = {vOH:.2e} ${{\pm}}$ {vdOH:.1e} molecules cm$^{{-3}}$'), color = 'k')
    ax.scatter(time_minutes, filtered_df['ln(I/I0)'], s = 10, label = f'Measured data', color = 'r')

    ax.legend(frameon = True)

    ax.set(xlabel = 'Time (min)', ylabel = r'ln$\frac{I}{I_{0}}$')

    return fig, ax

def plot_COS(df_AMS, AMS_DL, df_PTR, t_injection, t_zero, t_off):
    cmap = mpl.colormaps['viridis_r']
    colors = cmap(np.linspace(0, 1, 8))

    t_off = (pd.to_datetime(t_off) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)

    fig, axes = plt.subplots(2, 1, figsize = (6.5, 6.3))
    OC_ax = axes[0].twinx()

    axes[0].tick_params(axis = 'y', labelcolor = colors[5])
    axes[0].set_ylabel('H:C ratio', color = colors[5])
    OC_ax.tick_params(axis = 'y', labelcolor = colors[2])
    OC_ax.set_ylabel('O:C ratio', color = colors[2])

    for ax in axes:
        ax.axvspan(0, t_off, color = 'y', alpha = 0.15, lw = 0)
    
    if df_AMS is not None:
        time_filter = pd.to_datetime(df_AMS['Time']) >= pd.to_datetime(t_zero)
        filtered_df = df_AMS[time_filter]
        filtered_df = filtered_df[filtered_df['HROrg'] >= AMS_DL]

        COS = carbon_oxidation_state(filtered_df['Ratio_H_C'], O_C_ratio = filtered_df['Ratio_O_C'])
        time = (filtered_df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)

        axes[0].plot(time, filtered_df['Ratio_H_C'], color = colors[5], lw = 1, label = 'AMS H:C')
        OC_ax.plot(time, filtered_df['Ratio_O_C'], color = colors[2], lw = 1, label = 'AMS O:C')

        axes[1].plot(time, COS, color = colors[4], label = 'AMS')

    if df_PTR is not None:
            time_filter = pd.to_datetime(df_PTR['Time']) >= pd.to_datetime(t_injection)
            filtered_df = df_PTR[time_filter]
    
            COS = carbon_oxidation_state(filtered_df['Ratio_H_C'], O_C_ratio = filtered_df['Ratio_O_C'])
            time = (filtered_df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    
            axes[0].plot(time, filtered_df['Ratio_H_C'], color = colors[6], lw = 1, label = 'PTR-MS H:C')
            OC_ax.plot(time, filtered_df['Ratio_O_C'], color = colors[3], lw = 1, label = 'PTR-MS O:C')
    
            axes[1].plot(time, COS, color = colors[7], label = 'PTR-MS')

    for ax in axes:
        ax.legend(loc = 2)
        ax.set_xlabel('Time (min)')

    OC_ax.legend(loc = 1)
    axes[1].set_ylabel('Carbon oxidation state')

    return fig, axes, OC_ax

def plot_AURA_overview(daq, daq_keys, smps, smps_keys, ptr, ptr_keys, ams, ams_keys, timestamps, bg_timestamps, t_zero, nrows, ncols, RH, ylims, save_path):
    def plot_AURA(ax, twin_ax, daq, smps, ptr, ams, timestamps, bg_timestamps, t_zero, RH):
        if ams is not None:
            temp = ams.dropna()
            ams_bg = time_filtered_conc(temp, ['HROrg'], bg_timestamps)
            Org_DL = ams_bg['HROrg'].std() * 3
            temp.loc[temp['HROrg'] < Org_DL, ['Ratio_H_C', 'Ratio_O_C']] = np.nan
            ams_plot = time_filtered_conc(temp, ['Ratio_H_C', 'Ratio_O_C'], timestamps)

            plot_total(ax[4], ams_plot, 'Ratio_O_C', 'tab:cyan', t_zero)

        daq_plot = time_filtered_conc(daq, ['Temp_C', 'RH_Percent', 'Laser_Distance'], timestamps)
        smps_plot = time_filtered_conc(smps, ['Geo. Mean (nm)', 'Total concentration'], timestamps)
        ptr_plot = time_filtered_conc(ptr, ['VOC total'], timestamps)

        plot_total(ax[0], daq_plot, 'Temp_C', 'tab:red', t_zero)
        ax0_2 = twin_ax[0]
        plot_total(ax0_2, daq_plot, 'RH_Percent', 'tab:blue', t_zero)

        plot_total(ax[1], daq_plot, 'Laser_Distance', 'darkred', t_zero)

        plot_total(ax[2], smps_plot, 'Total concentration', 'purple', t_zero)
        ax2_2 = twin_ax[1]
        plot_total(ax2_2, smps_plot, 'Geo. Mean (nm)', 'green', t_zero)

        plot_total(ax[3], ptr_plot, 'VOC total', 'indigo', t_zero)

        ax[0].set_title(f'{t_zero.split(' ')[0]} \n {RH}')

        return

    def set_ax_titles(ax, twin_ax, nrows):

        ax[0].set_ylabel('T ($^{\circ}$C)', color = 'tab:red')
        twin_ax[0].set_ylabel('RH (%)', color = 'tab:blue')

        ax[1].set_ylabel('LD (cm)', color = 'darkred')

        ax[2].set_ylabel('N (# cm$^{-3}$)', color = 'purple')
        twin_ax[1].set_ylabel('D$_{p}$ (nm)', color = 'green')

        ax[3].set_ylabel('VOC (ppb)', color = 'indigo')

        if nrows >= 5:
            ax[4].set_ylabel('O:C', color = 'tab:cyan')

        return

    def set_ax_labelcolors(ax, twin_ax, nrows):

        ax[0].tick_params(axis = 'y', labelcolor = 'tab:red', color = 'tab:red', which = 'both')
        ax[0].spines['left'].set_color('tab:red')
        ax[0].spines['right'].set_color('tab:blue')
        ax[0].spines['left'].set_linewidth(0.9)
        ax[0].spines['right'].set_linewidth(0.9)
        ax[0].set_xlabel(None)
        twin_ax[0].tick_params(axis = 'y', labelcolor = 'tab:blue', color = 'tab:blue', which = 'both')
        twin_ax[0].spines['left'].set_color('tab:red')
        twin_ax[0].spines['right'].set_color('tab:blue')

        ax[1].tick_params(axis = 'y', labelcolor = 'darkred', color = 'darkred', which = 'both')
        ax[1].spines['left'].set_color('darkred')
        ax[1].spines['left'].set_linewidth(0.9)
        ax[1].set_xlabel(None)

        ax[2].tick_params(axis = 'y', labelcolor = 'purple', color = 'purple', which = 'both')
        ax[2].spines['left'].set_color('purple')
        ax[2].spines['right'].set_color('green')
        ax[2].spines['left'].set_linewidth(0.9)
        ax[2].spines['right'].set_linewidth(0.9)
        ax[2].set_xlabel(None)
        twin_ax[1].tick_params(axis = 'y', labelcolor = 'green', color = 'green', which = 'both')
        twin_ax[1].spines['left'].set_color('purple')
        twin_ax[1].spines['right'].set_color('green')

        ax[3].tick_params(axis = 'y', labelcolor = 'indigo', color = 'indigo', which = 'both')
        ax[3].spines['left'].set_color('indigo')
        ax[3].spines['left'].set_linewidth(0.9)

        if nrows >= 4:
            ax[3].set_xlabel(None)
            ax[4].tick_params(axis = 'y', labelcolor = 'tab:cyan', color = 'tab:cyan', which = 'both')
            ax[4].spines['left'].set_color('tab:cyan')
            ax[4].spines['left'].set_linewidth(0.9)

        return
    if ncols > 2:
        width = ncols*2.1
    else:
        width = 6
    fig, ax = plt.subplots(nrows, ncols, figsize = (width, nrows*2), sharex = 'col', sharey = 'row')

    if ncols > 1:
        twin_ax = []
        ax = ax.T
        for i in range(ncols):
            if ams is not None:
                ams_df, bg_time = ams[ams_keys[i]], bg_timestamps[i]
            else:
                ams_df, bg_time = None, None

            x_twins = [ax[i][0].twinx(), ax[i][2].twinx()]
            twin_ax.append(x_twins)

            plot_AURA(ax[i], x_twins, daq[daq_keys[i]], smps[smps_keys[i]], ptr[ptr_keys[i]], ams_df, 
                      timestamps[i], bg_time, t_zero[i], RH[i])
            set_ax_labelcolors(ax[i], x_twins, nrows)

        twin_ax[-1][1].set(ylim = ylims[0])
        if ams is not None:
            ax[0][-1].set(ylim = ylims[1])

        for row in np.array(twin_ax).T:
            ref_ax = row[-1]
            for x_twin in row[:-1]:
                x_twin.sharey(ref_ax)
                x_twin.tick_params(axis = 'y', which = 'both', labelright = False)

        set_ax_titles(ax[0], twin_ax[-1], nrows)
        date = f'{t_zero[0].split(' ')[0]}_{t_zero[-1].split(' ')[0]}'
    else:
        twin_ax = ax[0].twinx(), ax[2].twinx()
        plot_AURA(ax, twin_ax, daq, smps, ptr, ams, timestamps, bg_timestamps, t_zero, RH)
        set_ax_labelcolors(ax, twin_ax, nrows)
        set_ax_titles(ax, twin_ax, nrows)
        date = t_zero.split(' ')[0]

    fig.tight_layout()
    fig.savefig(f'{save_path}{date}_AURA_overview.jpg', dpi = 600)

    return fig, ax

def plot_SMPS(data, dictkeys, datatype, timestamps, run_length, RH, t_zero, nrows, ncols, save_path):
    fig_run_number, ax_run_number = plt.subplots(nrows, ncols, figsize = (3.5*ncols, 3*nrows))
    if 'mass' in datatype:
        fig_run_mass, ax_run_mass = plt.subplots(nrows, ncols, figsize = (3.5*ncols, 3*nrows))
    fig_mean, ax_mean = plt.subplots(nrows, ncols, figsize = (3.5*ncols, 3*nrows))
    axes_number, axes_mass = [], []
    
    for i, time in enumerate(timestamps):
        if datatype == 'number and mass':
            df_keys = data[dictkeys[0][i]].keys()[42:-1]
            
            running_number, temp = running_mean(data[dictkeys[0][i]], df_keys, 'Time', f'{run_length}min', [t_zero[i], time[1]])
            running_mass, temp = running_mean(data[dictkeys[1][i]], df_keys, 'Time', f'{run_length}min', [t_zero[i], time[1]])
        else:
            df_keys = data[dictkeys[i]].keys()[42:-1]

            running, temp = running_mean(data[dictkeys[i]], df_keys, 'Time', f'{run_length}min', [t_zero[i], time[1]])

        bin_means = []
        for key in df_keys:
            bin_means.append(float(key))

        if datatype == 'number and mass':
            temp_number, temp_mass = data[dictkeys[0][i]], data[dictkeys[1][i]]
            for key in df_keys:
                temp_number[key], temp_mass[key] = temp_number[key].replace(0, 10**(-1)).ffill(), temp_mass[key].replace(0, 10**(-3)).ffill()

            # Plot heatmap, total concentration, and geometric mean diameter for number
            fig1, axes1 = plt.subplots(2, 1, figsize = (6.3, 6))
            plot_timeseries(fig1, axes1, temp_number, df_keys, bin_means, 'number', time, 'Total concentration', None, t_zero[i])
            axes1[0].set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
            axes1[1].set_ylabel('Total number conc. (# cm$^{-3}$)', color = 'purple')
            axes1[1].tick_params(axis = 'y', labelcolor = 'purple')
            ax1_twin = axes1[1].twinx()
            geo_mean_number = time_filtered_conc(temp_number, ['Geo. Mean (nm)'], time)
            plot_total(ax1_twin, geo_mean_number, 'Geo. Mean (nm)', 'green', t_zero[i])
            ax1_twin.set_ylabel('Geo. mean D$_{p}$ (nm)', color = 'green')
            ax1_twin.tick_params(axis = 'y', labelcolor = 'green')
            fig1.tight_layout()
            fig1.savefig(f'{save_path}Timeseries_{dictkeys[0][i]}.jpg', dpi = 600)

            # Plot heatmap, total concentration, and geometric mean diameter for mass
            fig2, axes2 = plt.subplots(2, 1, figsize = (6.3, 6))
            plot_timeseries(fig2, axes2, temp_mass, df_keys, bin_means, 'mass', time, 'Total concentration', None, t_zero[i])
            axes2[0].set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
            axes2[1].set_ylabel('Total mass conc. ($\mu$g m$^{-3}$)', color = 'purple')
            axes2[1].tick_params(axis = 'y', labelcolor = 'purple')
            ax2_twin = axes2[1].twinx()
            geo_mean_mass = time_filtered_conc(temp_mass, ['Geo. Mean (nm)'], time)
            plot_total(ax2_twin, geo_mean_mass, 'Geo. Mean (nm)', 'green', t_zero[i])
            ax2_twin.set_ylabel('Geo. mean D$_{p}$ (nm)', color = 'green')
            ax2_twin.tick_params(axis = 'y', labelcolor = 'green')
            fig2.tight_layout()
            fig2.savefig(f'{save_path}Timeseries_{dictkeys[1][i]}.jpg', dpi = 600)

            # Plot mean size distributions
            if nrows > 1 or ncols > 1:
                ax = ax_mean.flatten()[i]
                ax_number, ax_mass = ax_run_number.flatten()[i], ax_run_mass.flatten()[i]
            else:
                ax = ax_mean
                ax_number, ax_mass = ax_run_number, ax_run_mass
            number, mass, ax3, ax3_2 = plot_bin_mean(ax, [t_zero[i], time[1]], data[dictkeys[0][i]], data[dictkeys[1][i]], df_keys, 'Time', bin_means, None, True)
            ax.set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
            axes_number.append(ax3)
            axes_mass.append(ax3_2)

            # Plot running size distributions
            plot_running_sizedist(fig_run_number, ax_number, running_number, bin_means, ['Diameter (nm)', 'dN/dlogDp (# cm$^{-3}$)'], run_length)
            plot_running_sizedist(fig_run_mass, ax_mass, running_mass, bin_means, ['Diameter (nm)', 'dM/dlogDp ($\mu$g m$^{-3}$)'], run_length)
            ax_number.set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
            ax_mass.set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')

        else:
            fig1, axes1 = plt.subplots(2, 1, figsize = (6.3, 6))
            plot_timeseries(fig1, axes1, data[dictkeys[i]], df_keys, bin_means, datatype, time, 'Total concentration', None, t_zero[i])
            axes1[0].set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
            fig1.tight_layout()
            fig1.savefig(f'{save_path}Timeseries_{dictkeys[i]}.jpg', dpi = 600)
            if datatype == 'number':
                axes1[1].set_ylabel('Total number conc. (# cm$^{-3}$)', color = 'purple')
            if datatype == 'mass':
                axes1[1].set_ylabel('Total mass conc. ($\mu$g m$^{-3}$)', color = 'purple')
            axes1[1].tick_params(axis = 'y', labelcolor = 'purple')
            ax1_twin = axes1[1].twinx()
            geo_mean = time_filtered_conc(data[dictkeys[i]], ['Geo. Mean (nm)'], time)
            plot_total(ax1_twin, geo_mean, 'Geo. Mean (nm)', 'green', t_zero[i])
            ax1_twin.set_ylabel('Geo. mean D$_{p}$ (nm)', color = 'green')
            ax1_twin.tick_params(axis = 'y', labelcolor = 'green')

            if datatype == 'number':
                if nrows > 1 or ncols > 1:
                    ax = ax_mean.flatten()[i]
                    ax_number = ax_run_number.flatten()[i]
                else:
                    ax = ax_mean
                    ax_number = ax_run_number

                number, mass, ax2, ax2_2 = plot_bin_mean(ax, [t_zero[i], time[1]], data[dictkeys[i]], None, df_keys, 'Time', bin_means, None, False)
                ax.set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
                axes_number.append(ax2)

                plot_running_sizedist(fig_run_number, ax_number, running, bin_means, ['Diameter (nm)', 'dN/dlogDp (# cm$^{-3}$)'], run_length)
                ax_number.set_title(f'{t_zero[i].split(' ')[0]}, {RH[i]}')
    
    fig_mean.tight_layout()
    fig_mean.savefig(f'{save_path}{t_zero[0].split(' ')[0]}_{t_zero[-1].split(' ')[0]}SizeDist.jpg', dpi = 600)

    if 'number' in datatype:
        fig_run_number.tight_layout()
        fig_run_number.savefig(f'{save_path}{t_zero[0].split(' ')[0]}_{t_zero[-1].split(' ')[0]}_Running_SizeDist_number.jpg', dpi = 600)

    if 'mass' in datatype:
        fig_run_mass.tight_layout()
        fig_run_mass.savefig(f'{save_path}{t_zero[0].split(' ')[0]}_{t_zero[-1].split(' ')[0]}_Running_SizeDist_mass.jpg', dpi = 600)

    return axes_number, axes_mass if axes_mass else None

def plot_AMS(df, PToF_df, t_zero, timestamps, bg_timestamps, HEPA_corr, runlength, RH, save_path):
    date = t_zero.split(' ')[0]

    VK_keys = ['Ratio_H_C', 'Ratio_O_C', 'HROrg']
    species_keys = ['HROrg', 'HRNO3', 'HRSO4', 'HRNH4', 'HRChl']
    family_keys = ['HROrg', 'familyCHO1', 'familyCHOgt1', 'familyCH', 'familyCHN', 'familyCHO1N']
    bg_df = time_filtered_conc(df, species_keys+family_keys[1:], bg_timestamps)
    Org_DL = bg_df['HROrg'].std() * 3
    if HEPA_corr:
        for key in species_keys+family_keys[1:]:
            df[key] = df[key] - bg_df[key].mean()
    
    new_df = time_filtered_conc(df, species_keys+family_keys[1:]+VK_keys[:-1], timestamps)

    fig1, ax1 = plt.subplots(figsize = (6.3, 3))
    ax1.hlines(Org_DL, (pd.to_datetime(timestamps[0]) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1), (pd.to_datetime(timestamps[1]) - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1),
               color = 'gray', lw = 0.5, ls = '--')
    for color, key in zip(['#00cc00', '#0000ff', '#ff0000', '#ffaa00', '#ff00cc'], species_keys):
        plot_total(ax1, new_df, key, color, t_zero)
    ax1.legend(['HROrg DL'] + species_keys)
    ax1.set(ylabel = 'Concentration ($\mu$g m$^{-3}$)', title = f'{t_zero.split(' ')[0]}, {RH}')
    fig1.tight_layout()
    fig1.savefig(f'{save_path}{date}_AMS_TS.jpg', dpi = 600)

    fig2, ax2 = plt.subplots(2, 1, figsize = (6.3, 6))
    for color, key in zip(['#00cc00', '#7f0073', '#ff00e6', '#009900'], family_keys[:4]):
        plot_total(ax2[0], new_df, key, color, t_zero)
        ax2[0].set(ylabel = 'Concentration ($\mu$g m$^{-3}$)', title = f'{t_zero.split(' ')[0]}, {RH}')
        ax2[0].legend(['Total org', 'C$_{x}$H$_{y}$O$_{1}$', 'C$_{x}$H$_{y}$O$_{>1}$', 'C$_{x}$H$_{y}$'])
    for color, key in zip(['#9039e6', '#205f7f'], family_keys[4:]):
        plot_total(ax2[1], new_df, key, color, t_zero)
        ax2[1].set_ylabel('Concentration ($\mu$g m$^{-3}$)')
        ax2[1].legend(['C$_{x}$H$_{y}$N$_{z}$', 'C$_{x}$H$_{y}$O$_{1}$N$_{z}$'])
    fig2.tight_layout()
    fig2.savefig(f'{save_path}{date}_AMSfamily_TS.jpg', dpi = 600)

    fig3, ax3 = vanKrevelen_ts(new_df, VK_keys, Org_DL, t_zero, [t_zero, timestamps[1]], runlength, f'{t_zero.split(' ')[0]}, {RH}')
    fig3.tight_layout(pad = 0.75)
    fig3.savefig(f'{save_path}{date}_vanKrevelen_AMS.jpg', dpi = 600)

    if PToF_df is not None:
        # To be continued...
        pass
    return

def plot_SASS(df, timestamps, run_length, datatype, name, save_path):

    def plot_SASS_heatmap(fig, axes, df, datatype):
        time = np.array(df['Time'])

        data = np.array([df['CorrectedSpectralDensity'][df['ScanNumber'] == 1].tolist()])
        for scan_id, group in df.groupby('ScanNumber'):
            if scan_id != 1:
                conc = group['CorrectedSpectralDensity'].tolist()
                if 596 < len(conc) < 599:
                    conc.append(0)                
                if (scan_id % 2) == 0:
                    conc = conc[::-1]                              
                data = np.concatenate((data, np.array([conc])), axis = 0)

        data = np.array(data[:max(df['ScanNumber'])])
        
        # Generate an extra time bin, which is needed for the meshgrid
        time = np.unique(time)
        new_time = time - pd.Timedelta(minutes = 10)
        new_time = np.append(new_time, time[-1])     

        size = df['Size'][df['ScanNumber'] == 1].tolist() + [111.9]
        
        # generate 2d meshgrid for the x, y, and z data of the 3D color plot
        y, x = np.meshgrid(np.array(size), new_time)

        # Set the upper and/or lower limit of the color scale based on input
        y_min = np.nanmin(data)
        y_max = np.nanmax(data)
        
        # Fill the generated mesh with particle concentration data
        p1 = axes[0].pcolormesh(x, y, data, cmap='jet',vmin=y_min, vmax=y_max,shading='flat')
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Dp (nm)")
        
        total_conc = calc_total_conc(df, [111, 5490], 202.5, ['Size', 'CorrectedSpectralDensity'])
        axes[1].plot(total_conc['Time'], total_conc['Total Concentration'], lw = 1, color = 'r')

        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.set_xticklabels(ax.get_xticklabels(), rotation=-45, ha="left")
            ax.set_xlabel("Time (HH:MM)")
            plt.subplots_adjust(hspace=0.05)

        if datatype == 'number':
            col = fig.colorbar(p1, ax=axes[0])
            col.set_label('dN/dlogDp (# cm$^{-3}$)')
            axes[1].set_ylabel('Total concentration (# cm$^{-3}$)')

        if datatype == 'mass':
            col = fig.colorbar(p1, ax=axes[0])
            col.set_label('dM/dlogDp ($\mu$g m$^{-3}$)')
            axes[1].set_ylabel('Total concentration ($\mu$g m$^{-3}$)')
        
    def SASS_running_SizeDist(fig, ax, df, run_length, axis_labels):
        n_lines = len(df['ScanNumber'].unique())
        cmap = mpl.colormaps['plasma_r']
        colors = cmap(np.linspace(0, 1, n_lines))
        
        for scan_id, group in df.groupby('ScanNumber'):
            ax.scatter(group['Size'], group['CorrectedSpectralDensity'], color = colors[scan_id-1], s = 0.1)

        # Create a scalar mappable for colorbar
        norm = mpl.colors.Normalize(vmin=run_length, vmax=run_length + (n_lines - 1) * run_length)
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # Required for colorbar

        # Create and place the colorbar
        cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
        cbar.set_label('Time (min)', fontsize=9)
        cbar.ax.tick_params(labelsize=8)

        ax.tick_params(axis='both', labelsize=8)
        ax.set(xlabel=axis_labels[0], ylabel=axis_labels[1], xscale='log')
        return
    
    ax_labels = ['dN/dlogDp (# cm$^{-3}$)', 'dM/dlogDp ($\mu$g m$^{-3}$)']
    for i, dtype in enumerate(datatype):
        if timestamps == None:
            new_df = df[i][['Time', 'CorrectedSpectralDensity', 'Size', 'ScanNumber']]
        else:
            new_df = time_filtered_conc(df[i], ['CorrectedSpectralDensity', 'Size', 'ScanNumber'], timestamps)

        fig1, axes1 = plt.subplots(2, 1, figsize = (6.3, 6))
        plot_SASS_heatmap(fig1, axes1, new_df, dtype)
        fig1.tight_layout()
        fig1.savefig(f'{save_path}Timeseries_{name}_{dtype}.jpg', dpi = 600)

        fig2, ax2 = plt.subplots(figsize = (4,3))
        SASS_running_SizeDist(fig2, ax2, new_df, run_length, ['Particle diameter (nm)', ax_labels[i]])
        fig2.tight_layout()
        fig2.savefig(f'{save_path}SizeDist_{name}_{dtype}.jpg', dpi = 600)

    return
# %%
