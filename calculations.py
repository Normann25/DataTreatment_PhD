import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
from sympy import*
import re
from ExternalFunctions import *
#%%
def remove_spikes(df, df_keys, value):
    """
    Parameters
    ----------
    df: pandas DataFrame

    df_keys: pandas DataFrame keys

    value: float or int
        Peak detection threshold
    """

    for key in df_keys:
        # `prominence` sets minimum height above surrounding 
        # signal at which a given value is considered a peak
        peak_idx = scipy.signal.find_peaks(df[key], prominence=value)[0]
        # To detect valleys deeper than `value`, 
        # run find_peaks on negative of data
        valley_idx = scipy.signal.find_peaks(-df[key])[0] #, prominence=value
        # Combine indexes of peaks and valleys into a single array
        idx = np.concatenate((peak_idx, valley_idx))
        # Build an indicator column of peaks and valleys, or outliers
        df['outlier'] = False
        df.loc[idx, 'outlier'] = True
        # Replace each outlier value with NaN
        df.loc[df['outlier'], key] = np.nan
        # Interpolate over NaNs just created with default linear method
        # df[key] = (df[key].interpolate().astype(float))
        df = df.drop(['outlier'], axis = 1)

    return df

def remove_spikes_up(df, df_keys, value):
    """
    Parameters
    ----------
    df: pandas DataFrame

    df_keys: pandas DataFrame keys

    value: float or int
        Peak detection threshold
    """

    for key in df_keys:
        # `prominence` sets minimum height above surrounding 
        # signal at which a given value is considered a peak
        peak_idx = scipy.signal.find_peaks(df[key], prominence=value)[0]
        # Build an indicator column of peaks and valleys, or outliers
        df['outlier'] = False
        df.loc[peak_idx, 'outlier'] = True
        # Replace each outlier value with NaN
        df.loc[df['outlier'], key] = np.nan
        # Interpolate over NaNs just created with default linear method
        # df[key] = (df[key].interpolate().astype(float))
        df = df.drop(['outlier'], axis = 1)

    return df

def remove_spikes_down(df, df_keys, value):
    """
    Parameters
    ----------
    df: pandas DataFrame

    df_keys: pandas DataFrame keys

    value: float or int
        Peak detection threshold
    """

    for key in df_keys:
        # To detect valleys deeper than `value`, 
        # run find_peaks on negative of data
        valley_idx = scipy.signal.find_peaks(-df[key])[0] #, prominence=value
        # Build an indicator column of peaks and valleys, or outliers
        df['outlier'] = False
        df.loc[valley_idx, 'outlier'] = True
        # Replace each outlier value with NaN
        df.loc[df['outlier'], key] = np.nan
        # Interpolate over NaNs just created with default linear method
        # df[key] = (df[key].interpolate().astype(float))
        df = df.drop(['outlier'], axis = 1)

    return df

def get_max_conc(df, df_key, timestamps, timewindow):
    new_df = time_filtered_conc(df, [df_key], timestamps)
    t_max = new_df.loc[new_df[df_key] == max(new_df[df_key]), 'Time']
    t_max = pd.to_datetime(t_max.iloc[0])
    t_max = [t_max - pd.Timedelta(minutes = timewindow), t_max + pd.Timedelta(minutes = timewindow)]
    max_conc_df = time_filtered_conc(df, [df_key], t_max)
    max_conc, max_std = max_conc_df[df_key].mean(), max_conc_df[df_key].std()
    return max_conc, max_std

def wall_loss_corr(df, keys, t_zero, t_loss):
    """
    Wall loss correction of AURA data

    Parameters
    ----------
    df: pandas DataFrame
        DataFrame containing timeseries

    keys: DataFrame keys
        Name of specific timeseries the wall loss correction should be applied to
    
    t_zero: string
        Timestamp for beginning of particle formation
    
    t_loss: list of strings
        Timestamp of when wall loss measurements begin and of when experiment ended
    """
    new_df = df

    loss_df = time_filtered_conc(df, keys, t_loss)
    loss_df = loss_df.dropna()
    loss_df['Time'] = (loss_df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)

    time_minutes = (df['Time'] - pd.to_datetime(t_zero)) / pd.Timedelta(minutes = 1)
    to_replace = [t for t in time_minutes if t < 0]
    time_minutes = time_minutes.replace(to_replace, 0)

    for key in keys:
        inf_mask = loss_df[key] > 0
        loss_temp = loss_df[inf_mask]
        wall_loss, error, y_fit, y_error, R2 = least_squares_reg(loss_temp['Time'], np.log(loss_temp[key]), linear, True)

        yIntegral = np.cumsum(df[key])
        tDiff = np.mean(np.diff(time_minutes)) 
        yCorr = df[key] + yIntegral*(-wall_loss[0])*tDiff
        new_df[key] = yCorr

    return new_df

def calc_D9BuOH_decay(df, d9_key, averaging_time, timestamps):

    k_D9BuOH = 2.7*10**(-12)    # cm3 molecules-1 s-1

    # Filter the timeperiod that you want to fit
    if averaging_time == None:
        filtered_df = time_filtered_conc(df, [d9_key], timestamps)
    else:
        filtered_df, _ = running_mean(df, [d9_key], 'Time', averaging_time, timestamps)
        filtered_df['Time'] = filtered_df.index
        filtered_df = filtered_df.reset_index(drop = True)

    filtered_df = filtered_df.dropna()

    # Convert timestamps into time passed in seconds
    filtered_df['time_seconds'] = (pd.to_datetime(filtered_df['Time']) - pd.to_datetime(timestamps[0])) / pd.Timedelta(seconds = 1)

    # Calculate ln(I/I0)
    I0 = filtered_df[d9_key][0]
    filtered_df['ln(I/I0)'] = np.log(filtered_df[d9_key] / I0)

    # Linear fit 
    fit_result, fit_error, filtered_df['y_fit'], filtered_df['y_error'], R2 = least_squares_reg(filtered_df['time_seconds'], filtered_df['ln(I/I0)'], linear, True)

    # filtered_df['y_fit'] = y_fit
    # filtered_df['y_error'] = y_error

    # OH concentration calculation
    # Define variables
    OH, I = symbols('OH, I')
    dOH, dI = symbols('sigma_OH, sigma_I')
    # Perimeter:
    # Define relation
    OH = (-I) / k_D9BuOH
    # Calculate uncertainty
    dOH = sqrt((OH.diff(I)*dI)**2)
    # Turn expression into numerical functions
    fOH = lambdify((I), OH)
    fdOH = lambdify((I,dI), dOH)
    # define values and their errors
    vI, vdI = fit_result[0], fit_error[0]
    # numerically evaluate expression
    vOH = fOH(vI)
    vdOH = fdOH(vI, vdI)

    # Print results
    print(f'R2 = {R2:.2f}')
    print(f'slope = ({fit_result[0]:.3e}+-{np.sqrt(fit_error[0]):.3e}) s-1')
    print(f'[OH] = ({vOH:.3e}+-{vdOH:.3e}) molecules cm-3')
    
    return filtered_df, vOH, vdOH, fit_result, fit_error

def convert_ppb_to_ugm3(conc_ppb, Mw, T):
    """
    Convert mixing ratio in ppb to concentration in ug/m3: ug/m3 = ((p*Mw)/(R*T)) * ppm, where p is the pressure in Pa (here set to 1 atm = 1.013*10**(5) Pa), Mw is the molecular weight, R is the gas constant (R = 8.314 J/(mol*K)), and T is the temperature in K. 
    Equation is from Seinfeld and Pandis 2026.

    Parameters
    ----------
    conc_ppb: float or array of floats
        VOC concentration in ppb
    
    Mw: float
        Molecular weight of VOC
    
    T: float or int
        Temperature i Celcius
    """
    conc_ppm = conc_ppb * 10**(-3)
    conc_ugm3 = ((1.013 * 10**(5) * Mw) / (8.314 * (T + 273))) * conc_ppm
    return conc_ugm3

def SOA_yield(VOC_start, VOC_max_mass, particle_max_mass, Mw, T):
    """
    Calculate SOA yield
    Equation is from Odum et al. 1996

    Parameters
    ----------
    VOC start: float
        VOC concentration in ppb at the beginning of the experiment

    VOC_max_mass: float
        VOC concentration in ppb when the maximum particle mass is reached
    
    particle_max_mass: float
        Maximum particle mass in ug/m3 reached during the experiment
    
    Mw: float
        Molecular weight of VOC
    
    T: float or int
        Temperature in Celcius
    """
    Delta_VOC = VOC_start - VOC_max_mass

    Delta_VOC_ugm3 = convert_ppb_to_ugm3(Delta_VOC, Mw, T)

    Y_SOA = (particle_max_mass / Delta_VOC_ugm3) * 100
    
    return Y_SOA, Delta_VOC


def time_filtered_conc(df, df_keys, timestamps):
    start_time, end_time = pd.to_datetime(timestamps[0]), pd.to_datetime(timestamps[1])
    time = pd.to_datetime(df['Time'])
    time_filter = (time >= start_time) & (time <= end_time)
    new_df = pd.DataFrame({'Time': time[time_filter]})

    for key in df_keys:
        conc = pd.to_numeric(df[key], errors='coerce')
        filtered_conc = conc[time_filter]

        new_df[key] = filtered_conc

    return new_df

def running_mean(df, concentration, timelabel, interval, timestamps):
    """
    Average dataframe to obtain a different time resolution

    Parameters
    ----------
    df: pandas DataFrame
        DataFrame containing timeseries
    
    concentration: list of DataFrame keys
        Name of specific timeseries the averaging should be applied to
    
    interval: string
        New time resolution
    
    timestamps: list of two strings or None
        Timestamp of when the averaging should begin and end 
        Include this if you only want to average a specific part of the experiment, otherwise, write None
    """

    if timestamps == None:      
        df = df.set_index(timelabel)

        # Resample the data to bins 
        mean_df = df[concentration].resample(interval).mean()
        std_df =  df[concentration].resample(interval).std()

    else:
        new_df = pd.DataFrame()
        
        start_time = pd.to_datetime(timestamps[0])
        end_time = pd.to_datetime(timestamps[1])

        time = pd.to_datetime(df[timelabel])

        time_filter = (time >= start_time) & (time <= end_time)
 
        filtered_time = pd.to_datetime(np.array(time[time_filter]))

        new_df = pd.DataFrame({'Timestamp': filtered_time})
        
        # Dictionary to collect new columns
        new_columns = {}

        for key in concentration:
            conc = np.array(df[key])
            conc = pd.to_numeric(conc, errors='coerce')
            filtered_conc = conc[time_filter]

            # Store the filtered data in the dictionary
            new_columns[key] = filtered_conc

        # Convert dictionary to DataFrame and concatenate it with `new_df`
        new_df = pd.concat([new_df, pd.DataFrame(new_columns)], axis=1)
        new_df = new_df.set_index('Timestamp')

        # Resample the data to bins 
        mean_df = new_df.resample(interval).mean() 
        std_df = new_df.resample(interval).std() 

    return mean_df, std_df

def bin_mean(timestamps, df, df_keys, timelabel):
    mean = np.zeros(len(df_keys))
    std = np.zeros(len(df_keys))

    start_time = pd.to_datetime(timestamps[0])
    end_time = pd.to_datetime(timestamps[1])
    if timelabel != None:
        time = pd.to_datetime(df[timelabel])
    else:
        time = pd.to_datetime(df.index)
    time_filter = (time >= start_time) & (time <= end_time)

    for i, key in enumerate(df_keys):
        conc = np.array(df[key])
        
        # Convert the concentration data to numeric, coercing errors
        conc = pd.to_numeric(conc, errors='coerce')
        filtered_conc = conc[time_filter]
        mean[i] += filtered_conc.mean()
        std[i] += filtered_conc.std() #/ np.sqrt(len(filtered_conc))

    return mean, std

def calc_mass_conc(df, df_keys, bin_mid_points, rho):
    try:
        new_df = pd.DataFrame({'Time': df['Time']})
    except KeyError:
        new_df = pd.DataFrame({'Time': df.index})

    new_columns = {}    
    for i, key in enumerate(df_keys):
        # Ensure df[key] is numeric
        df[key] = np.array(pd.to_numeric(df[key], errors='coerce'))
        
        new_columns[key] = (rho / 10**6) * (np.pi / 6) * bin_mid_points[i]**3 * df[key] * 10**6 # in ug * m**-3
    # Convert dictionary to DataFrame and concatenate it with `new_df`
    new_df = pd.concat([new_df, pd.DataFrame(new_columns)], axis=1)

    return new_df

def bin_edges(d_min, bin_mid):
    bins_list = [d_min]

    for i, bin in enumerate(bin_mid):
        bin_max = bin**2 / bins_list[i] 
        bins_list.append(bin_max)
    
    return bins_list

def calc_total_conc(df, size_bins, norm, SASS_specific):
    new_df = pd.DataFrame({'Time': df['Time'].unique()})
    
    Total_conc = np.zeros(len(new_df['Time']))
    
    if SASS_specific is not None:
        for scan_id, group in df.groupby('ScanNumber'):
            mask = (group[SASS_specific[0]] > size_bins[0]) & (group[SASS_specific[0]] < size_bins[1])
            temp = group[mask]
            #Total_conc[scan_id-1] += sum(pd.to_numeric(temp[SASS_specific[1]])) / norm
            Total_conc[scan_id-1] += abs(scipy.integrate.simpson(np.array(temp[SASS_specific[1]]) / norm, x = temp[SASS_specific[0]]))

    else:
        temp = df[size_bins]
        Dp = []
        for label in size_bins:
            Dp.append(float(label))
        
        for i, row in temp.iterrows():
            if norm is not None:
                #Total_conc[i] += sum(row) / norm
                Total_conc[i] += scipy.integrate.simpson(np.array(row) / norm, x = Dp)
            else: 
                Total_conc[i] += sum(row)
        
    new_df['Total Concentration'] = Total_conc
    
    return new_df

def exp_mean(df, df_keys, timestamps, mass_list):
    new_df = pd.DataFrame()
    for row, mass in zip(timestamps, mass_list):
        data = time_filtered_conc(df, df_keys, row)
        for key in data.keys():
            data[key] = pd.to_numeric(data[key]) / mass
        new_df = pd.concat([new_df, data], ignore_index = True)

    mean = np.zeros(len(df_keys))
    std = np.zeros(len(df_keys))
    for i, key in enumerate(df_keys):
        mean[i] += np.array(new_df[key]).mean()
        std[i] += np.array(new_df[key]).std()

    return mean, std

def GCMS_concentration_calculation(flow_data, flow_dict_keys, flow_key, timestamps, gcms_data, sorbent_type, V_inj):
    mean_flow = []
    exp_duration = []
    for time, key in zip(timestamps, flow_dict_keys):
        time_filtered_flow = time_filtered_conc(flow_data[key], [flow_key], time)
        mean_flow.append(np.array(time_filtered_flow[flow_key]).mean())
        elapsed = pd.to_datetime(time[1]) - pd.to_datetime(time[0])
        exp_duration.append(elapsed.total_seconds() / 60)
    
    gcms_concentrations = pd.DataFrame()

    if sorbent_type == 'TA' or sorbent_type == 'CA':
        for index, row in gcms_data.iterrows():
            concentration = (V_inj*10**(-6) * row[gcms_data.keys()[5:]]*10**(-3)) / (mean_flow[index]*10**(-3) * exp_duration[index]) # unit of ug/m^3
            gcms_concentrations[row['Name']] = concentration

    if sorbent_type == 'TA and CA':
        for index, row in gcms_data.iterrows():
            for j, key in enumerate(flow_dict_keys):
                if key.split('_')[0] in row['Name'] and key.split('_')[1] in row['Name']:
                    concentration = (V_inj*10**(-6) * row[gcms_data.keys()[5:]]*10**(3)) / (mean_flow[j]*10**(-3) * exp_duration[j]) # unit of ug/m^3
                    gcms_concentrations[row['Name']] = concentration
    
    gcms_concentrations = gcms_concentrations.T
    gcms_concentrations.columns = list(gcms_data.keys()[5:])

    return gcms_concentrations

def density_from_AMS(H_C_ratio, O_C_ratio):
    rho = 1000 * (12 + 1*H_C_ratio + 16*O_C_ratio) / (7.0 + 5.0*H_C_ratio + 4.15*O_C_ratio) # Density in kg/m^3
    return rho

def calc_OC_HC_PTRMS(df, bg_timestamps):
    # Molecular weights of C, H, and O
    Mw = [12.000, 1.008, 15.995]

    # Temporary df containing relative mass concentrations of C, H, and O
    temp = pd.DataFrame({'M_C': np.zeros(len(df.index)), 'M_H': np.zeros(len(df.index)), 'M_O': np.zeros(len(df.index))})

    # Extract Mw and number of C, H, and O atoms in each molecule
    concentration_cols = [col for col in df.columns if col.startswith('m') and '(' in col]

    # df containing background measurements
    bg_df = time_filtered_conc(df, concentration_cols, bg_timestamps)

    for col in concentration_cols:
        # Replace values below DL (3*std) with zero
        DL = bg_df[col].std() * 3
        df.loc[df[col] < DL, [col]] = 0

        # Extract mz value and number of C, H, and O atoms of the ion
        matches = re.findall(r'-?\d*\.?\d+', col)
        values = [float(x) if '.' in x else int(x) for x in matches]
        if len(values) < 7:     # ions that do not contain oxygen
            values = values + [16, 0]

        if values[0] < 200:
            # Calculate relative mass concentrations
            for i, value in enumerate(values[2::2]):
                temp[temp.keys()[i]] = temp[temp.keys()[i]] + (df[col] * ((value*Mw[i])/values[0]))

    # New dataframe for O:C and H:C ratios
    OC_HC_df = pd.DataFrame({'Time': df['Time']})

    # Calculate O:C and H:C ratios
    OC_HC_df['Ratio_O_C'] = (temp['M_O']/Mw[2]) / (temp['M_C']/Mw[0])
    OC_HC_df['Ratio_H_C'] = (temp['M_H']/Mw[1]) / (temp['M_C']/Mw[0])

    return OC_HC_df

def carbon_oxidation_state(H_C_ratio, O_C_ratio):
    return 2*O_C_ratio - H_C_ratio

def linear_forced_zero(x, a):
    return (a * x)

def linear(x, a, b):
    return b + (a * x)

def least_squares_reg(x, y, fitfunc, linear_function):
    """
    Least sqaures regression of any function

    Parameters
    ----------
    x: array_like or pandas DataFrame column
        Independent variable, that the data is measured against. Should be an M-length sequence.

    y: array_like of pandas DataFrame column
        Dependent or measured data. Should be an M-length sequence.
    
    fitfunc: callable
        The model function, f(x, ...). It must take the independent variable as the first argument and the parameters to fit as separate remaining arguments.
    
    linear_function: bool
        If True, the error on the fitted y-values will be calculated. ONLY set this to True if a linear function of the form f(x) = ax + b is being fitted.
    """

    x, y = np.array(x), np.array(y)

    # Compute the fit
    fit_result, fit_cov = scipy.optimize.curve_fit(fitfunc, x, y)

    # Calculate y values from fit
    y_fit = fitfunc(x, *fit_result)

    # Calculate errors on fit
    if linear_function:
        y_error = np.sqrt(fit_cov[1,1] + x**2*fit_cov[0,0] + 2*x*fit_cov[0,1]) # only true for linear
    else:
        y_error = np.zeros_like(x)
    fit_error = np.sqrt(np.diag(fit_cov))

    # Calculate residuals and R2
    residuals = y - y_fit
    R2 = 1 - (np.sum(residuals**2) / np.sum((y - y.mean())**2))

    # Plot residuals
    fig, ax = plt.subplots()
    ax.scatter(x, residuals)
    ax.set(ylabel = 'Residuals')

    return fit_result, fit_error, y_fit, y_error, R2