import pandas as pd
import os
import numpy as np 
import time

#%%
### PC check + define paths
#Determine on which PC the script is running
PC_name = os.environ['COMPUTERNAME']

if PC_name == "GCI-CENTREAU-04": # SCADA pc --> these paths will need to be adapted when implemented
    #Define in which folder the intermediate data is stored
    path_intermData = 'C:/Users/Admin/Documents/Python Scripts/AvN Control/Data/'
    #Define in which folder the final control action is stored
    path_ctrlAction = 'D:/DataReadFile/'
    #Define in which folder the user defined variables are found
    path_usrVals = 'C:/Users/Admin/Documents/Python Scripts/AvN Control/'
elif PC_name == 'GCI-ELETOR-01': # if it is the developing phase on LV's pc
    #Define in which folder the intermediate data is stored
    path_intermData = 'example_data/'
    #Define in which folder the final control action is stored
    path_ctrlAction = 'example_data/'
    #Define in which folder the user defined variables are found
    path_usrVals = 'example_data/'
else:
    print('Add directories to PATH')
    exit()

### get data
# LOAD USER DEFINED PARAMETERS
with open(path_usrVals+'values_init.txt') as f:
    usr_vals = eval(f.read())
print("User defined parameters loaded: ", usr_vals)

# GET INTERMEDIATE DATA STORED LOCALLY
try:    
    stored_vals = pd.read_csv(path_intermData+'intermDataImageCtrl_SRT'+'.csv', sep=',')
    stored_vals.set_index('datetime', drop=True, inplace=True)
    # save last stored values
    DOsp_1  = stored_vals['DOsp_1'].iloc[-1]
    error_1 = stored_vals['error_1'].iloc[-1]
    error_2 = stored_vals['error_1'].iloc[-2]
    PID_P_1 = stored_vals['Cntrb. P'].iloc[-1]
    PID_I_1 = stored_vals['Cntrb. I'].iloc[-1]
    PID_D_1 = stored_vals['Cntrb. D'].iloc[-1]
    print(f'Previous values: DOsp_1={DOsp_1}, error_1={error_1}, PID_P_1={PID_P_1}, PID_I_1={PID_I_1}, PID_D_1={PID_D_1}')

    #Prevent errors when database read communication results in NaN --> find previous values that are not NaN
    l = 2
    while (np.isnan(DOsp_1) or np.isnan(error_1) or np.isnan(PID_P_1) or np.isnan(PID_I_1) or np.isnan(PID_D_1)) and l < 10:
           DOsp_1  = stored_vals['DOsp_1'].iloc[-l]
           error_1 = stored_vals['error_1'].iloc[-l]
           error_2 = stored_vals['error_1'].iloc[-l-1]
           PID_P_1 = stored_vals['Cntrb. P'].iloc[-l]
           PID_I_1 = stored_vals['Cntrb. I'].iloc[-l]
           PID_D_1 = stored_vals['Cntrb. D'].iloc[-l]
           l += 1
           print(f'NaN was found. Retrying previous values: DOsp_1={DOsp_1}, error_1={error_1}, PID_P_1={PID_P_1}, PID_I_1={PID_I_1}, PID_D_1={PID_D_1}')

#Catch error if file is not existing              
except FileNotFoundError as e1:
    print(f"File not found: {e1}.")
    # DOsp_1 = usr_vals['DOsp']
    # error_1 = usr_vals['NH4']-(usr_vals['alpha']*usr_vals['NO3'])-usr_vals['beta']
    # error_2 = error_1
    # PID_P_1 = 0
    # PID_I_1 = usr_vals['DOsp_man']
    # PID_D_1 = 0

    # stored_vals = pd.DataFrame(
    #     data={
    #         'datetime':[time.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    #         'DOsp_1':usr_vals['DOsp'],
    #         'error_1':error_1,
    #         'NH4':usr_vals['NH4'],
    #         'NO3':usr_vals['NO3'],
    #         'P':usr_vals['P'],
    #         'I':usr_vals['I'],
    #         'D':usr_vals['D'],
    #         'Cntrb. P':PID_P_1,
    #         'Cntrb. I':PID_I_1,
    #         'Cntrb. D':PID_D_1,
    #         }
    #     )
    # stored_vals.set_index('datetime', inplace=True)
    # with open(path_intermData+'intermDataAvNCtrl_DO'+'.csv', 'a') as f:
    #     stored_vals.to_csv(f, header=True)
    # print("Default values saved.")

#%%
### get data from datEAUbase -> initialize connection


### read in images from datEAUbase


#%%
### load model

### make predictions
# kLa, settling params, floc/filament abundance

### maybe: compare to previous predictions

### control decision model

### safety constraints

### apply u control action (setpoint)

### save data  (setpoints, predictions)
# %%
