import pandas as pd
import os
import numpy as np 
import time
import timm
import torch
from torchvision import transforms
from PIL import Image as PImage
import datetime

from calc_image_properties import calculate_properties


image_date='2024-04-17'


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

interm_file = os.path.join(path_intermData, 'intermDataImageCtrl_DO.csv')

# GET INTERMEDIATE DATA STORED LOCALLY
try:    
    stored_vals = pd.read_csv(interm_file, sep=',')
    stored_vals.set_index('datetime', drop=True, inplace=True)
    # save last stored values
    DOsp_1  = stored_vals['DOsp'].iloc[-1]
    DOsp_2  = stored_vals['DOsp'].iloc[-2]
    kLa_1 = stored_vals['kLa'].iloc[-1]
    rH_1 = stored_vals['rH'].iloc[-1]
    num_flocs_1 = stored_vals['num_flocs'].iloc[-1]
    mean_floc_area_1 = stored_vals['mean_floc_area'].iloc[-1]
    mean_circularity_1 = stored_vals['mean_circularity'].iloc[-1]
    total_filament_length_1 = stored_vals['total_filament_length'].iloc[-1]
    mean_filament_length_1 = stored_vals['mean_filament_length'].iloc[-1]
    filament_to_floc_ratio_1 = stored_vals['filament_to_floc_ratio'].iloc[-1]
    floc_area_fraction_1 = stored_vals['floc_area_fraction'].iloc[-1]

    #Prevent errors when database read communication results in NaN --> find previous values that are not NaN
    l = 2
    while (np.isnan(DOsp_1) or np.isnan(DOsp_2) or np.isnan(kLa_1) or np.isnan(rH_1) or np.isnan(num_flocs_1) or np.isnan(mean_floc_area_1) or np.isnan(mean_circularity_1) or np.isnan(total_filament_length_1) or np.isnan(mean_filament_length_1) or np.isnan(filament_to_floc_ratio_1) or np.isnan(floc_area_fraction_1)) and l < 10:
           DOsp_1  = stored_vals['DOsp'].iloc[-l]
           DOsp_2 = stored_vals['DOsp'].iloc[-l-1]
           kLa_1 = stored_vals['kLa'].iloc[-l]
           rH_1 = stored_vals['rH'].iloc[-l]
           num_flocs_1 = stored_vals['num_flocs'].iloc[-l]
           mean_floc_area_1 = stored_vals['mean_floc_area'].iloc[-l]
           mean_circularity_1 = stored_vals['mean_circularity'].iloc[-l]
           total_filament_length_1 = stored_vals['total_filament_length'].iloc[-l]
           mean_filament_length_1 = stored_vals['mean_filament_length'].iloc[-l]
           filament_to_floc_ratio_1 = stored_vals['filament_to_floc_ratio'].iloc[-l]
           floc_area_fraction_1 = stored_vals['floc_area_fraction'].iloc[-l]
           l += 1
           print(f'NaN was found. Retrying previous values')

#Catch error if file is not existing -> then we need to make the file             
except FileNotFoundError as e1: 
    print(f"File not found: {e1}.")
    # assign values from user defined parameters
    DOsp_1 = usr_vals['DOsp']
    DOsp_2  = usr_vals['DOsp_1']
    kLa_1 = usr_vals['kLa']
    rH_1 = usr_vals['rH']
    num_flocs_1 = usr_vals['num_flocs']
    mean_floc_area_1 = usr_vals['mean_floc_area']
    mean_circularity_1 = usr_vals['mean_circularity']
    total_filament_length_1 = usr_vals['total_filament_length']
    mean_filament_length_1 = usr_vals['mean_filament_length']
    filament_to_floc_ratio_1 = usr_vals['filament_to_floc_ratio']
    floc_area_fraction_1 = usr_vals['floc_area_fraction']
    stored_vals = None



#%%
### get data from datEAUbase -> initialize connection
# get data from API

### read in images from datEAUbase


#%% 

# temporary: read images from local folder
path_image_folder=f'example_data/images/{image_date}/basin5/10x'

# kLa predictions and settling params predictions

model_kla = timm.create_model('convnext_nano', pretrained=False, num_classes=1)
trained_weights=torch.load('models/666_convnext_nano_5e-05_15_batch32_KLa_TRANSFERLEARNING.pk_NETWORK.pt', map_location=torch.device('cpu'))
model_kla.load_state_dict(trained_weights)
model_kla.eval()

model_rH = timm.create_model('convnext_nano', pretrained=False, num_classes=1)
trained_weights=torch.load('models/666_convnext_nano_5e-05_8_batch32_rH_TRANSFERLEARNING.pk_NETWORK.pt', map_location=torch.device('cpu'))
model_rH.load_state_dict(trained_weights)
model_rH.eval()

averages =  (0.485, 0.456, 0.406)
variances = (0.229, 0.224, 0.225)  
imgdimm = (384, 512)
TARGET_SCALE_kLa=10.565341732073428
TARGET_SCALE_rH=5.402886618

transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(imgdimm),
        transforms.Normalize(averages, variances),        
    ])

kLa_predictions=[]
rH_predictions=[]
with torch.no_grad():
    for image in os.listdir(path_image_folder):
        path_image=f"{path_image_folder}/{image}"
        try:
            image = PImage.open(path_image).convert("RGB")
        except Exception as e:
            print(f"Failed to load image for path: {path_image}): {e}")
        
        try:
            image = transform(image).unsqueeze(0)
        except Exception as e:
            print(f"Transform failed for for path: {path_image}")
            continue
        
        pred_kLa=model_kla(image)* TARGET_SCALE_kLa
        kLa_predictions.append(pred_kLa)

        pred_rH=model_rH(image)* TARGET_SCALE_rH
        rH_predictions.append(pred_rH)

kLa=np.mean(kLa_predictions)
kLa_std=np.std(kLa_predictions)
rH=np.mean(rH_predictions)
rH_std=np.std(rH_predictions)

# floc/filament abundance predictions
segmentation_model= torch.load('models/trained_SegFormer.pt', map_location=torch.device('cpu'), weights_only=False)
segmentation_model.eval()
df_properties= calculate_properties(path_image_folder, segmentation_model, torch.device('cpu'))

### control decision model
# if rH is larger than 3.5 = sludge bulking and set DO setpoint to 3 mg/L (do not even compare, always 3)
# if between 2-3.5 and it increased compared to last rH = starting sludge bulking conditions, increase with 0.5
# if below 2 = no sludge bulking, set setpoint to 1 mg/L

if rH > 3.5: #sludge bulking conditions!
    DO_sp=3
elif 3.5 > rH > 2 and rH_1+1 > rH > rH_1+0.1:
    DO_sp=DOsp_1+0.25
else: 
    DO_sp=1

### safety constraints
#Limit the DO setpoint
DOsp = np.clip(DO_sp, a_min=usr_vals['DOsp_min'], a_max=usr_vals['DOsp_max'])

### save data
new_DOsp = pd.DataFrame(
    data={
        'DOsp':[round(DOsp,2)],
        }
    )

with open(path_ctrlAction+'AIC_241_Data.csv', 'w', newline='') as f:
    new_DOsp.to_csv(f, index=False, header=False)

with open(path_ctrlAction+'AIC_251_Data.csv', 'w', newline='') as f:
    new_DOsp.to_csv(f, index=False, header=False)

print("AIC_241_Data_V2.csv and AIC_251_Data_V2.csv are updated with the new DOsp value", DOsp)

#%% STORE INTERMEDIATE DATA LOCALLY
#Store control values
print("Saving intermediate data Locally...")
new_vals = pd.DataFrame(
    data={
        'datetime':[image_date],
        'DOsp':[round(DOsp,4)],
        'kLa':[round(kLa,4)],
        'rH':[round(rH,4)],
        'num_flocs':[round(df_properties['num_flocs'].iloc[0],4)],
        'mean_floc_area':[round(df_properties['mean_floc_area'].iloc[0],4)],
        'mean_circularity':[round(df_properties['mean_circularity'].iloc[0],4)],
        'total_filament_length':[round(df_properties['total_filament_length'].iloc[0],4)],
        'mean_filament_length':[round(df_properties['mean_filament_length'].iloc[0],4)],
        'filament_to_floc_ratio':[round(df_properties['filament_to_floc_ratio'].iloc[0],4)],
        'floc_area_fraction':[round(df_properties['floc_area_fraction'].iloc[0],4)]
        }
    )
new_vals.set_index('datetime', drop=True, inplace=True)  

if os.path.exists(interm_file):
    stored_vals = pd.read_csv(interm_file, sep=',').set_index('datetime', drop=True)
    if image_date in stored_vals.index:
        stored_vals.loc[image_date] = new_vals.iloc[0]
        stored_vals.to_csv(interm_file)
        print(f"Intermediate data updated for {image_date}.")
    else:
        with open(interm_file, 'a', newline='') as f:
            new_vals.to_csv(f, header=False)
        print("Intermediate data appended.")
else:
    new_vals.to_csv(interm_file)
    print("Intermediate data saved.")
