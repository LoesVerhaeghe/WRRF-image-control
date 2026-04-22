import pandas as pd
import os
import numpy as np 
import time
import timm
import torch
from torchvision import transforms
from PIL import Image as PImage
import datetime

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
    stored_vals = pd.read_csv(path_intermData+'intermDataImageCtrl_DO'+'.csv', sep=',')
    stored_vals.set_index('datetime', drop=True, inplace=True)
    # save last stored values
    DOsp_1  = stored_vals['DOsp_1'].iloc[-1]
    DOsp_2  = stored_vals['DOsp_1'].iloc[-2]
    kLa_1 = stored_vals['kLa'].iloc[-1]
    rH_1 = stored_vals['rH'].iloc[-1]

    #Prevent errors when database read communication results in NaN --> find previous values that are not NaN
    l = 2
    while (np.isnan(DOsp_1) or np.isnan(DOsp_2) or np.isnan(kLa_1) or np.isnan(rH_1)) and l < 10:
           DOsp_1  = stored_vals['DOsp_1'].iloc[-l]
           DOsp_2 = stored_vals['DOsp_1'].iloc[-l-1]
           kLa_1 = stored_vals['kLa'].iloc[-l]
           rH_1 = stored_vals['rH'].iloc[-l]
           l += 1
           print(f'NaN was found. Retrying previous values')

#Catch error if file is not existing -> then we need to make the file             
except FileNotFoundError as e1: 
    print(f"File not found: {e1}.")
    DOsp_1 = usr_vals['DOsp']
    DOsp_2  = usr_vals['DOsp_1']
    kLa_1 = usr_vals['kLa']
    rH_1 = usr_vals['rH']

    stored_vals = pd.DataFrame(
        data={
            'datetime':[time.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            'DOsp_1': usr_vals['DOsp'],
            'DOsp_2': usr_vals['DOsp_1'],
            'kLa_1': usr_vals['kLa'],
            'rH_1': usr_vals['rH']
            }
        )
    stored_vals.set_index('datetime', inplace=True)
    with open(path_intermData+'intermDataImageCtrl_DO'+'.csv', 'a') as f:
        stored_vals.to_csv(f, header=True)
    print("Default values saved.")



#%%
### get data from datEAUbase -> initialize connection
# get data from API

### read in images from datEAUbase


#%% 

# temporary: read images from local folder
image_date='2024-05-29'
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
        
        pred_kLa=model_kla(image)* TARGET_SCALE_kLa
        kLa_predictions.append(pred_kLa)

        pred_rH=model_rH(image)* TARGET_SCALE_rH
        rH_predictions.append(pred_rH)

kLa=np.mean(kLa_predictions)
kLa_std=np.std(kLa_predictions)
rH=np.mean(rH_predictions)
rH_std=np.std(rH_predictions)

# floc/filament abundance predictions



### control decision model
# if larger than 3.5 = sludge bulking and set DO setpoint to 3 mg/L (do not even compare, always 3)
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

with open(path_ctrlAction+'AIC_341_Data.csv', 'w', newline='') as f:
    new_DOsp.to_csv(f, index=False, header=False)

with open(path_ctrlAction+'AIC_351_Data.csv', 'w', newline='') as f:
    new_DOsp.to_csv(f, index=False, header=False)

print("AIC_341_Data_V2.csv and AIC_351_Data_V2.csv are updated with the new DOsp value", DOsp)

#%% STORE INTERMEDIATE DATA LOCALLY
#Store control values
print("Saving intermediate data Locally...")
new_vals = pd.DataFrame(
    data={
        'datetime':[image_date],
        'DOsp_1':[round(DOsp,4)],
        'kLa':[round(kLa,4)],
        'rH':[round(rH,4)],
        }
    )
new_vals.set_index('datetime', drop=True, inplace=True)  

with open(path_intermData+'intermDataImageCtrl_DO'+'.csv', 'a', newline='') as f:
    new_vals.to_csv(f, header=False)
print("Intermediate data saved.")
