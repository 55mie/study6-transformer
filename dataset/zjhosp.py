from torch.utils.data import DataLoader, Dataset
import pickle
import numpy as np
from sklearn.model_selection import  train_test_split
import torch
from model.try_clinicalbert.translator import XFYunTranslator
from model.try_clinicalbert.process import generate_description
import os
import json


def get_loader_zjhosp(args,records):
    # path = args.data_path
    bs = args.batch_size
    nw = args.num_workers
    test_loader = DataLoader(
            ZJHospDataset(args, records),
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            num_workers=nw,
        )
    return test_loader

def get_z_score(x, mask):
    present = mask.astype(bool) 
    count_c = present.sum(axis=(0, 1))  
    count_safe = np.where(count_c == 0, 1, count_c)   
    sum_c   = (x * present).sum(axis=(0, 1))
    mean_c  = sum_c / count_safe 
    var_c   = (((x - mean_c) * present) ** 2).sum(axis=(0, 1)) / count_safe
    std_c   = np.sqrt(var_c) + 1e-8  
    return [mean_c, std_c]

def normalize(x, z, mask):
    mean, std = z
    mean = mean.reshape((1, 1, -1))
    std  = std.reshape((1, 1, -1))
    normed = (x - mean) / std
    return x + (normed - x) * mask


def compute_delta(X_time: np.ndarray, X_mask: np.ndarray) -> np.ndarray:
  
    delta = np.zeros_like(X_time, dtype=np.float32)
    
    
    for t in range(1, X_mask.shape[1]):               
        prev_obs = X_mask[:, t - 1, :]              
        delta[:, t, :] = 1 + (1 - prev_obs) * delta[:, t - 1, :]
       
    
    return delta

def process(feature, mask):
    if feature.shape != mask.shape:
        raise ValueError("shape error")

    N, T, C = feature.shape

  
    last_valid_idx = np.where(mask.astype(bool), np.arange(T)[None, :, None], -1)
    
    last_valid_idx = np.maximum.accumulate(last_valid_idx, axis=1)   # shape (N,T,C)

    
    filled = feature.copy()
    n_idx, t_idx, c_idx = np.nonzero(last_valid_idx >= 0)  
    filled[n_idx, t_idx, c_idx] = feature[n_idx,
                                          last_valid_idx[n_idx, t_idx, c_idx],
                                          c_idx]
    return filled

def get_score(x, mask):
    mask_bool = mask.astype(bool)
    x_flat = x.reshape(-1, x.shape[-1])         
    m_flat = mask_bool.reshape(-1, mask_bool.shape[-1])
    mins = np.where(m_flat, x_flat,  np.inf).min(axis=0)
    maxs = np.where(m_flat, x_flat, -np.inf).max(axis=0)
    invalid = ~np.isfinite(mins) | ~np.isfinite(maxs)
   
    mins[invalid] = 0.0
    maxs[invalid] = 0.0

    return mins, maxs

def normalize_01(x, z, mask):
    mins, maxs = z
    denom = np.maximum(maxs - mins, 1e-8)
    y = (x - mins) / denom
    y = np.where(mask.astype(bool), y, 0)
    return y


class ZJHospDataset(Dataset):
    def __init__(self, args, records):
       
        y = np.stack([r['info'][9] for r in records])
        gender =  np.stack([r['info'][5] for r in records])
        
        gender_mapping = {value: idx for idx, value in enumerate(np.unique(gender))}
          
        gender_encoded = np.array([gender_mapping[g] for g in gender])
        race =  np.stack([r['info'][6] for r in records])
        
        
        race_mapping = {value: idx for idx, value in enumerate(np.unique(race))}
           
        race_encoded = np.array([race_mapping[r] for r in race])

        age = np.stack([r['info'][7] for r in records])
        weight = np.stack([r['info'][8] for r in records])
        age_weight = np.stack([age, weight], axis=-1)
        # history = [r['history'] for r in records]
        blood_gas_data = np.stack([r['blood_gas'][0] for r in records])
        blood_gas_mask = np.stack([r['blood_gas'][1] for r in records])
        cbc_data = np.stack([r['cbc'][0] for r in records])
        cbc_mask = np.stack([r['cbc'][1] for r in records])
        chemistry_data = np.stack([r['chemistry'][0] for r in records])
        chemistry_mask = np.stack([r['chemistry'][1] for r in records])
        coagulation_data = np.stack([r['coagulation'][0] for r in records])
        coagulation_mask = np.stack([r['coagulation'][1] for r in records])
        enzyme_data = np.stack([r['enzyme'][0] for r in records])
        enzyme_mask = np.stack([r['enzyme'][1] for r in records])
        gcs_data = np.stack([r['gcs'][0] for r in records])
        gcs_mask = np.stack([r['gcs'][1] for r in records])
        sofa_data = np.stack([r['sofa'][0] for r in records])
        sofa_mask = np.stack([r['sofa'][1] for r in records])
        vital_data = np.stack([r['vital'][0] for r in records])
        vital_mask = np.stack([r['vital'][1] for r in records])
        treatment_data = np.stack([r['treatment'][0] for r in records])
        treatment_mask = np.stack([r['treatment'][1] for r in records])
        X_time = np.concatenate([blood_gas_data, cbc_data, chemistry_data, coagulation_data, enzyme_data, gcs_data, sofa_data, vital_data, treatment_data], axis=-1)
        X_mask = np.concatenate([blood_gas_mask, cbc_mask, chemistry_mask, coagulation_mask, enzyme_mask, gcs_mask, sofa_mask, vital_mask, treatment_mask], axis=-1)
        
        # values, cnts = np.unique(y, return_counts=True)
        # total = y.size
        # for v, c in zip(values, cnts):
        #     print(f"number of class {v}: {c}, ratio: {c/total:.2%}")
        # if 'Z' in aux_data.keys():
        #     z_data = aux_data['Z']
        # else:
            # z_data = get_z_score(X_time[:,:,:-7 ], X_mask[:,:,:-7 ])
            # aux_data['Z'] = z_data
        z_data = get_score(X_time, X_mask)
        X_time = normalize_01(X_time, z_data, X_mask)
        Delta = compute_delta(X_time, X_mask)
        X_time= process(X_time, X_mask)
        # if args.z_normalize:
        #     X_treat = X_time[:,:,-7:]
        #     X_other = normalize(X_time[:,:,:-7 ],z_data, X_mask[:,:,:-7 ])
        #     X_time = np.concatenate([X_other, X_treat], axis=-1)
        #     X_time= process(X_time, X_mask)

        # self.X_time = torch.tensor(X_time, dtype=torch.float32)
        # self.X_mask = torch.tensor(X_mask, dtype=torch.float32)
        # self.y = torch.tensor(y, dtype=torch.float32)
        # self.gender_encoded = torch.tensor(gender_encoded, dtype=torch.float32)
        # self.race_encoded = torch.tensor(race_encoded, dtype=torch.float32)
        # self.age_weight = torch.tensor(age_weight, dtype=torch.float32)
        self.X_time = torch.tensor(X_time, dtype=torch.float32)
        self.X_mask = torch.tensor(X_mask, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.delta = torch.tensor(Delta, dtype=torch.float32)

    def __len__(self):
        return len(self.X_time)
    
    def __getitem__(self, index):
        
        return self.X_time[index], self.X_mask[index], self.y[index], self.delta[index]#, self.gender_encoded[index], self.race_encoded[index], self.age_weight[index]
        # self.history[index]