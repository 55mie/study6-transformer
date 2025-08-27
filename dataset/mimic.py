from torch.utils.data import DataLoader, Dataset
import pickle
import numpy as np
from sklearn.model_selection import  train_test_split
import torch
# from model.try_clinicalbert.translator import XFYunTranslator
# from model.try_clinicalbert.process import generate_description
import os
import json
# dict2text_mapping = {
#     'cerebrovascular': '脑血管疾病',
#     'congestive_heart_failure': '充血性心力衰竭',
#     'chronic_pulmonary_disease': '慢性肺病',
#     'diabetes_with_cc': '严重并发症的糖尿病',
#     'diabetes_without_cc': '无严重并发症的糖尿病',
#     'renal_disease': '肾脏疾病',
#     'malignant_cancer': '恶性肿瘤',
#     'myocardial_infarct': '心肌梗死',
#     'hypertension': '高血压'
# }


def get_loader_mimic(args, records, seed):
    # path = args.data_path
    bs = args.batch_size
    nw = args.num_workers
    train_loader = DataLoader(
            MimicDataset(args, records, 'train', seed),
            batch_size=bs,
            shuffle=True,
            pin_memory=True,
            num_workers=nw,
        )
    val_loader = DataLoader(
            MimicDataset(args, records, 'val', seed),
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            num_workers=nw,
        )
    test_loader = DataLoader(
            MimicDataset(args, records, 'test', seed),
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            num_workers=nw,
        )
    return train_loader, val_loader, test_loader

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

def min_max_normalize(data, feature_min, feature_max):
    denom = feature_max - feature_min
    denom[denom == 0] = 1 
    return (data - feature_min) / denom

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
class MimicDataset(Dataset):
    def __init__(self, args, records, split, seed):
        # with open(path, 'rb') as f:
        #     records = pickle.load(f)
        # translator = XFYunTranslator()
        # aux_data = {}
        # if os.path.exists(args.aux_path):
        #     with open(args.aux_path, "rb") as f:
        #         aux_data = pickle.load(f)
        y = np.stack([r['info'][9] for r in records])
        # gender =  np.stack([r['info'][5] for r in records])
        # if 'gender' in aux_data.keys():
        #     gender_mapping = aux_data['gender']
        # else:
        #     gender_mapping = {value: idx for idx, value in enumerate(np.unique(gender))}
        #     aux_data['gender'] = gender_mapping
        # gender_encoded = np.array([gender_mapping[g] for g in gender])
        # race =  np.stack([r['info'][6] for r in records])
        # if 'race' in aux_data.keys():
        #     race_mapping = aux_data['race']
        # else:
        #     race_mapping = {value: idx for idx, value in enumerate(np.unique(race))}
        #     aux_data['race'] = race_mapping
        # race_encoded = np.array([race_mapping[r] for r in race])

        # age = np.stack([r['info'][7] for r in records])
        # weight = np.stack([r['info'][8] for r in records])
        # age_weight = np.stack([age, weight], axis=-1)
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
        

        idx = np.arange(len(X_time))
        idx_temp, idx_test = train_test_split(
            idx,              
            test_size=0.20,
            stratify=y,  
            random_state=seed       
        )
        idx_train, idx_val = train_test_split(
            idx_temp,              
            test_size=1/8,
            stratify=y[idx_temp],   
            random_state=seed
        )
        
        # if 'Z' in aux_data.keys():
        #     z_data = aux_data['Z']
        # else:
        # z_data = get_z_score(X_time[idx_train][:,:,:-7 ], X_mask[idx_train][:,:,:-7 ])
        # z_data = get_z_score(X_time[idx_train], X_mask[idx_train])
        #     aux_data['Z'] = z_data

        # if args.z_normalize:
        #     # X_treat = X_time[:,:,-7:]
        #     # X_other = normalize(X_time[:,:,:-7 ],z_data, X_mask[:,:,:-7 ])
        #     # X_time = np.concatenate([X_other, X_treat], axis=-1)
        #     X_time = normalize(X_time, z_data, X_mask)
        z_data = get_score(X_time[idx_train], X_mask[idx_train])
        X_time = normalize_01(X_time, z_data, X_mask)
        # X_time= process(X_time, X_mask)    
        Delta = compute_delta(X_time, X_mask)
        X_time= process(X_time, X_mask)

        if split == 'train':

            self.X_time = torch.tensor(X_time[idx_train], dtype=torch.float32)
            self.X_mask = torch.tensor(X_mask[idx_train], dtype=torch.float32)
            self.y = torch.tensor(y[idx_train], dtype=torch.float32)
            self.delta = torch.tensor(Delta[idx_train], dtype=torch.float32)
            # self.gender_encoded = torch.tensor(gender_encoded[idx_train], dtype=torch.float32)
            # self.race_encoded = torch.tensor(race_encoded[idx_train], dtype=torch.float32)
            # self.age_weight = torch.tensor(age_weight[idx_train], dtype=torch.float32)
            # self.history = [history[i] for i in idx_train]
            
        elif split == 'test':
            self.X_time = torch.tensor(X_time[idx_test], dtype=torch.float32)
            self.X_mask = torch.tensor(X_mask[idx_test], dtype=torch.float32)
            self.y = torch.tensor(y[idx_test], dtype=torch.float32)
            self.delta = torch.tensor(Delta[idx_test], dtype=torch.float32)
            # self.gender_encoded = torch.tensor(gender_encoded[idx_test], dtype=torch.float32)
            # self.race_encoded = torch.tensor(race_encoded[idx_test], dtype=torch.float32)
            # self.age_weight = torch.tensor(age_weight[idx_test], dtype=torch.float32)
            # self.history = [history[i] for i in idx_test]


        elif split == 'val':
            self.X_time = torch.tensor(X_time[idx_val], dtype=torch.float32)
            self.X_mask = torch.tensor(X_mask[idx_val], dtype=torch.float32)
            self.y = torch.tensor(y[idx_val], dtype=torch.float32)
            self.delta = torch.tensor(Delta[idx_val], dtype=torch.float32)
            # self.gender_encoded = torch.tensor(gender_encoded[idx_val], dtype=torch.float32)
            # self.race_encoded = torch.tensor(race_encoded[idx_val], dtype=torch.float32)
            # self.age_weight = torch.tensor(age_weight[idx_val], dtype=torch.float32)
            # self.history = [history[i] for i in idx_val]

        # if not os.path.exists(args.aux_path):
        #     with open(args.aux_path, "wb") as f:  
        #         pickle.dump(aux_data, f)

    def __len__(self):
        return len(self.X_time)
    
    def __getitem__(self, index):
        
        return self.X_time[index], self.X_mask[index], self.y[index], self.delta[index]#, self.gender_encoded[index], self.race_encoded[index], self.age_weight[index]
        # self.history[index]
