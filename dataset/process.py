import csv
from collections import Counter
from typing import List
from collections import defaultdict
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np
import math
import pickle


def parse_datetime(date_str, format_type=0):
    format = ["%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S" ][format_type]
    if date_str.strip() == "":
        return None
    try:
        return datetime.strptime(date_str,format)
    except:
        try:
            return datetime.strptime(date_str, format.split(' ')[0])  
        except:
            print('error parse')
            return None
        
def process_mimic(consider_hours,target_days,timeliness,missing_throshold, shift=True, all_include=True):
    all_patients = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/people/icustay_detail.csv', newline='', encoding='utf-8')
    weight_info = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/people/weight_durations.csv', newline='', encoding='utf-8')

    cerebrovascular = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/history/Cerebrovascular diseases.csv', newline='', encoding='utf-8')
    charlson = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/history/charlson.csv', newline='', encoding='utf-8')
    chd = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/history/Coronary heart disease.csv', newline='', encoding='utf-8')
    hypertension = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/history/hypertension.csv', newline='', encoding='utf-8')

    blood_gas = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/lab/blood_gas.csv', newline='', encoding='utf-8')
    cbc = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/lab/cbc.csv', newline='', encoding='utf-8')
    chemistry = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/lab/chemistry.csv', newline='', encoding='utf-8')
    coagulation = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/lab/coagulation.csv', newline='', encoding='utf-8')
    enzyme = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/lab/enzyme.csv', newline='', encoding='utf-8')

    gcs = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/score/gcs.csv', newline='', encoding='utf-8')
    sofa = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/score/sofa.csv', newline='', encoding='utf-8')

    treatment = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/treatment/vasoactive_agent.csv', newline='', encoding='utf-8')

    vital = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/MIMIC3.0/vital/vitalsign.csv', newline='', encoding='utf-8')


    reader_all_patients= csv.DictReader(all_patients)
    reader_weight_info = csv.DictReader(weight_info)

    reader_cerebrovascular = csv.DictReader(cerebrovascular)
    reader_charlson = csv.DictReader(charlson)
    reader_chd = csv.DictReader(chd)
    reader_hypertension = csv.DictReader(hypertension)

    reader_blood_gas = csv.DictReader(blood_gas)
    reader_cbc = csv.DictReader(cbc)
    reader_chemistry = csv.DictReader(chemistry)
    reader_coagulation = csv.DictReader(coagulation)
    reader_enzyme = csv.DictReader(enzyme)

    reader_gcs = csv.DictReader(gcs)
    reader_sofa = csv.DictReader(sofa)

    reader_treatment = csv.DictReader(treatment)

    reader_vital = csv.DictReader(vital)

    #1. patients_info_dict: dict[subject_id] = [stay_id, intime, outtime, dod, los, gender, race, age]
    print('process patients_info_dict')
    patients_info_dict = {}
    hadm_2_sub = {}
    stay_2_sub = {}
    for row in reader_all_patients:
        hadm_2_sub[ row["hadm_id"]] =  row["subject_id"]
        stay_2_sub[ row["stay_id"]] =  row["subject_id"]
        if row["icu_intime"] == '':
            continue
        if row["icu_outtime"] == '' and row["los_icu"] == '':
            continue
        subject_id = row["subject_id"]
        stay_id = row["stay_id"]
        intime = parse_datetime(row["icu_intime"])
        outtime = intime + timedelta(days= float(row['los_icu'])) if row['icu_outtime'] == '' else parse_datetime(row["icu_outtime"])
        dod = parse_datetime(row["dod"])
        los_icu = (outtime - intime).total_seconds() / (60 * 60 * 24) if row['los_icu'] == '' else float(row['los_icu'])
        
        
        gender = row["gender"]
        race = row["race"]
        age = float(row["admission_age"])
        if dod==None:
            status = 0 #alive
        else:
            if not all_include:
                if intime + timedelta(days=(consider_hours+timeliness)/24) > dod:   
                    continue
            if shift:
                if dod>intime + timedelta(days=consider_hours/24+target_days):
                # if dod>intime + timedelta(days=target_days):
                    status = 0 #alive
                else:
                    status = 1 #dead
            else:
                if dod>intime + timedelta(days=target_days):
                    status = 0 #alive
                else:
                    status = 1 #dead

        
        patients_info_dict[subject_id] = [stay_id, intime, outtime, dod, los_icu, gender, race, age, 0, status]
    all_weight= []
    for row in reader_weight_info:
        subject_id = stay_2_sub[row["stay_id"]]
        if subject_id in patients_info_dict.keys():
            if patients_info_dict[subject_id][8]==0 and row["weight"]!='':
                patients_info_dict[subject_id][8] = float(row["weight"])
                all_weight.append(float(row["weight"]))
    avg_weight = sum(all_weight)/len(all_weight)

    #2. history_dict: dict[subject_id] = [cerebrovascular_disease, congestive_heart_failure, chronic_pulmonary_disease, diabetes_with_cc, diabetes_without_cc, renal_disease, malignant_cancer, myocardial_infarct, hypertension]
    print('process history_dict')
    history_dict = {}
    for row in reader_cerebrovascular:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            cerebrovascular = int(row["cerebrovascular_disease"])
            if subject_id in history_dict.keys():
                history_dict[subject_id]['cerebrovascular'] = cerebrovascular
            else:
                history_dict[subject_id] = {'cerebrovascular': cerebrovascular}
    for row in reader_charlson:
        subject_id = hadm_2_sub[row["hadm_id"]]
        if subject_id in patients_info_dict.keys():
            congestive_heart_failure = int(row["congestive_heart_failure"])
            chronic_pulmonary_disease = int(row["chronic_pulmonary_disease"])
            diabetes_with_cc = int(row["diabetes_with_cc"])
            diabetes_without_cc = int(row["diabetes_without_cc"])
            renal_disease = int(row["renal_disease"])
            malignant_cancer = int(row["malignant_cancer"])
            if subject_id in history_dict.keys():
                history_dict[subject_id]['congestive_heart_failure'] = congestive_heart_failure
                history_dict[subject_id]['chronic_pulmonary_disease'] = chronic_pulmonary_disease
                history_dict[subject_id]['diabetes_with_cc'] = diabetes_with_cc
                history_dict[subject_id]['diabetes_without_cc'] = diabetes_without_cc
                history_dict[subject_id]['renal_disease'] = renal_disease
                history_dict[subject_id]['malignant_cancer'] = malignant_cancer
            else:
                history_dict[subject_id] = {'congestive_heart_failure': congestive_heart_failure, 'chronic_pulmonary_disease': chronic_pulmonary_disease, 'diabetes_with_cc': diabetes_with_cc, 'diabetes_without_cc': diabetes_without_cc, 'renal_disease': renal_disease, 'malignant_cancer': malignant_cancer}
    for row in reader_chd:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            myocardial_infarct = int(row["myocardial_infarct"])
            if subject_id in history_dict.keys():
                history_dict[subject_id]['myocardial_infarct'] = myocardial_infarct
            else:
                history_dict[subject_id] = {'myocardial_infarct': myocardial_infarct}
    for row in reader_hypertension:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            hypertension = int(row["hypertension"])
            if subject_id in history_dict.keys():
                history_dict[subject_id]['hypertension'] = hypertension
            else:
                history_dict[subject_id] = {'hypertension': hypertension}


    #3.1 blood_gas_dict: dict[subject_id] = [[charttime], [po2], [pco2], [baseexcess], [lactate], [ph]]
    print('process blood_gas_dict')
    blood_gas_dict = {}
    for row in reader_blood_gas:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'])
            po2 = '' if row['po2'] =='' else float(row['po2'])
            pco2 = '' if row['pco2'] =='' else float(row['pco2'])
            baseexcess = '' if row['baseexcess'] =='' else float(row['baseexcess'])
            lactate = '' if row['lactate'] =='' else float(row['lactate'])
            ph = '' if row['ph'] =='' else float(row['ph'])
            if subject_id not in blood_gas_dict.keys():
                blood_gas_dict[subject_id] = [[charttime], [po2], [pco2], [baseexcess], [lactate], [ph]]
            else:
                blood_gas_dict[subject_id][0].append(charttime)
                blood_gas_dict[subject_id][1].append(po2)
                blood_gas_dict[subject_id][2].append(pco2)
                blood_gas_dict[subject_id][3].append(baseexcess)
                blood_gas_dict[subject_id][4].append(lactate)
                blood_gas_dict[subject_id][5].append(ph)

    #3.2 cbc_dict: dict[subject_id] = [[charttime], [hematocrit], [hemoglobin], [wbc], [platelet], [rdw]]
    print('process cbc_dict')
    cbc_dict = {}
    for row in reader_cbc:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'])
            hematocrit = '' if row['hematocrit'] =='' else float(row['hematocrit'])
            hemoglobin = '' if row['hemoglobin'] =='' else float(row['hemoglobin'])
            wbc = '' if row['wbc'] =='' else float(row['wbc'])
            platelet = '' if row['platelet'] =='' else float(row['platelet'])
            rdw = '' if row['rdw'] =='' else float(row['rdw'])
            if subject_id not in cbc_dict.keys():
                cbc_dict[subject_id] = [[charttime], [hematocrit], [hemoglobin], [wbc], [platelet], [rdw]]
            else:
                cbc_dict[subject_id][0].append(charttime)
                cbc_dict[subject_id][1].append(hematocrit)
                cbc_dict[subject_id][2].append(hemoglobin)
                cbc_dict[subject_id][3].append(wbc)
                cbc_dict[subject_id][4].append(platelet)
                cbc_dict[subject_id][5].append(rdw)

    #3.3 chemistry_dict: dict[subject_id] = [[charttime], [albumin], [aniongap], [bicarbonate], [bun], [calcium], [chloride], [creatinine], [glucose], [sodium], [potassium]]
    print('process chemistry_dict')
    chemistry_dict = {}
    for row in reader_chemistry:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'], format_type=2)
            albumin = '' if row['albumin'] =='' else float(row['albumin'])
            aniongap = '' if row['aniongap'] =='' else float(row['aniongap'])
            bicarbonate = '' if row['bicarbonate'] =='' else float(row['bicarbonate'])
            bun = '' if row['bun'] =='' else float(row['bun'])
            calcium = '' if row['calcium'] =='' else float(row['calcium'])
            chloride = '' if row['chloride'] =='' else float(row['chloride'])
            creatinine = '' if row['creatinine'] =='' else float(row['creatinine'])
            glucose = '' if row['glucose'] =='' else float(row['glucose'])
            sodium = '' if row['sodium'] =='' else float(row['sodium'])
            potassium = '' if row['potassium'] =='' else float(row['potassium'])
            if subject_id not in chemistry_dict.keys():
                chemistry_dict[subject_id] = [[charttime], [albumin], [aniongap], [bicarbonate], [bun], [calcium], [chloride], [creatinine], [glucose], [sodium], [potassium]]
            else:
                chemistry_dict[subject_id][0].append(charttime)
                chemistry_dict[subject_id][1].append(albumin)
                chemistry_dict[subject_id][2].append(aniongap)
                chemistry_dict[subject_id][3].append(bicarbonate)
                chemistry_dict[subject_id][4].append(bun)
                chemistry_dict[subject_id][5].append(calcium)
                chemistry_dict[subject_id][6].append(chloride)
                chemistry_dict[subject_id][7].append(creatinine)
                chemistry_dict[subject_id][8].append(glucose)
                chemistry_dict[subject_id][9].append(sodium)
                chemistry_dict[subject_id][10].append(potassium)

    #3.4 coagulation_dict: dict[subject_id] = [[charttime], [pt], [ptt], [inr]]
    print('process coagulation_dict')
    coagulation_dict = {}
    for row in reader_coagulation:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'])
            pt = '' if row['pt'] == '' else float(row['pt'])
            ptt = '' if row['ptt'] == '' else float(row['ptt'])
            inr = '' if row['inr'] == '' else float(row['inr'])
            if subject_id not in coagulation_dict.keys():
                coagulation_dict[subject_id] = [[charttime], [pt], [ptt], [inr]]
            else:
                coagulation_dict[subject_id][0].append(charttime)
                coagulation_dict[subject_id][1].append(pt)
                coagulation_dict[subject_id][2].append(ptt)
                coagulation_dict[subject_id][3].append(inr)


    #3.5 enzyme_dict: dict[subject_id] = [[charttime], [alt], [alp], [ast], [bilirubin_total], [ld_ldh]]
    print('process enzyme_dict')
    enzyme_dict = {}
    for row in reader_enzyme:
        subject_id = row["subject_id"]
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'])
            alt = '' if row['alt'] == '' else float(row['alt'])
            alp = '' if row['alp'] == '' else float(row['alp'])
            ast = '' if row['ast'] == '' else float(row['ast'])
            bilirubin_total = '' if row['bilirubin_total'] == '' else float(row['bilirubin_total'])
            ld_ldh = '' if row['ld_ldh'] == '' else float(row['ld_ldh'])
            if subject_id not in enzyme_dict.keys():
                enzyme_dict[subject_id] = [[charttime], [alt], [alp], [ast], [bilirubin_total], [ld_ldh]]
            else:
                enzyme_dict[subject_id][0].append(charttime)
                enzyme_dict[subject_id][1].append(alt)
                enzyme_dict[subject_id][2].append(alp)
                enzyme_dict[subject_id][3].append(ast)
                enzyme_dict[subject_id][4].append(bilirubin_total)
                enzyme_dict[subject_id][5].append(ld_ldh)


    #4.1 gcs_dict: dict[subject_id] = [[charttime], [gcs]]
    print('process gcs_dict')
    gcs_dict = {}
    for row in reader_gcs:
        subject_id = row['subject_id']
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['charttime'], format_type=2)
            gcs = '' if row['gcs'] == '' else int(row['gcs'])
            if subject_id not in gcs_dict.keys():
                gcs_dict[subject_id] = [[charttime], [gcs]]
            else:
                gcs_dict[subject_id][0].append(charttime)
                gcs_dict[subject_id][1].append(gcs)
    #4.2 sofa dict: dict[subject_id] = [[charttime], [sofa]]
    print('process sofa_dict')
    sofa_dict = {}
    for row in reader_sofa:
        subject_id = row['subject_id']
        if subject_id in patients_info_dict.keys():
            charttime = parse_datetime(row['starttime'])
            sofa = '' if row['sofa_24hours'] == '' else int(row['sofa_24hours'])
            if subject_id not in sofa_dict.keys():
                sofa_dict[subject_id] = [[charttime],[sofa]]
            else:
                sofa_dict[subject_id][0].append(charttime)
                sofa_dict[subject_id][1].append(sofa)

    #5 treatment_dict: dict[subject_id] = [[starttime], [endtime], [dopamine], [epinephrine], [norepinephrine], [phenylephrine], [vasopressin], [dobutamine], [milrinone]]
    print('process treatment_dict')
    treatment_dict = {}
    for row in reader_treatment:
        subject_id = stay_2_sub[row['stay_id']]
        if subject_id in patients_info_dict.keys():
            starttime = parse_datetime(row['starttime'])
            endtime = parse_datetime(row['endtime'])
            dopamine = '' if row['dopamine'] == '' else float(row['dopamine'])
            epinephrine = '' if row['epinephrine'] == '' else float(row['epinephrine'])
            norepinephrine = '' if row['norepinephrine'] == '' else float(row['norepinephrine'])
            phenylephrine = '' if row['phenylephrine'] == '' else float(row['phenylephrine'])
            vasopressin = '' if row['vasopressin'] == '' else float(row['vasopressin'])
            dobutamine = '' if row['dobutamine'] == '' else float(row['dobutamine'])
            milrinone = '' if row['milrinone'] == '' else float(row['milrinone'])
            if subject_id not in treatment_dict.keys():
                treatment_dict[subject_id] = [[starttime], [endtime], [dopamine], [epinephrine], [norepinephrine], [phenylephrine], [vasopressin], [dobutamine], [milrinone]]
            else:
                treatment_dict[subject_id][0].append(starttime)
                treatment_dict[subject_id][1].append(endtime)
                treatment_dict[subject_id][2].append(dopamine)
                treatment_dict[subject_id][3].append(epinephrine)
                treatment_dict[subject_id][4].append(norepinephrine)
                treatment_dict[subject_id][5].append(phenylephrine)
                treatment_dict[subject_id][6].append(vasopressin)
                treatment_dict[subject_id][7].append(dobutamine)
                treatment_dict[subject_id][8].append(milrinone)
                
    #6 vital_dict:  dict[subject_id] = [[charttime], [heart_rate], [sbp], [dbp], [mbp], [resp_rate], [temperature]]
    print('process vital_dict')
    vital_dict = {}
    for row in reader_vital:
        subject_id = row['subject_id']
        if subject_id in patients_info_dict.keys():
            charttime =  parse_datetime(row['charttime'])
            heart_rate = '' if row['heart_rate'] == '' else float(row['heart_rate'])
            sbp = '' if row['sbp'] == '' else float(row['sbp'])
            dbp = '' if row['dbp'] == '' else float(row['dbp'])
            mbp = '' if row['mbp'] == '' else float(row['mbp'])
            resp_rate = '' if row['resp_rate'] == '' else float(row['resp_rate'])
            temperature = '' if row['temperature'] == '' else float(row['temperature'])
            if subject_id not in vital_dict.keys():
                vital_dict[subject_id] = [[charttime], [heart_rate], [sbp], [dbp], [mbp], [resp_rate], [temperature]]
            else:
                vital_dict[subject_id][0].append(charttime)
                vital_dict[subject_id][1].append(heart_rate)
                vital_dict[subject_id][2].append(sbp)
                vital_dict[subject_id][3].append(dbp)
                vital_dict[subject_id][4].append(mbp)
                vital_dict[subject_id][5].append(resp_rate)
                vital_dict[subject_id][6].append(temperature)

    #7
    print('start package')
    records = []
    for sub in patients_info_dict.keys():
        info = patients_info_dict[sub]
        history = history_dict[sub]
        flag = False
        blood_gas = np.zeros((consider_hours, 5))
        blood_gas_mask = np.zeros((consider_hours, 5))
        try :
            blood_gas_data = blood_gas_dict[sub]
            flag = True
        except:
            blood_gas_data = None

        cbc = np.zeros((consider_hours, 5))
        cbc_mask = np.zeros((consider_hours, 5))
        try:
            cbc_data =  cbc_dict[sub]
            flag = True
        except:
            cbc_data = None
        
        chemistry = np.zeros((consider_hours, 10))
        chemistry_mask = np.zeros((consider_hours, 10))
        try:
            chemistry_data = chemistry_dict[sub]
            flag = True
        except:
            chemistry_data = None

        
        coagulation = np.zeros((consider_hours, 3))
        coagulation_mask = np.zeros((consider_hours, 3))
        try:
            coagulation_data = coagulation_dict[sub]
            flag = True
        except:
            coagulation_data = None
        
        enzyme = np.zeros((consider_hours, 5))
        enzyme_mask = np.zeros((consider_hours, 5))
        try:
            enzyme_data = enzyme_dict[sub]
            flag = True
        except:
            enzyme_data = None

        gcs = np.zeros((consider_hours, 1))
        gcs_mask = np.zeros((consider_hours, 1))
        try:
            gcs_data = gcs_dict[sub]
            flag = True
        except:
            gcs_data = None

        sofa = np.zeros((consider_hours, 1))
        sofa_mask = np.zeros((consider_hours, 1))
        try:
            sofa_data = sofa_dict[sub]
            flag = True
        except:
            sofa_data = None
        
        treatment = np.zeros((consider_hours, 7))
        treatment_mask = np.ones((consider_hours, 7))
        try:
            treatment_data = treatment_dict[sub]
            flag = True
        except:
            treatment_data = None

        vital = np.zeros((consider_hours, 6))
        vital_mask = np.zeros((consider_hours, 6))
        try:
            vital_data = vital_dict[sub]
            flag = True
        except:
            vital_data = None
        if flag ==True:
            if blood_gas_data!=None:
                times = blood_gas_data[0]
                po2 = blood_gas_data[1]
                pco2 = blood_gas_data[2]
                baseexcess = blood_gas_data[3]
                lactate = blood_gas_data[4]
                ph = blood_gas_data[5]
                for i in range(len(times)): 
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if po2[i] != "":
                            blood_gas[diff,0] = po2[i]
                            blood_gas_mask[diff,0] = 1
                        if pco2[i] != "":
                            blood_gas[diff,1] = pco2[i]
                            blood_gas_mask[diff,1] = 1
                        if baseexcess[i] != "":
                            blood_gas[diff,2] = baseexcess[i]
                            blood_gas_mask[diff,2] = 1
                        if lactate[i] != "":
                            blood_gas[diff,3] = lactate[i]
                            blood_gas_mask[diff,3] = 1
                        if ph[i] != "":
                            blood_gas[diff,4] = ph[i]
                            blood_gas_mask[diff,4] = 1
            if cbc_data !=None:
                times = cbc_data[0]
                hematocrit = cbc_data[1]
                hemoglobin = cbc_data[2]
                wbc = cbc_data[3]
                platelet = cbc_data[4]
                rdw = cbc_data[5]
                for i in range(len(times)): 
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if hematocrit[i] != "":
                            cbc[diff,0] = hematocrit[i]
                            cbc_mask[diff,0] = 1
                        if hemoglobin[i] != "":
                            cbc[diff,1] = hemoglobin[i]
                            cbc_mask[diff,1] = 1
                        if wbc[i] != "":
                            cbc[diff,2] = wbc[i]
                            cbc_mask[diff,2] = 1
                        if platelet[i] != "":
                            cbc[diff,3] = platelet[i]
                            cbc_mask[diff,3] = 1
                        if rdw[i] != "":
                            cbc[diff,4] = rdw[i]
                            cbc_mask[diff,4] = 1
            if chemistry_data != None:
                times = chemistry_data[0]
                albumin = chemistry_data[1]
                aniongap = chemistry_data[2]
                bicarbonate = chemistry_data[3]
                bun = chemistry_data[4]
                calcium = chemistry_data[5]
                chloride = chemistry_data[6]
                creatinine = chemistry_data[7]
                glucose = chemistry_data[8]
                sodium = chemistry_data[9]
                potassium = chemistry_data[10]
                for i in range(len(times)): 
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if albumin[i] != "":
                            chemistry[diff,0] = albumin[i]
                            chemistry_mask[diff,0] = 1
                        if aniongap[i] != "":
                            chemistry[diff,1] = aniongap[i]
                            chemistry_mask[diff,1] = 1
                        if bicarbonate[i] != "":
                            chemistry[diff,2] = bicarbonate[i]
                            chemistry_mask[diff,2] = 1
                        if bun[i] != "":
                            chemistry[diff,3] = bun[i]
                            chemistry_mask[diff,3] = 1
                        if calcium[i] != "":
                            chemistry[diff,4] = calcium[i]
                            chemistry_mask[diff,4] = 1
                        if chloride[i] != "":
                            chemistry[diff,5] = chloride[i]
                            chemistry_mask[diff,5] = 1
                        if creatinine[i] != "":
                            chemistry[diff,6] = creatinine[i]
                            chemistry_mask[diff,6] = 1
                        if glucose[i] != "":
                            chemistry[diff,7] = glucose[i]
                            chemistry_mask[diff,7] = 1
                        if sodium[i] != "":
                            chemistry[diff,8] = sodium[i]
                            chemistry_mask[diff,8] = 1
                        if potassium[i] != "":
                            chemistry[diff,9] = potassium[i]
                            chemistry_mask[diff,9] = 1
            if coagulation_data!=None:
                times = coagulation_data[0]
                pt = coagulation_data[1]
                ptt = coagulation_data[2]
                inr = coagulation_data[3]
                for i in range(len(times)): 
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if pt[i] != "":
                            coagulation[diff,0] = pt[i]
                            coagulation_mask[diff,0] = 1
                        if ptt[i] != "":
                            coagulation[diff,1] = ptt[i]
                            coagulation_mask[diff,1] = 1
                        if inr[i] != "":
                            coagulation[diff,2] = inr[i]
                            coagulation_mask[diff,2] = 1
            if enzyme_data!=None:
                times = enzyme_data[0]
                alt = enzyme_data[1]
                alp = enzyme_data[2]
                ast = enzyme_data[3]
                bilirubin_total = enzyme_data[4]
                ld_ldh = enzyme_data[5]
                for i in range(len(times)): 
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if alt[i] != "":
                            enzyme[diff,0] = alt[i]
                            enzyme_mask[diff,0] = 1
                        if alp[i] != "":
                            enzyme[diff,1] = alp[i]
                            enzyme_mask[diff,1] = 1
                        if ast[i] != "":
                            enzyme[diff,2] = ast[i]
                            enzyme_mask[diff,2] = 1
                        if bilirubin_total[i] != "":
                            enzyme[diff,3] = bilirubin_total[i]
                            enzyme_mask[diff,3] = 1
                        if ld_ldh[i] != "":
                            enzyme[diff,4] = ld_ldh[i]
                            enzyme_mask[diff,4] = 1
            if gcs_data!=None:
                times = gcs_data[0]
                gcs_ = gcs_data[1]
                for i in range(len(times)):
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if gcs_[i] != "":
                            gcs[diff,0] = gcs_[i]
                            gcs_mask[diff,0] = 1
            if sofa_data!=None:
                times = sofa_data[0]
                sofa_ = sofa_data[1]
                for i in range(len(times)):
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if sofa_[i] != "":
                            sofa[diff,0] = sofa_[i]
                            sofa_mask[diff,0] = 1

        
            if vital_data != None:
                times = vital_data[0]
                heart_rate = vital_data[1]
                sbp = vital_data[2]
                dbp = vital_data[3]
                mbp = vital_data[4]
                resp_rate = vital_data[5]
                temperature = vital_data[6]
                for i in range(len(times)):
                    if 0<(times[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        diff = math.floor((times[i]-info[1]).total_seconds()/3600)
                        if heart_rate[i] != "":
                            vital[diff,0] = heart_rate[i]
                            vital_mask[diff,0] = 1
                        if sbp[i] != "":
                            vital[diff,1] = sbp[i]
                            vital_mask[diff,1] = 1
                        if dbp[i] != "":
                            vital[diff,2] = dbp[i]
                            vital_mask[diff,2] = 1
                        if mbp[i] != "":
                            vital[diff,3] = mbp[i]
                            vital_mask[diff,3] = 1
                        if resp_rate[i] != "":
                            vital[diff,4] = resp_rate[i]
                            vital_mask[diff,4] = 1
                        if temperature[i] != "":
                            vital[diff,5] = temperature[i]
                            vital_mask[diff,5] = 1

            if treatment_data != None:
                starttime = treatment_data[0]
                endtime = treatment_data[1]
                dopamine = treatment_data[2]
                epinephrine = treatment_data[3]
                norepinephrine = treatment_data[4]
                phenylephrine = treatment_data[5]
                vasopressin = treatment_data[6]
                dobutamine = treatment_data[7]
                milrinone = treatment_data[8]
                weight = info[8] if info[8] != 0 else avg_weight
                for i in range(len(starttime)):
                    if 0<(starttime[i]-info[1]).total_seconds() < (consider_hours)*3600 and 0<(endtime[i]-info[1]).total_seconds() < (consider_hours)*3600:
                        time_continue = (endtime[i] - starttime[i]).total_seconds()/60
                        diff_start = math.floor((starttime[i]-info[1]).total_seconds()/3600)
                        diff_end = math.floor((endtime[i]-info[1]).total_seconds()/3600)
                        num_interval = diff_end - diff_start + 1
                        for j in range(diff_start, diff_end+1):
                            if dopamine[i] != "":
                                treatment[j,0] = dopamine[i] * weight * time_continue / num_interval
                            if epinephrine[i] != "":
                                treatment[j,1] = epinephrine[i]* weight * time_continue / num_interval
                            if norepinephrine[i] != "":
                                treatment[j,2] = norepinephrine[i]* weight * time_continue / num_interval
                            if phenylephrine[i] != "":
                                treatment[j,3] = phenylephrine[i]* weight * time_continue / num_interval
                            if vasopressin[i] != "":
                                treatment[j,4] = vasopressin[i]* weight * time_continue / num_interval
                            if dobutamine[i] != "":
                                treatment[j,5] = dobutamine[i]* weight * time_continue / num_interval
                            if milrinone[i] != "":
                                treatment[j,6] = milrinone[i]* weight * time_continue / num_interval
                    
            all_exist = (blood_gas_mask==1).sum() + (cbc_mask==1).sum() + (chemistry_mask==1).sum() + \
                        (coagulation_mask==1).sum()+ (enzyme_mask==1).sum() + (gcs_mask==1).sum() + (sofa_mask==1).sum() + (vital_mask==1).sum()
        
            
            
            total_value = consider_hours*(5+ 5+10+3+5+1+1+6)
            exist_rate = all_exist/total_value
            if exist_rate>(1-missing_throshold):
            # if True:
                records.append({'info':info, 'history':history, 'blood_gas':[blood_gas, blood_gas_mask], 'cbc':[cbc, cbc_mask],
                                'chemistry': [chemistry, chemistry_mask], 'coagulation':[coagulation, coagulation_mask], 'enzyme':[enzyme, enzyme_mask],
                                'gcs':[gcs, gcs_mask], 'sofa':[sofa, sofa_mask], 'vital': [vital, vital_mask], 'treatment': [treatment, treatment_mask]
                                    })           
    return records

if __name__ == "__main__":
    for consider_hours in range(36, 73):
        # params
        target_days = 7
        timeliness = 24
        missing_throshold = 0.8
        shift = False
        all_include = True
        # process
        print('start process')
        records = process_mimic(consider_hours, target_days, timeliness, missing_throshold, shift, all_include)
        # save
        save_path = f'../temp_data/{consider_hours}_{target_days}_{timeliness}_{missing_throshold}_{shift}_{all_include}.pkl'
        with open(save_path, 'wb') as f:
            pickle.dump(records, f)
