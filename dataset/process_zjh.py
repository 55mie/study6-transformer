import csv
from collections import Counter
from typing import List
from collections import defaultdict
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import numpy as np
import math
import pickle


def parse_datetime(date_str, format_type=1):
    format = ["%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S" ][format_type]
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
        
def process_zjh(consider_hours,target_days,timeliness,missing_throshold, shift=True, all_include=True):
    all_patients = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/people/people.csv', newline='', encoding='utf-8')

    history = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/history/history.csv', newline='', encoding='utf-8')

    blood_gas_1 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/blood_gas/series1.csv', newline='', encoding='utf-8')
    blood_gas_2 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/blood_gas/series2.csv', newline='', encoding='utf-8')

    cbc_1 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/cbc/series1.csv', newline='', encoding='utf-8')
    cbc_2 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/cbc/series2.csv', newline='', encoding='utf-8')

    albumin = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/albumin/albumin.csv', newline='', encoding='utf-8')
    bun = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/bun/bun.csv', newline='', encoding='utf-8')
    calcium = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/calcium/calcium.csv', newline='', encoding='utf-8')
    chloride = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/chloride/chloride.csv', newline='', encoding='utf-8')
    creatinine = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/creatinine/creatinine.csv', newline='', encoding='utf-8')
    glucose = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/glucose/glucose.csv', newline='', encoding='utf-8')
    sodium = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/sodium/sodium.csv', newline='', encoding='utf-8')
    potassium = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/potassium/potassium.csv', newline='', encoding='utf-8')

    coagulation_1 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/coagulation/series1.csv', newline='', encoding='utf-8')
    coagulation_2 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/coagulation/series2.csv', newline='', encoding='utf-8')

    enzyme = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/ALT_AST_ALP/ALT_AST_ALP.csv', newline='', encoding='utf-8')
    ldh = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/LDH/LDH.csv', newline='', encoding='utf-8')
    alp = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/lab/chemistry/ALT_AST_ALP/ALP.csv', newline='', encoding='utf-8')


    score = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/score/gcs_sofa.csv', newline='', encoding='utf-8')

    dopamine = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/treatment/dopamine.csv', newline='', encoding='utf-8')
    epinephrine=open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/treatment/epinephrine.csv', newline='', encoding='utf-8')
    norepinephrine = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/treatment/norepinephrine.csv', newline='', encoding='utf-8')
    dobutamine = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/treatment/dobutamine.csv', newline='', encoding='utf-8')
    milrinone = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/treatment/milrinone.csv', newline='', encoding='utf-8')

    vital_1 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/vital/series1.csv', newline='', encoding='utf-8')
    vital_2 = open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/ZJH/vital/series2.csv', newline='', encoding='utf-8')

    reader_all_patients= csv.DictReader(all_patients)

    reader_history = csv.DictReader(history)

    reader_blood_gas_1 = csv.DictReader(blood_gas_1)
    reader_blood_gas_2 = csv.DictReader(blood_gas_2)

    reader_cbc_1 = csv.DictReader(cbc_1)
    reader_cbc_2 = csv.DictReader(cbc_2)

    reader_albumin = csv.DictReader(albumin)
    reader_bun = csv.DictReader(bun)
    reader_calcium = csv.DictReader(calcium)
    reader_chloride = csv.DictReader(chloride)
    reader_creatinine = csv.DictReader(creatinine)
    reader_glucose = csv.DictReader(glucose)
    reader_sodium = csv.DictReader(sodium)
    reader_potassium = csv.DictReader(potassium)

    reader_coagulation_1 = csv.DictReader(coagulation_1)
    reader_coagulation_2 = csv.DictReader(coagulation_2)

    reader_enzyme = csv.DictReader(enzyme)
    reader_ldh = csv.DictReader(ldh)
    reader_alp = csv.DictReader(alp)

    reader_score = csv.DictReader(score)

    reader_dopamine = csv.DictReader(dopamine)
    reader_epinephrine = csv.DictReader(epinephrine)
    reader_norepinephrine = csv.DictReader(norepinephrine)
    reader_dobutamine = csv.DictReader(dobutamine)
    reader_milrinone = csv.DictReader(milrinone)

    reader_vital1 = csv.DictReader(vital_1)
    reader_vital2 = csv.DictReader(vital_2)  


    all_patients = []
    patients_info_dict= {}
    gender_dict = {'男':'M', '女':'F'}
    for row in reader_all_patients:
        subject_id = row['科研病例编号']
        if id not in all_patients:
            all_patients.append(subject_id)
        intime = parse_datetime(row['变量组1|入科时间 '],format_type=1)
        outtime = parse_datetime(row['变量组1|出科时间 '],format_type=1)
        dod = outtime if row['变量组1|出科方式 '] == '死亡' else None
        los_icu = (outtime - intime).total_seconds() / (60 * 60 * 24) if outtime!=None and intime!=None else row['变量组1|ICU在科天数(天) ']
        gender = gender_dict[row['变量组1|性别 ']]
        race = 'ASIAN - CHINESE'
        age = float(row['变量组1|年龄 '])
        if dod==None:
            status = 0 #alive
        else:
            if not all_include:
                if intime + timedelta(days=(consider_hours+timeliness)/24) >= dod:   
                    continue
            if shift:
                if dod>intime + timedelta(days=consider_hours/24+target_days):
                    status = 0 #alive
                else:
                    status = 1 #dead
            else:
                if dod>intime + timedelta(days=target_days):
                    status = 0 #alive
                else:
                    status = 1 #dead
        patients_info_dict[subject_id] = [subject_id, intime, outtime, dod, los_icu, gender, race, age, 0, status]
    # history_dict
    history_dict = {}
    for row in reader_history:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        txt = row['变量组1|既往史 |值'] if row['变量组1|既往史 |值'] !='' else None
        history_dict[subject_id] = txt

    # blood_gas_dict
    blood_gas_dict_1 = {}
    for row in reader_blood_gas_1:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        lactate = row['变量组1|乳酸 |值']
        lactate_time =row['变量组1|乳酸 |时间']
        pco2 = row['变量组1|二氧化碳 |值']
        pco2_time = row['变量组1|二氧化碳 |时间']
        aniongap = row['变量组1|阴离子间隙 |值']
        aniongap_time = row['变量组1|阴离子间隙 |时间']
        if lactate!='':
            data_lactate  = [float(x) for x in lactate.strip().split('\n')[:-2]]
            time_lactate = [x for x in lactate_time.strip().split('\n')[:-2]]
        else:
            data_lactate = None
            time_lactate = None
        if pco2!='':
            data_pco2  = [float(x) for x in pco2.strip().split('\n')[:-2]]
            time_pco2 = [x for x in pco2_time.strip().split('\n')[:-2]]
        else:
            data_pco2 = None
            time_pco2 = None
        if aniongap!='':
            data_aniongap  = [float(x) for x in aniongap.strip().split('\n')[:-2]]
            time_aniongap = [x for x in aniongap_time.strip().split('\n')[:-2]]
        else:
            data_aniongap = None
            time_aniongap = None
        blood_gas_dict_1[subject_id] = [data_lactate, time_lactate, data_pco2, time_pco2, data_aniongap, time_aniongap]

    blood_gas_dict_2 = {}
    for row in reader_blood_gas_2:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        ph = row['变量组1|血液酸碱度 |值']
        ph_time = row['变量组1|血液酸碱度 |时间']
        po2 = row['变量组1|氧分压 |值']
        po2_time = row['变量组1|氧分压 |时间']
        baseexcess = row['变量组1|碱剩余 |值']
        baseexcess_time = row['变量组1|碱剩余 |时间']
        bicarbonate = row['变量组1|标准碳酸氢根 |值']
        bicarbonate_time = row['变量组1|标准碳酸氢根 |时间']
        if ph!='':
            data_ph  = [float(x) for x in ph.strip().split('\n')[:-2]]
            time_ph = [x for x in ph_time.strip().split('\n')[:-2]]
        else:
            data_ph = None
            time_ph = None
        if po2!='':
            data_po2  = [float(x) for x in po2.strip().split('\n')[:-2]]
            time_po2 = [x for x in po2_time.strip().split('\n')[:-2]]
        else:
            data_po2 = None
            time_po2 = None
        if baseexcess!='':
            data_baseexcess  = [float(x) for x in baseexcess.strip().split('\n')[:-2]]
            time_baseexcess = [x for x in baseexcess_time.strip().split('\n')[:-2]]
        else:
            data_baseexcess = None
            time_baseexcess = None
        if bicarbonate!='':
            data_bicarbonate  = [float(x) for x in bicarbonate.strip().split('\n')[:-2]]
            time_bicarbonate = [x for x in bicarbonate_time.strip().split('\n')[:-2]]
        else:
            data_bicarbonate = None
            time_bicarbonate = None
        
        blood_gas_dict_2[subject_id] = [data_ph, time_ph, data_po2, time_po2, data_baseexcess, time_baseexcess, data_bicarbonate, time_bicarbonate]

    #cbc_dict

    cbc_dict_1 = {}
    for row in reader_cbc_1:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        hematocrit = row['变量组1|红细胞压积 |值']
        hematocrit_time = row['变量组1|红细胞压积 |时间']
        rdw = row['变量组1|红细胞分布宽度 |值']
        rdw_time = row['变量组1|红细胞分布宽度 |时间']
        if hematocrit != '':
            data_hematocrit = [float(x) for x in hematocrit.strip().split('\n')[:-2]]
            time_hematocrit = [x for x in hematocrit_time.strip().split('\n')[:-2]]
        else:
            data_hematocrit = None
            time_hematocrit = None
        if rdw != '':
            data_rdw = [float(x) for x in rdw.strip().split('\n')[:-2]]
            time_rdw = [x for x in rdw_time.strip().split('\n')[:-2]]
        else:
            data_rdw = None
            time_rdw = None
        cbc_dict_1[subject_id] = [data_hematocrit, time_hematocrit, data_rdw, time_rdw]

    cbc_dict_2 = {}
    for row in reader_cbc_2:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        hemoglobin = row['变量组1|血红蛋白（血液） |值']
        hemoglobin_time = row['变量组1|血红蛋白（血液） |时间']
        wbc = row['变量组1|白细胞数 |值']
        wbc_time = row['变量组1|白细胞数 |时间']
        platelet = row['变量组1|血小板数 |值']
        platelet_time = row['变量组1|血小板数 |时间']
        if hemoglobin != '':
            data_hemoglobin = [float(x) for x in hemoglobin.strip().split('\n')[:-2]]
            time_hemoglobin = [x for x in hemoglobin_time.strip().split('\n')[:-2]]
        else:
            data_hemoglobin = None
            time_hemoglobin = None
        if wbc != '':
            data_wbc = [float(x) for x in wbc.strip().split('\n')[:-2]]
            time_wbc = [x for x in wbc_time.strip().split('\n')[:-2]]
        else:
            data_wbc = None
            time_wbc = None
        if platelet != '':
            data_platelet = [float(x) for x in platelet.strip().split('\n')[:-2]]
            time_platelet = [x for x in platelet_time.strip().split('\n')[:-2]]
        else:
            data_platelet = None
            time_platelet = None
        cbc_dict_2[subject_id] = [data_hemoglobin, time_hemoglobin, data_wbc, time_wbc, data_platelet, time_platelet]

    #albumin_dict
    albumin_dict={}
    for row in reader_albumin:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        albumin = row['变量组1|白蛋白 |值']
        albumin_time = row['变量组1|白蛋白 |时间']
        if albumin != '':
            data_albumin = [float(x) for x in albumin.strip().split('\n')[:-2]]
            time_albumin = [x for x in albumin_time.strip().split('\n')[:-2]]
        else:
            data_albumin = None
            time_albumin = None
        albumin_dict[subject_id] = [data_albumin, time_albumin]
    #bun_dict
    bun_dict={}
    for row in reader_bun:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        bun = row['变量组1|尿素(生化） |值']
        bun_time = row['变量组1|尿素(生化） |时间']
        if bun != '':
            data_bun = [float(x) for x in bun.strip().split('\n')[:-2]]
            time_bun = [x for x in bun_time.strip().split('\n')[:-2]]
        else:
            data_bun = None
            time_bun = None
        bun_dict[subject_id] = [data_bun, time_bun]

    #calcium_dict
    calcium_dict={}
    for row in reader_calcium:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        calcium = row['变量组1|钙（血气分析） |值']
        calcium_time = row['变量组1|钙（血气分析） |时间']
        if calcium != '':
            data_calcium = [float(x) for x in calcium.strip().split('\n')[:-2]]
            time_calcium = [x for x in calcium_time.strip().split('\n')[:-2]]
        else:
            data_calcium = None
            time_calcium = None
        calcium_dict[subject_id] = [data_calcium, time_calcium]

    #chloride_dict
    chloride_dict={}
    for row in reader_chloride:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        chloride = row['变量组1|氯（生化） |值']
        chloride_time = row['变量组1|氯（生化） |时间']
        if chloride != '':
            data_chloride = [float(x) for x in chloride.strip().split('\n')[:-2]]
            time_chloride = [x for x in chloride_time.strip().split('\n')[:-2]]
        else:
            data_chloride = None
            time_chloride = None
        chloride_dict[subject_id] = [data_chloride, time_chloride]

    #creatinine_dict
    creatinine_dict={}
    for row in reader_creatinine:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        creatinine = row['变量组1|肌酐（生化） |值']
        creatinine_time = row['变量组1|肌酐（生化） |时间']
        if creatinine != '':
            data_creatinine = [float(x) for x in creatinine.strip().split('\n')[:-2]]
            time_creatinine = [x for x in creatinine_time.strip().split('\n')[:-2]]
        else:
            data_creatinine = None
            time_creatinine = None
        creatinine_dict[subject_id] = [data_creatinine, time_creatinine]

    #glucose_dict
    glucose_dict={}
    for row in reader_glucose:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        glucose = row['变量组1|血糖 |值']
        glucose_time = row['变量组1|血糖 |时间']
        data_glucose = []
        time_glucose = []
        if glucose != '':    
                for i in range(len(glucose.strip().split('\n')[:-2])):
                    x = glucose.strip().split('\n')[:-2][i]
                    try:
                        data_glucose.append(float(x))
                        time_glucose.append(glucose_time.strip().split('\n')[:-2][i])
                    except:
                        continue
        else:
            data_glucose = None
            time_glucose = None
        glucose_dict[subject_id] = [data_glucose, time_glucose]


    #sodium_sict
    sodium_dict={}
    for row in reader_sodium:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        sodium1 = row['变量组1|钠（血气分析） |值']
        sodium1_time = row['变量组1|钠（血气分析） |时间']
        sodium2 = row['变量组1|钠（生化） |值']
        sodium2_time = row['变量组1|钠（生化） |时间']
        if sodium1 != '':
            data_sodium1 = [float(x) for x in sodium1.strip().split('\n')[:-2]]
            time_sodium1 = [x for x in sodium1_time.strip().split('\n')[:-2]]
        else:
            data_sodium1 = None
            time_sodium1 = None
        if sodium2 != '':
            data_sodium2 = [float(x) for x in sodium2.strip().split('\n')[:-2]]
            time_sodium2 = [x for x in sodium2_time.strip().split('\n')[:-2]]
        else:
            data_sodium2 = None
            time_sodium2 = None
        sodium_dict[subject_id] = [data_sodium1, time_sodium1, data_sodium2, time_sodium2]

    #potassium_dict
    potassium_dict={}
    for row in reader_potassium:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        potassium = row['变量组1|钾（生化） |值']
        potassium_time = row['变量组1|钾（生化） |时间']
        if potassium != '':
            data_potassium = [float(x) for x in potassium.strip().split('\n')[:-2]]
            time_potassium = [x for x in potassium_time.strip().split('\n')[:-2]]
        else:
            data_potassium = None
            time_potassium = None
        potassium_dict[subject_id] = [data_potassium, time_potassium]

    #coagulation_dict
    coagulation1_dict={}
    for row in reader_coagulation_1:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        ptt = row['变量组1|活化部分凝血活酶时间 |值']
        ptt_time = row['变量组1|活化部分凝血活酶时间 |时间']
        inr = row['变量组1|国际标准化比率 |值']
        inr_time = row['变量组1|国际标准化比率 |时间']
        if ptt != '':
            data_ptt = [float(x) for x in ptt.strip().split('\n')[:-2]]
            time_ptt = [x for x in ptt_time.strip().split('\n')[:-2]]
        else:
            data_ptt = None
            time_ptt = None
        if inr != '':
            data_inr = [float(x) for x in inr.strip().split('\n')[:-2]]
            time_inr = [x for x in inr_time.strip().split('\n')[:-2]]
        else:
            data_inr = None
            time_inr = None
        coagulation1_dict[subject_id] = [data_ptt, time_ptt, data_inr, time_inr]

    coagulation2_dict={}
    for row in reader_coagulation_2:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        pt = row['变量组1|凝血酶原时间 |值']
        pt_time = row['变量组1|凝血酶原时间 |时间']
        if pt != '':
            data_pt = [float(x) for x in pt.strip().split('\n')[:-2]]
            time_pt = [x for x in pt_time.strip().split('\n')[:-2]]
        else:
            data_pt = None
            time_pt = None
        coagulation2_dict[subject_id] = [data_pt, time_pt]

    #enzyme_dict
    enzyme_dict= {}
    for row in reader_enzyme:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        alt = row['变量组1|谷丙转氨酶 |值']
        alt_time = row['变量组1|谷丙转氨酶 |时间']
        ast = row['变量组1|谷草转氨酶 |值']
        ast_time = row['变量组1|谷草转氨酶 |时间']
        if alt != '':
            data_alt = [float(x) for x in alt.strip().split('\n')[:-2]]
            time_alt = [x for x in alt_time.strip().split('\n')[:-2]]
        else:
            data_alt = None
            time_alt = None
        if ast != '':
            data_ast = [float(x) for x in ast.strip().split('\n')[:-2]]
            time_ast = [x for x in ast_time.strip().split('\n')[:-2]]
        else:
            data_ast = None
            time_ast = None
        enzyme_dict[subject_id] = [data_alt, time_alt, data_ast, time_ast]

    ldh_dict = {}
    for row in reader_ldh:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        ldh = row['变量组1|乳酸脱氢酶 |值']
        ldh_time = row['变量组1|乳酸脱氢酶 |时间']
        if ldh != '':
            data_ldh = [float(x) for x in ldh.strip().split('\n')[:-2]]
            time_ldh = [x for x in ldh_time.strip().split('\n')[:-2]]
        else:
            data_ldh = None
            time_ldh = None
        ldh_dict[subject_id] = [data_ldh, time_ldh]

    alp_dict = {}
    for row in reader_alp:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        alp1 = row['变量组1|碱性磷酸酶 |值']
        alp1_time = row['变量组1|碱性磷酸酶 |时间']
        alp2 = row['变量组1|碱性磷酸酶 (1)|值']
        alp2_time = row['变量组1|碱性磷酸酶 (1)|时间']
        bilirubin_total = row['变量组1|总胆红素 |值']
        bilirubin_total_time = row['变量组1|总胆红素 |时间']
        if alp1 != '':
            data_alp1 = [float(x) for x in alp1.strip().split('\n')[:-2]]
            time_alp1 = [x for x in alp1_time.strip().split('\n')[:-2]]
        else:
            data_alp1 = None
            time_alp1 = None
        if alp2 != '':
            data_alp2 = [float(x) for x in alp2.strip().split('\n')[:-2]]
            time_alp2 = [x for x in alp2_time.strip().split('\n')[:-2]]
        else:
            data_alp2 = None
            time_alp2 = None
        if bilirubin_total != '':
            data_bilirubin_total = [float(x) for x in bilirubin_total.strip().split('\n')[:-2]]
            time_bilirubin_total = [x for x in bilirubin_total_time.strip().split('\n')[:-2]]
        else:
            data_bilirubin_total = None
            time_bilirubin_total = None
        alp_dict[subject_id] = [data_alp1, time_alp1, data_alp2, time_alp2, data_bilirubin_total, time_bilirubin_total]
    #score_dict
    score_dict = {}
    for row in reader_score:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        sofa = row['变量组1|SOFA分值 |值']
        sofa_time = row['变量组1|SOFA分值 |时间']
        gcs = row['变量组1|GCS分值 |值']
        gcs_time = row['变量组1|GCS分值 |时间']
        if sofa != '':
            data_sofa = [float(x) for x in sofa.strip().split('\n')[:-2]]
            time_sofa = [x for x in sofa_time.strip().split('\n')[:-2]]
        else:
            data_sofa = None
            time_sofa = None
        if gcs != '':
            data_gcs = [float(x) for x in gcs.strip().split('\n')[:-2]]
            time_gcs = [x for x in gcs_time.strip().split('\n')[:-2]]
        else:
            data_gcs = None
            time_gcs = None
        score_dict[subject_id] = [data_sofa, time_sofa, data_gcs, time_gcs]
        
    #dopamine_dict
    dopamine_ref_dict = {'多巴胺针':20, '(大)盐酸多巴胺注射液[启泽]':100}
    dopamine_dict={}
    for row in reader_dopamine:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        dopamine = row['变量组1|医嘱名称 |值']
        dopamine_time = row['变量组1|医嘱名称 |时间']
        if dopamine != '':
            data_dopamine = [dopamine_ref_dict[x] for x in dopamine.strip().split('\n')]
            time_dopamine = [x for x in dopamine_time.strip().split('\n')]
        else:
            data_dopamine = None
            time_dopamine = None
        dopamine_dict[subject_id] = [data_dopamine, time_dopamine]

    # epinephrine_dict
    epinephrine_ref_dict = {'肾上腺素注射液':1, '肾上腺素针':1, '异丙肾上腺素针':1, '[利其安]盐酸肾上腺素注射液':1}
    epinephrine_dict ={}
    for row in reader_epinephrine:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        epinephrine = row['变量组1|医嘱名称 |值']
        epinephrine_time = row['变量组1|医嘱名称 |时间']
        if epinephrine != '':
            data_epinephrine = []
            time_epinephrine= []
            data_phenylephrine = []
            time_phenylephrine = []

            epinephrine_list =  [x for x in epinephrine.strip().split('\n')]
            time_epinephrine_list = [x for x in epinephrine_time.strip().split('\n')]
            for i in range(len(epinephrine_list)):
                if epinephrine_list[i] == '去氧肾上腺素针(新福林)':
                    data_phenylephrine.append(10)
                    time_phenylephrine.append(time_epinephrine_list[i])
                else:
                    data_epinephrine.append(epinephrine_ref_dict[epinephrine_list[i]])
                    time_epinephrine.append(time_epinephrine_list[i])
        else:
            data_epinephrine = None
            time_epinephrine =  None
            data_phenylephrine =  None
            time_phenylephrine =  None
        epinephrine_dict[subject_id] = [data_epinephrine, time_epinephrine, data_phenylephrine, time_phenylephrine]

    # norepinephrine_dict
    norepinephrine_ref_dict = {'去甲肾上腺素针':2, '去甲肾上腺素注射液[利舒安]':8}
    norepinephrine_dict={}
    for row in reader_norepinephrine:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        norepinephrine = row['变量组1|医嘱名称 |值']
        norepinephrine_time = row['变量组1|医嘱名称 |时间']
        if norepinephrine != '':
            norepinephrine_list = [x for x in norepinephrine.strip().split('\n')]
            norepinephrine_time_list = [x for x in norepinephrine_time.strip().split('\n')]
            data_norepinephrine = []
            time_norepinephrine = []
            for i in range(len(norepinephrine_list)):
                if norepinephrine_list[i] in norepinephrine_ref_dict.keys():
                    data_norepinephrine.append(norepinephrine_ref_dict[norepinephrine_list[i]])
                    time_norepinephrine.append(norepinephrine_time_list[i])
        else:
            data_norepinephrine = None
            time_norepinephrine = None
        norepinephrine_dict[subject_id] = [data_norepinephrine, time_norepinephrine]
    #dobutamine_dict
    dobutamine_dict={}
    dobutamine_ref_dict = {'多巴酚丁胺针':20}
    for row in reader_dobutamine:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        dobutamine = row['变量组1|医嘱名称 |值']
        dobutamine_time = row['变量组1|医嘱名称 |时间']
        if dobutamine != '':
            dobutamine_data = [dobutamine_ref_dict[x] for x in dobutamine.strip().split('\n')]
            dobutamine_time = [x for x in dobutamine_time.strip().split('\n')]
        else:
            dobutamine_data = None
            dobutamine_time = None
        dobutamine_dict[subject_id] = [dobutamine_data, dobutamine_time]
    #milrinone_dict
    milrinone_dict={}
    milrinone_ref_dict = {'米力农针[力康]':5, '[米立坦]米力农注射液':5, '米力农注射液(海普)':10}
    for row in reader_milrinone:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        milrinone = row['变量组1|医嘱名称 |值']
        milrinone_time = row['变量组1|医嘱名称 |时间']
        if milrinone != '':
            milrinone_data = [milrinone_ref_dict[x] for x in milrinone.strip().split('\n')]
            milrinone_time = [x for x in milrinone_time.strip().split('\n')]
        else:
            milrinone_data = None
            milrinone_time= None
        milrinone_dict[subject_id] = [milrinone_data, milrinone_time]

    #vital_dict
    vital_dict1 = {}
    vital_dict2 = {}
    for row in reader_vital1:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        
        sbp = row['变量组1|收缩压 |值']
        sbp_time = row['变量组1|收缩压 |时间']
        dbp = row['变量组1|舒张压 |值']
        dbp_time = row['变量组1|舒张压 |时间']
        mbp = row['变量组1|平均压 |值']
        mbp_time = row['变量组1|平均压 |时间']
        if sbp != '':
            data_sbp = [float(x) for x in sbp.strip().split('\n')[:-2]]
            time_sbp = [x for x in sbp_time.strip().split('\n')[:-2]]
        else:
            data_sbp = None
            time_sbp = None
        if dbp != '':
            data_dbp = [float(x) for x in dbp.strip().split('\n')[:-2]]
            time_dbp= [x for x in dbp_time.strip().split('\n')[:-2]]
        else:
            data_dbp = None
            time_dbp = None
        if mbp != '':
            data_mbp = [float(x) for x in mbp.strip().split('\n')[:-2]]
            time_mbp = [x for x in mbp_time.strip().split('\n')[:-2]]
        else:
            data_mbp = None
            time_mbp = None
        vital_dict1[subject_id] = [data_sbp, time_sbp, data_dbp, time_dbp, data_mbp, time_mbp]

    for row in reader_vital2:
        subject_id = row['科研病例编号']
        if subject_id not in all_patients:
            all_patients.append(subject_id)
        heart_rate = row['变量组1|心率 |值']
        heart_rate_time = row['变量组1|心率 |时间']
        resp_rate = row['变量组1|呼吸频率 |值']
        resp_rate_time = row['变量组1|呼吸频率 |时间']
        temperature = row['变量组1|体温 |值']
        temperature_time = row['变量组1|体温 |时间']
        if heart_rate != '':
            data_heart_rate = [float(x) for x in heart_rate.strip().split('\n')[:-2]]
            time_heart_rate = [x for x in heart_rate_time.strip().split('\n')[:-2]]
        else:
            data_heart_rate = None
            time_heart_rate = None
        if resp_rate != '':
            data_resp_rate = [float(x) for x in resp_rate.strip().split('\n')[:-2]]
            time_resp_rate = [x for x in resp_rate_time.strip().split('\n')[:-2]]
        else:
            data_resp_rate = None
            time_resp_rate = None
        if temperature != '':
            data_temperature = [float(x) for x in temperature.strip().split('\n')[:-2]]
            time_temperature = [x for x in temperature_time.strip().split('\n')[:-2]]
        else:
            data_temperature = None
            time_temperature = None
        vital_dict2[subject_id] = [data_heart_rate, time_heart_rate, data_resp_rate, time_resp_rate, data_temperature, time_temperature]

    print('start package')
    records = []
    for sub in all_patients:
        if sub in patients_info_dict.keys():
            info = patients_info_dict[sub]
            history = history_dict[sub] if sub in history_dict.keys() else None
            flag = False
            blood_gas = np.zeros((consider_hours, 5))
            blood_gas_mask = np.zeros((consider_hours, 5))
            try:
                blood_gas_data_1 = blood_gas_dict_1[sub]
                flag = True
            except:
                blood_gas_data_1 = None
            try:
                blood_gas_data_2 = blood_gas_dict_2[sub]
                flag = True
            except:
                blood_gas_data_2 = None

            cbc = np.zeros((consider_hours, 5))
            cbc_mask = np.zeros((consider_hours, 5))
            try:
                cbc_data_1 = cbc_dict_1[sub]
                flag = True
            except:
                cbc_data_1 = None
            try:
                cbc_data_2 = cbc_dict_2[sub]
                flag = True
            except:
                cbc_data_2 = None
            
            chemistry = np.zeros((consider_hours, 10))
            chemistry_mask = np.zeros((consider_hours, 10))
            try:
                albumin_data = albumin_dict[sub]
                flag = True
            except:
                albumin_data = None
            try:
                bun_data = bun_dict[sub]
                flag = True
            except:
                bun_data = None
            try:
                calcium_data = calcium_dict[sub]
                flag = True
            except:
                calcium_data = None
            try:
                chloride_data = chloride_dict[sub]
                flag = True
            except:
                chloride_data = None
            try:
                creatinine_data = creatinine_dict[sub]
                flag = True
            except:
                creatinine_data = None
            try:
                glucose_data = glucose_dict[sub]
                flag = True
            except:
                glucose_data = None
            try:
                sodium_data = sodium_dict[sub]
                flag = True
            except:
                sodium_data = None
            try:
                potassium_data = potassium_dict[sub]
                flag = True
            except:
                potassium_data = None
            

            coagulation = np.zeros((consider_hours, 3))
            coagulation_mask = np.zeros((consider_hours, 3))
            try:
                coagulation_data_1 = coagulation1_dict[sub]
                flag = True
            except:
                coagulation_data_1 = None
            try:
                coagulation_data_2 = coagulation2_dict[sub]
                flag = True
            except:
                coagulation_data_2 = None

            enzyme = np.zeros((consider_hours, 5))
            enzyme_mask = np.zeros((consider_hours, 5))
            try:
                enzyme_data = enzyme_dict[sub]
                flag = True
            except:
                enzyme_data = None
            try:
                ldh_data = ldh_dict[sub]
                flag = True
            except:
                ldh_data = None
            try:
                alp_data = alp_dict[sub]
                flag = True
            except:
                alp_data = None
            
            gcs = np.zeros((consider_hours, 1))
            gcs_mask = np.zeros((consider_hours, 1))
            sofa = np.zeros((consider_hours, 1))
            sofa_mask = np.zeros((consider_hours, 1))
            try:
                score_data = score_dict[sub]
                flag = True
            except:
                score_data = None

            treatment = np.zeros((consider_hours, 7))
            treatment_mask = np.ones((consider_hours, 7))
            try:
                dopamine_data = dopamine_dict[sub]
                flag = True
            except:
                dopamine_data = None
            try:
                epinephrine_data = epinephrine_dict[sub]
                flag = True
            except:
                epinephrine_data = None
            try:
                norepinephrine_data = norepinephrine_dict[sub]
                flag = True
            except:
                norepinephrine_data = None
            try:
                dobutamine_data = dobutamine_dict[sub]
                flag = True
            except:
                dobutamine_data = None
            try:
                milrinone_data = milrinone_dict[sub]
                flag = True
            except:
                milrinone_data = None
            
            vital = np.zeros((consider_hours, 6))
            vital_mask = np.zeros((consider_hours, 6))
            try:
                vital_data_1= vital_dict1[sub]
                flag = True
            except:
                vital_data_1 = None
            try:
                vital_data_2 = vital_dict2[sub]
                flag = True
            except:
                vital_data_2 = None
            
            if flag ==True:
                if blood_gas_data_1!=None:
                    lactate = blood_gas_data_1[0]
                    time_lactate = blood_gas_data_1[1]
                    pco2 = blood_gas_data_1[2]
                    time_pco2 = blood_gas_data_1[3]
                    aniongap = blood_gas_data_1[4]
                    time_aniongap = blood_gas_data_1[5]
                    if time_lactate!=None:
                        for i in range(len(time_lactate)):
                            if 0<(parse_datetime(time_lactate[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_lactate[i])-info[1]).total_seconds()/3600)
                                blood_gas[diff,3] = lactate[i]
                                blood_gas_mask[diff,3] = 1
                    if pco2!=None:
                        for i in range(len(time_pco2)):
                            if 0<(parse_datetime(time_pco2[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_pco2[i])-info[1]).total_seconds()/3600)
                                blood_gas[diff,1] = pco2[i]
                                blood_gas_mask[diff,1] = 1
                    if aniongap!=None:
                        for i in range(len(time_aniongap)):
                            if 0<(parse_datetime(time_aniongap[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_aniongap[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,1] = aniongap[i]
                                chemistry_mask[diff,1] = 1
                if blood_gas_data_2!=None:
                    ph = blood_gas_data_2[0]
                    time_ph = blood_gas_data_2[1]
                    po2 = blood_gas_data_2[2]
                    time_po2 = blood_gas_data_2[3]
                    baseexcess = blood_gas_data_2[4]
                    time_baseexcess = blood_gas_data_2[5]
                    bicarbonate = blood_gas_data_2[6]
                    time_bicarbonate = blood_gas_data_2[7]
                    if time_ph!=None:
                        for i in range(len(time_ph)):
                            if 0<(parse_datetime(time_ph[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_ph[i])-info[1]).total_seconds()/3600)
                                blood_gas[diff,4] = ph[i]
                                blood_gas_mask[diff,4] = 1
                    if time_po2!=None:
                        for i in range(len(time_po2)):
                            if 0<(parse_datetime(time_po2[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_po2[i])-info[1]).total_seconds()/3600)
                                blood_gas[diff,0] = po2[i]
                                blood_gas_mask[diff,0] = 1
                    if time_baseexcess!=None:
                        for i in range(len(time_baseexcess)):
                            if 0<(parse_datetime(time_baseexcess[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_baseexcess[i])-info[1]).total_seconds()/3600)
                                blood_gas[diff,2] = baseexcess[i]
                                blood_gas_mask[diff,2] = 1
                    if time_bicarbonate!=None:
                        for i in range(len(time_bicarbonate)):
                            if 0<(parse_datetime(time_bicarbonate[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_bicarbonate[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,2] = bicarbonate[i]
                                chemistry_mask[diff,2] = 1
                if cbc_data_1!=None:
                    hematocrit = cbc_data_1[0]
                    time_hematocrit = cbc_data_1[1]
                    rdw = cbc_data_1[2]
                    time_rdw = cbc_data_1[3]
                    if time_hematocrit!=None:
                        for i in range(len(time_hematocrit)):
                            if 0<(parse_datetime(time_hematocrit[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_hematocrit[i])-info[1]).total_seconds()/3600)
                                cbc[diff,0] = hematocrit[i]
                                cbc_mask[diff,0] = 1
                    if time_rdw!=None:
                        for i in range(len(time_rdw)):
                            if 0<(parse_datetime(time_rdw[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_rdw[i])-info[1]).total_seconds()/3600)
                                cbc[diff,4] = rdw[i]
                                cbc_mask[diff,4] = 1
                if cbc_data_2!=None:
                    hemoglobin = cbc_data_2[0]
                    time_hemoglobin = cbc_data_2[1]
                    wbc = cbc_data_2[2]
                    time_wbc = cbc_data_2[3]
                    platelet = cbc_data_2[4]
                    time_platelet = cbc_data_2[5]
                    if time_hemoglobin!=None:
                        for i in range(len(time_hemoglobin)):
                            if 0<(parse_datetime(time_hemoglobin[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_hemoglobin[i])-info[1]).total_seconds()/3600)
                                cbc[diff,1] = hemoglobin[i]
                                cbc_mask[diff,1] = 1
                    if time_wbc!=None:
                        for i in range(len(time_wbc)):
                            if 0<(parse_datetime(time_wbc[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_wbc[i])-info[1]).total_seconds()/3600)
                                cbc[diff,2] = wbc[i]
                                cbc_mask[diff,2] = 1
                    if time_platelet!=None:
                        for i in range(len(time_platelet)):
                            if 0<(parse_datetime(time_platelet[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_platelet[i])-info[1]).total_seconds()/3600)
                                cbc[diff,3] = platelet[i]
                                cbc_mask[diff,3] = 1
                if albumin_data!=None:
                    albumin = albumin_data[0]
                    time_albumin = albumin_data[1]
                    if time_albumin!=None:
                        for i in range(len(time_albumin)):
                            if 0<(parse_datetime(time_albumin[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_albumin[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,0] = albumin[i]
                                chemistry_mask[diff,0] = 1
                if bun_data!=None:
                    bun = bun_data[0]
                    time_bun = bun_data[1]
                    if time_bun!=None:
                        for i in range(len(time_bun)):
                            if 0<(parse_datetime(time_bun[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_bun[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,3] = bun[i]
                                chemistry_mask[diff,3] = 1
                if calcium_data!=None:
                    calcium = calcium_data[0]
                    time_calcium = calcium_data[1]
                    if time_calcium!=None:
                        for i in range(len(time_calcium)):
                            if 0<(parse_datetime(time_calcium[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_calcium[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,4] = calcium[i]
                                chemistry_mask[diff,4] = 1
                if chloride_data!=None:
                    chloride = chloride_data[0]
                    time_chloride = chloride_data[1]
                    if time_chloride!=None:
                        for i in range(len(time_chloride)):
                            if 0<(parse_datetime(time_chloride[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_chloride[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,5] = chloride[i]
                                chemistry_mask[diff,5] = 1

                if creatinine_data!=None:   
                    creatinine = creatinine_data[0]
                    time_creatinine = creatinine_data[1]
                    if time_creatinine!=None:
                        for i in range(len(time_creatinine)):
                            if 0<(parse_datetime(time_creatinine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_creatinine[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,6] = creatinine[i]
                                chemistry_mask[diff,6] = 1
                
                if glucose_data!=None:
                    glucose = glucose_data[0]
                    time_glucose = glucose_data[1]
                    if time_glucose!=None:
                        for i in range(len(time_glucose)):
                            if 0<(parse_datetime(time_glucose[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_glucose[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,7] = glucose[i]
                                chemistry_mask[diff,7] = 1
                if sodium_data!=None:
                    sodium1 = sodium_data[0]
                    time_sodium1 = sodium_data[1]
                    sodium2 = sodium_data[2]
                    time_sodium2 = sodium_data[3]
                    if sodium1!=None:
                        for i in range(len(time_sodium1)):
                            if 0<(parse_datetime(time_sodium1[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_sodium1[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,8] = sodium1[i]
                                chemistry_mask[diff,8] = 1
                    if sodium2!=None:
                        for i in range(len(time_sodium2)):
                            if 0<(parse_datetime(time_sodium2[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_sodium2[i])-info[1]).total_seconds()/3600)
                                if chemistry_mask[diff,8] ==0:
                                    chemistry[diff,8] = sodium2[i]
                if potassium_data!=None:
                    potassium = potassium_data[0]
                    time_potassium = potassium_data[1]
                    if time_potassium!=None:
                        for i in range(len(time_potassium)):
                            if 0<(parse_datetime(time_potassium[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_potassium[i])-info[1]).total_seconds()/3600)
                                chemistry[diff,9] = potassium[i]
                                chemistry_mask[diff,9] = 1
                if coagulation_data_1!=None:
                    ptt = coagulation_data_1[0]
                    time_ptt = coagulation_data_1[1]
                    inr = coagulation_data_1[2]
                    time_inr = coagulation_data_1[3]
                    if ptt!=None:
                        for i in range(len(time_ptt)):
                            if 0<(parse_datetime(time_ptt[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_ptt[i])-info[1]).total_seconds()/3600)
                                coagulation[diff,1] = ptt[i]
                                coagulation_mask[diff,1] = 1
                    if inr!=None:
                        for i in range(len(time_inr)):
                            if 0<(parse_datetime(time_inr[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_inr[i])-info[1]).total_seconds()/3600)
                                coagulation[diff,2] = inr[i]
                                coagulation_mask[diff,2] = 1
                if coagulation_data_2!=None:
                    pt = coagulation_data_2[0]
                    time_pt = coagulation_data_2[1]
                    if pt!=None:
                        for i in range(len(time_pt)):
                            if 0<(parse_datetime(time_pt[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_pt[i])-info[1]).total_seconds()/3600)
                                coagulation[diff,0] = pt[i]
                                coagulation_mask[diff,0] = 1
                if enzyme_data!=None:
                    alt = enzyme_data[0]
                    time_alt = enzyme_data[1]
                    ast = enzyme_data[2]
                    time_ast = enzyme_data[3]
                    if alt!=None:
                        for i in range(len(time_alt)):
                            if 0<(parse_datetime(time_alt[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_alt[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,0] = alt[i]
                                enzyme_mask[diff,0] = 1
                    if ast!=None:
                        for i in range(len(time_ast)):
                            if 0<(parse_datetime(time_ast[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_ast[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,2] = ast[i]
                                enzyme_mask[diff,2] = 1
                if ldh_data!=None:
                    ldh = ldh_data[0]
                    time_ldh = ldh_data[1]
                    if ldh!=None:
                        for i in range(len(time_ldh)):
                            if 0<(parse_datetime(time_ldh[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_ldh[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,4] = ldh[i]
                                enzyme_mask[diff,4] = 1
                if alp_data!=None:
                    alp1 = alp_data[0]
                    time_alp1 = alp_data[1]
                    alp2 = alp_data[2]
                    time_alp2 = alp_data[3]
                    bilirubin_total = alp_data[4]
                    time_bilirubin_total = alp_data[5]
                    if alp1!=None:
                        for i in range(len(time_alp1)):
                            if 0<(parse_datetime(time_alp1[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_alp1[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,1] = alp1[i]
                                enzyme_mask[diff,1] = 1
                    if alp2!=None:
                        for i in range(len(time_alp2)):
                            if 0<(parse_datetime(time_alp2[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_alp2[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,1] = alp2[i]
                                enzyme_mask[diff,1] = 1
                    if bilirubin_total!=None:
                        for i in range(len(time_bilirubin_total)):
                            if 0<(parse_datetime(time_bilirubin_total[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_bilirubin_total[i])-info[1]).total_seconds()/3600)
                                enzyme[diff,3] = bilirubin_total[i]
                                enzyme_mask[diff,3] = 1

                    
                
                if score_data!= None:
                    sofa_ = score_data[0]
                    time_sofa = score_data[1]
                    gcs_ = score_data[2]
                    time_gcs = score_data[3]
                    if sofa_!=None:
                        for i in range(len(time_sofa)):
                            if 0<(parse_datetime(time_sofa[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_sofa[i])-info[1]).total_seconds()/3600)
                                sofa[diff,0] = sofa_[i]
                                sofa_mask[diff,0] = 1
                    if gcs_!=None:
                        for i in range(len(time_gcs)):
                            if 0<(parse_datetime(time_gcs[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_gcs[i])-info[1]).total_seconds()/3600)
                                gcs[diff,0] = gcs_[i]
                                gcs_mask[diff,0] = 1
                
                if vital_data_1!= None:
                    sbp = vital_data_1[0]
                    time_sbp = vital_data_1[1]
                    dbp = vital_data_1[2]
                    time_dbp = vital_data_1[3]
                    mbp = vital_data_1[4]
                    time_mbp = vital_data_1[5]
                    if sbp!=None:
                        for i in range(len(time_sbp)):
                            if 0<(parse_datetime(time_sbp[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_sbp[i])-info[1]).total_seconds()/3600)
                                vital[diff,1] = sbp[i]
                                vital_mask[diff,1] = 1
                    if dbp!=None:
                        for i in range(len(time_dbp)):
                            if 0<(parse_datetime(time_dbp[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_dbp[i])-info[1]).total_seconds()/3600)
                                vital[diff,2] = sbp[i]
                                vital_mask[diff,2] = 1
                    if mbp!=None:
                        for i in range(len(time_mbp)):
                            if 0<(parse_datetime(time_mbp[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_mbp[i])-info[1]).total_seconds()/3600)
                                vital[diff,3] = mbp[i]
                                vital_mask[diff,3] = 1
                if vital_data_2!=None:
                    heart_rate = vital_data_2[0]
                    time_heart_rate = vital_data_2[1]
                    resp_rate = vital_data_2[2]
                    time_resp_rate = vital_data_2[3]
                    temperature = vital_data_2[4]
                    time_temperature = vital_data_2[5]
                    if heart_rate!=None:
                        for i in range(len(time_heart_rate)):
                            if 0<(parse_datetime(time_heart_rate[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_heart_rate[i])-info[1]).total_seconds()/3600)
                                vital[diff,0] = heart_rate[i]
                                vital_mask[diff,0] = 1
                    if resp_rate!=None:
                        for i in range(len(time_resp_rate)):
                            if 0<(parse_datetime(time_resp_rate[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_resp_rate[i])-info[1]).total_seconds()/3600)
                                vital[diff,4] = resp_rate[i]
                                vital_mask[diff,4] = 1
                    if temperature!=None:
                        for i in range(len(time_temperature)):
                            if 0<(parse_datetime(time_temperature[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_temperature[i])-info[1]).total_seconds()/3600)
                                vital[diff,5] = temperature[i]
                                vital_mask[diff,5] = 1
                if dopamine_data!= None:
                    dopamine = dopamine_data[0]
                    time_dopamine = dopamine_data[1]
                    if dopamine!=None:
                        for i in range(len(time_dopamine)):
                            if 0<(parse_datetime(time_dopamine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_dopamine[i])-info[1]).total_seconds()/3600)
                                treatment[i,0] += dopamine[i]
                
                if epinephrine_data!=None:
                    epinephrine = epinephrine_data[0]
                    time_epinephrine = epinephrine_data[1]
                    phenylephrine = epinephrine_data[2]
                    time_phenylephrine = epinephrine_data[3]
                    if epinephrine!=None:
                        for i in range(len(time_epinephrine)):
                            if 0<(parse_datetime(time_epinephrine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_epinephrine[i])-info[1]).total_seconds()/3600)
                                treatment[i,1] += epinephrine[i]
                    if phenylephrine!=None:
                        for i in range(len(time_phenylephrine)):
                            if 0<(parse_datetime(time_phenylephrine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_phenylephrine[i])-info[1]).total_seconds()/3600)
                                treatment[i,3] += phenylephrine[i]

                if norepinephrine_data!=None:
                    norepinephrine = norepinephrine_data[0]
                    time_norepinephrine = norepinephrine_data[1]
                    if norepinephrine!=None:
                        for i in range(len(time_norepinephrine)):
                            if 0<(parse_datetime(time_norepinephrine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_norepinephrine[i])-info[1]).total_seconds()/3600)
                                treatment[i,2] += norepinephrine[i]

                if dobutamine_data!=None:
                    dobutamine = dobutamine_data[0]
                    time_dobutamine = dobutamine_data[1]
                    if dobutamine!=None:
                        for i in range(len(time_dobutamine)):
                            if 0<(parse_datetime(time_dobutamine[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_dobutamine[i])-info[1]).total_seconds()/3600)
                                treatment[i,5] += dobutamine[i]

                if milrinone_data!=None:
                    milrinone = milrinone_data[0]
                    time_milrinone = milrinone_data[1]
                    if milrinone!=None:
                        for i in range(len(time_milrinone)):
                            if 0<(parse_datetime(time_milrinone[i])-info[1]).total_seconds() < (consider_hours)*3600:
                                diff = math.floor((parse_datetime(time_milrinone[i])-info[1]).total_seconds()/3600)
                                treatment[i,6] += milrinone[i]

                all_exist = (blood_gas_mask==1).sum() + (cbc_mask==1).sum() + (chemistry_mask==1).sum() + \
                        (coagulation_mask==1).sum()+ (enzyme_mask==1).sum() + (gcs_mask==1).sum() + (sofa_mask==1).sum() + (vital_mask==1).sum()
        
                total_value = consider_hours*(32)
                exist_rate = all_exist/total_value
                if exist_rate>(1-missing_throshold):
                    records.append({'info':info, 'history':history, 'blood_gas':[blood_gas, blood_gas_mask], 'cbc':[cbc, cbc_mask],
                                'chemistry': [chemistry, chemistry_mask], 'coagulation':[coagulation, coagulation_mask], 'enzyme':[enzyme, enzyme_mask],
                                'gcs':[gcs, gcs_mask], 'sofa':[sofa, sofa_mask], 'vital': [vital, vital_mask], 'treatment': [treatment, treatment_mask]
                                    })       

        else:
            continue
# print(len(records)) 
# with open(f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/output/zjhosp/Use_{consider_hours}_hours_predict_intime_plus_{target_days}_days_for_{timeliness}_hours_before_end_{missing_throshold}.pkl', 'wb') as f:
#     pickle.dump(records, f)
    return records