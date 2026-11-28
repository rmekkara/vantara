from __future__ import annotations
from pathlib import Path
from datetime import datetime
import glob, joblib, pandas as pd, numpy as np
from features import FEATURES, build_hourly_features
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; ART=ROOT/'model'/'model.joblib'
_MODEL=None; _SENSORS=None; _MACHINES=None

def _load():
    global _MODEL,_SENSORS,_MACHINES
    if _MODEL is None: _MODEL=joblib.load(ART)
    if _SENSORS is None: _SENSORS=pd.concat([pd.read_csv(p) for p in glob.glob(str(DATA/'sensor_readings_*.csv.gz'))],ignore_index=True)
    if _MACHINES is None: _MACHINES=pd.read_csv(DATA/'machines.csv').set_index('machine_id')

def _unavailable(mid,msg,code='UNAVAILABLE'):
    return {'machine_id':mid,'health_score':None,'anomaly_score':None,'risk':'UNKNOWN','predicted_failure_window':None,'main_signals':[],'model_version':_MODEL.get('model_version','unknown') if _MODEL else 'unknown','status':code,'error':msg}

def score_machine(machine_id: str, as_of_time: str|datetime):
    try: _load()
    except Exception as e: return _unavailable(machine_id,f'model/data load failed: {e}')
    if machine_id not in _MACHINES.index: return _unavailable(machine_id,'unknown machine_id','INVALID_INPUT')
    if _MACHINES.loc[machine_id,'machine_class'] not in _MODEL['pilot_classes']: return _unavailable(machine_id,'model validated only for pilot classes IMM and VMC','OUT_OF_SCOPE')
    try: ts=pd.to_datetime(as_of_time,utc=True)
    except Exception: return _unavailable(machine_id,'invalid as_of_time','INVALID_INPUT')
    raw=_SENSORS[(_SENSORS.machine_id==machine_id)&(pd.to_datetime(_SENSORS.timestamp,utc=True)<=ts)].copy()
    raw=raw[pd.to_datetime(raw.timestamp,utc=True)>=ts-pd.Timedelta(hours=72)]
    if len(raw)<12: return _unavailable(machine_id,'insufficient recent readings (<12 in 72h)')
    feats=build_hourly_features(raw)
    row=feats[feats.timestamp<=ts].sort_values('timestamp').tail(1)
    if row.empty: return _unavailable(machine_id,'no feature row available')
    if float(row.stale_ratio_24h.iloc[0])>.5: return _unavailable(machine_id,'sensor feed appears stale','STALE_DATA')
    if float(row.missing_ratio_24h.iloc[0])>.35: return _unavailable(machine_id,'too many invalid/missing readings','DATA_QUALITY_ERROR')
    p=float(_MODEL['pipeline'].predict_proba(row[FEATURES])[:,1][0])
    if p>=.85: risk='HIGH'; win='24-48 hours'
    elif p>=.55: risk='MEDIUM'; win='48-72 hours'
    else: risk='LOW'; win='No failure window predicted'
    base=_MODEL['pipeline'].named_steps['clf'].coef_[0]
    x=_MODEL['pipeline'].named_steps['impute'].transform(row[FEATURES]); x=_MODEL['pipeline'].named_steps['scale'].transform(x)[0]
    contributions=np.abs(base*x); idx=np.argsort(contributions)[::-1][:3]
    signals=[FEATURES[i] for i in idx if np.isfinite(contributions[i])]
    return {'machine_id':machine_id,'health_score':round(100*(1-p),1),'anomaly_score':round(p,4),'risk':risk,'predicted_failure_window':win,'main_signals':signals,'model_version':_MODEL['model_version'],'status':'OK','error':None,'as_of_time':ts.isoformat()}
if __name__=='__main__':
 import argparse,json
 p=argparse.ArgumentParser(); p.add_argument('machine_id'); p.add_argument('as_of_time'); a=p.parse_args(); print(json.dumps(score_machine(a.machine_id,a.as_of_time),indent=2))
