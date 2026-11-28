from pathlib import Path
import glob,json,joblib
import numpy as np,pandas as pd
from sklearn.metrics import precision_score,recall_score,confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from features import FEATURES,build_hourly_features,label_windows
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; OUT=ROOT/'evaluation'; OUT.mkdir(exist_ok=True)
sensors=pd.concat([pd.read_csv(p) for p in glob.glob(str(DATA/'sensor_readings_*.csv.gz'))],ignore_index=True)
machines=pd.read_csv(DATA/'machines.csv'); fails=pd.read_csv(DATA/'failure_labels.csv'); fails['failure_time']=pd.to_datetime(fails.failure_time,utc=True)
pilot=set(machines.loc[machines.machine_class.isin(['IMM','VMC']),'machine_id']); sensors=sensors[sensors.machine_id.isin(pilot)]; fails=fails[fails.machine_id.isin(pilot)].sort_values('failure_time')
feat=label_windows(build_hourly_features(sensors),fails).dropna(subset=FEATURES,how='all').sort_values('timestamp')
cut=feat.timestamp.quantile(.70); tr=feat[feat.timestamp<cut]; te=feat[feat.timestamp>=cut]
model=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',RobustScaler()),('clf',LogisticRegression(class_weight='balanced',max_iter=2000,random_state=42,C=.25))]); model.fit(tr[FEATURES],tr.target)
ptr=model.predict_proba(tr[FEATURES])[:,1]
best=(.5,-1)
for th in np.arange(.35,.86,.01):
 y=(ptr>=th).astype(int); p=precision_score(tr.target,y,zero_division=0); r=recall_score(tr.target,y,zero_division=0); f=2*p*r/(p+r) if p+r else 0
 if f>best[1]: best=(float(th),float(f))
th=best[0]; pte=model.predict_proba(te[FEATURES])[:,1]; yhat=(pte>=th).astype(int); tn,fp,fn,tp=confusion_matrix(te.target,yhat,labels=[0,1]).ravel()
allp=model.predict_proba(feat[FEATURES])[:,1]; scored=feat[['timestamp','machine_id','target']].copy(); scored['score']=allp
rows=[]
for _,f in fails.iterrows():
 w=scored[(scored.machine_id==f.machine_id)&(scored.timestamp>=f.failure_time-pd.Timedelta(hours=72))&(scored.timestamp<f.failure_time)]
 a=w[w.score>=th]
 earliest=a.timestamp.min() if len(a) else pd.NaT
 lead=(f.failure_time-earliest).total_seconds()/3600 if pd.notna(earliest) else None
 rows.append({'failure_id':f.failure_id,'machine_id':f.machine_id,'machine_class':f.machine_class,'failure_time':f.failure_time.isoformat(),'failure_mode':f.failure_mode,'evaluation_scope':'TEST' if f.failure_time>=cut else 'TRAIN_REFERENCE','detected':bool(len(a)),'earliest_alert':earliest.isoformat() if pd.notna(earliest) else None,'lead_hours':round(lead,1) if lead is not None else None,'detected_ge_24h':bool(lead is not None and lead>=24)})
bt=pd.DataFrame(rows); bt.to_csv(OUT/'failure_backtest.csv',index=False)
testfail=bt[bt.evaluation_scope=='TEST']; metrics={'model_version':'pm-logreg-v1.0.0','evaluation_design':'chronological 70/30 hourly holdout; threshold selected on training only; event results reported for every pilot failure','pilot_classes':['IMM','VMC'],'threshold':round(th,2),'test_window_start':str(cut),'hourly_recall':round(tp/(tp+fn),4) if tp+fn else None,'hourly_precision':round(tp/(tp+fp),4) if tp+fp else None,'hourly_false_positive_rate':round(fp/(fp+tn),4) if fp+tn else None,'test_failures':int(len(testfail)),'test_failures_detected_ge_24h':int(testfail.detected_ge_24h.sum()),'test_failure_early_detection_rate':round(float(testfail.detected_ge_24h.mean()),4) if len(testfail) else None,'all_pilot_failures_backtested':int(len(bt)),'target_met':bool(len(testfail) and testfail.detected_ge_24h.mean()>=.70),'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
