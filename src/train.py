from pathlib import Path
import glob, json, joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from features import FEATURES, build_hourly_features, label_windows
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'model'

def load_data():
    sensors=pd.concat([pd.read_csv(p) for p in glob.glob(str(DATA/'sensor_readings_*.csv.gz'))],ignore_index=True)
    machines=pd.read_csv(DATA/'machines.csv')
    failures=pd.read_csv(DATA/'failure_labels.csv')
    pilot=set(machines.loc[machines.machine_class.isin(['IMM','VMC']),'machine_id'])
    return sensors[sensors.machine_id.isin(pilot)], failures[failures.machine_id.isin(pilot)], machines

def train():
    sensors,failures,machines=load_data()
    feats=label_windows(build_hourly_features(sensors),failures)
    usable=feats.dropna(subset=FEATURES,how='all').copy()
    model=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',RobustScaler()),('clf',LogisticRegression(class_weight='balanced',max_iter=2000,random_state=42,C=.25))])
    model.fit(usable[FEATURES],usable.target)
    OUT.mkdir(exist_ok=True)
    joblib.dump({'pipeline':model,'features':FEATURES,'model_version':'pm-logreg-v1.0.0','pilot_classes':['IMM','VMC'],'trained_through':str(usable.timestamp.max())},OUT/'model.joblib')
    meta={'model_version':'pm-logreg-v1.0.0','algorithm':'class-weighted logistic regression','feature_window_hours':24,'prediction_horizon_hours':'24-72','rows':len(usable),'positive_rows':int(usable.target.sum()),'pilot_failures':len(failures)}
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
    return meta
if __name__=='__main__': print(json.dumps(train(),indent=2))
