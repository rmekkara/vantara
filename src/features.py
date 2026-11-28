from __future__ import annotations
import numpy as np
import pandas as pd

SIGNALS = ["vibration_rms", "temperature", "spindle_load_pct"]
FEATURES = [
    "vibration_rms_last","vibration_rms_mean_24h","vibration_rms_std_24h","vibration_rms_slope_24h","vibration_rms_z_24h",
    "temperature_last","temperature_mean_24h","temperature_std_24h","temperature_slope_24h","temperature_z_24h",
    "spindle_load_pct_last","spindle_load_pct_mean_24h","spindle_load_pct_std_24h","spindle_load_pct_slope_24h","spindle_load_pct_z_24h",
    "running_ratio_24h","stale_ratio_24h","missing_ratio_24h"
]

def _slope(a):
    a=np.asarray(a,dtype=float)
    ok=np.isfinite(a)
    if ok.sum()<3: return np.nan
    x=np.arange(len(a))[ok]
    return float(np.polyfit(x,a[ok],1)[0])

def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
    d=df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce", utc=True)
    d=d.dropna(subset=["timestamp","machine_id"]).sort_values(["machine_id","timestamp"])
    d=d.drop_duplicates(["machine_id","timestamp"], keep="last")
    vu=d["vibration_unit"].astype(str).str.lower()
    d.loc[vu.isin(["in_s","ips","inch_s"]),"vibration_rms"] = pd.to_numeric(d.loc[vu.isin(["in_s","ips","inch_s"]),"vibration_rms"],errors="coerce")*25.4
    tu=d["temperature_unit"].astype(str).str.lower()
    fmask=tu.isin(["degf","f","fahrenheit"])
    vals=pd.to_numeric(d.loc[fmask,"temperature"],errors="coerce")
    d.loc[fmask,"temperature"]=(vals-32)*5/9
    for c in SIGNALS: d[c]=pd.to_numeric(d[c],errors="coerce")
    d.loc[~d.vibration_rms.between(0,100),"vibration_rms"] = np.nan
    d.loc[~d.temperature.between(-20,250),"temperature"] = np.nan
    d.loc[~d.spindle_load_pct.between(0,150),"spindle_load_pct"] = np.nan
    d["missing_any"] = d[SIGNALS].isna().any(axis=1).astype(int)
    d["stale"] = (d.groupby("machine_id")[SIGNALS].diff().abs().sum(axis=1).eq(0)).astype(int)
    d[SIGNALS] = d.groupby("machine_id",group_keys=False)[SIGNALS].apply(lambda x:x.interpolate(limit=2,limit_direction="both"))
    return d

def build_hourly_features(df: pd.DataFrame, window: int=24) -> pd.DataFrame:
    d=clean_sensor_data(df)
    rows=[]
    for mid,g in d.groupby("machine_id"):
        g=g.sort_values("timestamp").set_index("timestamp")
        out=pd.DataFrame(index=g.index)
        for c in SIGNALS:
            r=g[c].rolling(window,min_periods=max(6,window//4))
            out[f"{c}_last"] = g[c]
            out[f"{c}_mean_24h"] = r.mean()
            out[f"{c}_std_24h"] = r.std()
            out[f"{c}_slope_24h"] = r.apply(_slope,raw=True)
            out[f"{c}_z_24h"] = (g[c]-r.mean())/(r.std()+1e-6)
        out["running_ratio_24h"] = g["machine_state"].astype(str).str.upper().eq("RUNNING").rolling(window,min_periods=6).mean()
        out["stale_ratio_24h"] = g["stale"].rolling(window,min_periods=6).mean()
        out["missing_ratio_24h"] = g["missing_any"].rolling(window,min_periods=6).mean()
        out["machine_id"] = mid
        rows.append(out.reset_index())
    return pd.concat(rows,ignore_index=True)

def label_windows(features: pd.DataFrame, failures: pd.DataFrame, horizon_min=24, horizon_max=72):
    f=features.copy(); f["target"]=0
    failures=failures.copy(); failures["failure_time"] = pd.to_datetime(failures.failure_time,utc=True)
    for _,r in failures.iterrows():
        mask=(f.machine_id==r.machine_id)&(f.timestamp>=r.failure_time-pd.Timedelta(hours=horizon_max))&(f.timestamp<=r.failure_time-pd.Timedelta(hours=horizon_min))
        f.loc[mask,"target"]=1
    return f
