import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from score import score_machine

def test_unknown_machine_safe():
 r=score_machine('BAD-ID','2026-10-15T17:00:00+05:30'); assert r['status']=='INVALID_INPUT' and r['anomaly_score'] is None

def test_out_of_scope_safe():
 r=score_machine('P1-TURN-01','2026-10-15T17:00:00+05:30'); assert r['status']=='OUT_OF_SCOPE'

def test_valid_contract():
 r=score_machine('P2-VMC-02','2026-10-15T17:00:00+05:30')
 for k in ['machine_id','health_score','anomaly_score','risk','predicted_failure_window','main_signals','model_version','status','error']: assert k in r
 assert r['status']=='OK'
