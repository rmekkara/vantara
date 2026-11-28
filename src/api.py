from fastapi import FastAPI
from pydantic import BaseModel
from score import score_machine
app=FastAPI(title='Vantara Predictive ML Scorer',version='1.0.0')
class ScoreRequest(BaseModel): machine_id:str; as_of_time:str
@app.get('/health')
def health(): return {'status':'ok','component':'r2-ml-scorer','model_version':'pm-logreg-v1.0.0'}
@app.post('/score')
def score(req:ScoreRequest): return score_machine(req.machine_id,req.as_of_time)
