"""Train video-level and object future-risk models."""
import json, pandas as pd
import config as C
from modules.ml_risk import build_video_features,train_video_models,train_object_future_model,early_warning

def run():
    f=pd.read_csv(C.OUTPUT_DIR/"features.csv",dtype={"video_id":str})
    s=pd.read_csv(C.OUTPUT_DIR/"video_ssm_summary.csv",dtype={"video_id":str})
    vf=build_video_features(f,s);vf.to_csv(C.OUTPUT_DIR/"video_features.csv",index=False)
    results=train_video_models(vf)
    obj,pred=train_object_future_model(f);results.update(obj)
    results["early_warning"]=early_warning(pred,f)
    (C.OUTPUT_DIR/"object_predictions.csv").write_text(pred.to_csv(index=False),encoding="utf8")
    with open(C.OUTPUT_DIR/"metrics.json","w") as fp:json.dump(results,fp,indent=2,allow_nan=True)
    rows=[]
    for model,d in results.items():
        if isinstance(d,dict) and "test" in d: rows.append({"model":model,**d["test"]})
        elif model=="rule_baseline": rows.append({"model":model,**d})
        elif model=="object_future_rf": rows.append({"model":model,**d})
    pd.DataFrame(rows).to_csv(C.OUTPUT_DIR/"metrics.csv",index=False)
    return results

if __name__=="__main__":run()
