"""Rebuild evaluation plots/summaries from saved outputs."""
import json, pandas as pd
import config as C
from utils.viz import histograms

def run():
    f=pd.read_csv(C.OUTPUT_DIR/"features.csv",dtype={"video_id":str})
    histograms(f)
    m=json.load(open(C.OUTPUT_DIR/"metrics.json"))
    print(json.dumps(m,indent=2))
if __name__=="__main__":run()
