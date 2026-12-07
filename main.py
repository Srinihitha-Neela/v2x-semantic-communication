"""Phase-2 pipeline orchestrator. Use --stage detect|track|features|ssm|labels|train|evaluate|visualize|all."""
import argparse, logging, random, json
import numpy as np, pandas as pd, torch
from tqdm import tqdm
import config as C
from data.dataset_loader import valid_selected
from modules.detector import detect_video
from modules.tracker import track_video
from modules.trajectory import trajectory_features
from modules.interaction import add_interactions
from modules.ssm import assess,video_summary
from modules.labels import add_labels,save_risk_objects
from utils.viz import annotate_video,histograms

def seed_all():
    random.seed(C.SEED);np.random.seed(C.SEED);torch.manual_seed(C.SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(C.SEED)

def setup():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s",
      handlers=[logging.FileHandler(C.OUTPUT_DIR/"pipeline.log"),logging.StreamHandler()])

def run_stage(stage,rows,force=False):
    if stage=="detect":
        for _,r in rows.iterrows():
            try:detect_video(r,force)
            except Exception:logging.exception("Detection failed %s",r.video_id)
    elif stage=="track":
        for _,r in rows.iterrows():
            try:track_video(r,force)
            except Exception:logging.exception("Tracking failed %s",r.video_id)
    elif stage=="features":
        parts=[]
        for _,r in rows.iterrows():
            try:
                p=trajectory_features(r,force);x=pd.read_parquet(p);x=add_interactions(x)
                if len(x):
                    x["target"]=int(r.target);x["time_of_event"]=r.time_of_event
                    x["window_start"]=r.window_start;x["window_end"]=r.window_end
                parts.append(x)
            except Exception:logging.exception("Feature stage failed %s",r.video_id)
        if parts:pd.concat(parts,ignore_index=True).to_csv(C.OUTPUT_DIR/"features_pre_ssm.csv",index=False)
    elif stage=="ssm":
        x=pd.read_csv(C.OUTPUT_DIR/"features_pre_ssm.csv",dtype={"video_id":str})
        x=assess(x);x.to_csv(C.OUTPUT_DIR/"features_ssm.csv",index=False)
        summaries=[]
        for _,r in rows.iterrows():
            g=x[x.video_id==str(r.video_id).zfill(5)]
            summaries.append(video_summary(g,r))
        pd.DataFrame(summaries).to_csv(C.OUTPUT_DIR/"video_ssm_summary.csv",index=False)
    elif stage=="labels":
        x=pd.read_csv(C.OUTPUT_DIR/"features_ssm.csv",dtype={"video_id":str})
        x=add_labels(x);x.to_csv(C.OUTPUT_DIR/"features.csv",index=False)
        x[["video_id","frame_idx","timestamp","track_id","risk_level","high_risk","future_risk"]].to_csv(
            C.OUTPUT_DIR/"risk_labels.csv",index=False)
        save_risk_objects(x,C.OUTPUT_DIR/"risk_objects.parquet")
    elif stage=="train":
        import train;train.run()
    elif stage=="evaluate":
        import evaluate;evaluate.run()
    elif stage=="visualize":
        x=pd.read_csv(C.OUTPUT_DIR/"features.csv",dtype={"video_id":str});histograms(x)
        chosen=pd.concat([rows[rows.target==1].head(C.DEMO_POS),rows[rows.target==0].head(C.DEMO_NEG)])
        for _,r in chosen.iterrows():
            vid=str(r.video_id).zfill(5);g=x[x.video_id==vid]
            if len(g):annotate_video(r,g,C.OUTPUT_DIR/f"demo_{vid}.mp4")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",default="all",choices=["detect","track","features","ssm","labels","train","evaluate","visualize","all"])
    ap.add_argument("--quick_test",action="store_true")
    ap.add_argument("--force",action="store_true")
    a=ap.parse_args();setup();seed_all();rows=valid_selected(a.quick_test)
    if rows.empty:raise RuntimeError("No valid videos. Check DATA_DIR in config.py.")
    stages=["detect","track","features","ssm","labels","train","evaluate","visualize"] if a.stage=="all" else [a.stage]
    for s in stages:
        logging.info("=== STAGE %s ===",s);run_stage(s,rows,a.force)

if __name__=="__main__":main()
