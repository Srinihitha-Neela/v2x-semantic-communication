"""Poster Step 1: Traffic Video -> YOLO Object Detection."""
import json, logging
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
import config as C
from utils.video_io import iter_sampled_frames

LOG=logging.getLogger(__name__)
_MODEL=None

def get_model():
    global _MODEL
    if _MODEL is None: _MODEL=YOLO(C.YOLO_MODEL)
    return _MODEL

def detect_video(row, force=False):
    vid=str(row.video_id).zfill(5); out=C.CACHE_DIR/"detections"/f"{vid}.parquet"
    if out.exists() and not force: return out
    model=get_model(); records=[]
    iterator=iter_sampled_frames(row.video_path,row.window_start,row.window_end,C.PROCESS_FPS)
    for fi,t,frame in tqdm(iterator,desc=f"detect {vid}",leave=False):
        res=model.predict(frame,conf=C.YOLO_CONF,iou=C.YOLO_IOU,imgsz=C.YOLO_IMGSZ,
                          device=C.DEVICE,verbose=False)[0]
        if res.boxes is None: continue
        for b in res.boxes:
            cls=int(b.cls.item()); name=model.names[cls]
            if name not in C.KEEP_CLASSES: continue
            x1,y1,x2,y2=map(float,b.xyxy[0].cpu().tolist())
            records.append(dict(video_id=vid,frame_idx=fi,timestamp=t,class_name=name,
                                confidence=float(b.conf.item()),x1=x1,y1=y1,x2=x2,y2=y2,
                                frame_w=frame.shape[1],frame_h=frame.shape[0]))
    pd.DataFrame(records).to_parquet(out,index=False)
    return out
