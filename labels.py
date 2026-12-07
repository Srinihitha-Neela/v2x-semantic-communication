"""Poster Step 6: SSM rule labels + leakage-safe future-risk target."""
import numpy as np, pandas as pd
import config as C

def add_labels(df):
    if df.empty:return df
    x=df.copy()
    x["high_risk"]=x.risk_level.isin(["HIGH","CRITICAL"]).astype(int)
    x["future_risk"]=0
    horizon=int(round(C.FUTURE_HORIZON_SEC*C.PROCESS_FPS))
    # Label at t is 1 if the SAME tracked object becomes HIGH/CRITICAL in (t,t+H].
    for (vid,tid),g in x.groupby(["video_id","track_id"]):
        idx=g.sort_values("frame_idx").index.to_list()
        y=x.loc[idx,"high_risk"].to_numpy()
        future=np.zeros(len(y),dtype=int)
        for i in range(len(y)):
            future[i]=int(y[i+1:min(len(y),i+horizon+1)].max()) if i+1<len(y) else 0
        x.loc[idx,"future_risk"]=future
    return x

def save_risk_objects(df,path):
    cols=["video_id","frame_idx","timestamp","track_id","class_name","confidence",
          "x1","y1","x2","y2","priority_score","risk_level","ttc_image",
          "cx_s","cy_s","bottom_x_s","bottom_y_s","box_w_s","box_h_s","box_area_s",
          "vx","vy","speed","acceleration","heading","scale_rate_h","scale_rate_area",
          "lateral_offset_norm","in_ego_lane","track_age_sec","motion_consistency","jerk",
          "cam_vx","cam_vy","ego_vx","ego_vy","ego_speed","proxy_distance",
          "relative_closing_rate","ego_lane_overlap","nearest_neighbor_dist",
          "neighbors_radius","crowding_density","nearest_iou","nearest_relative_velocity",
          "nearest_closing_rate","converging_trajectory","scene_object_count","scene_vru_count",
          "scene_max_expansion","scene_min_proxy_distance","time_headway_proxy","pet_like_proxy",
          "ground_Z_m","ttc_ground","drac_like","high_risk","future_risk"]
    df[[c for c in cols if c in df]].to_parquet(path,index=False)
