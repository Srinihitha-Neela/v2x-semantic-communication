"""Poster Step 5: SSM-Based Risk Assessment in image space.

Formulas:
1) Image TTC proxy: TTC_h = h/(dh/dt), only dh/dt>0; otherwise infinity.
   Equivalent to 1/(d ln h/dt), assuming apparent height ~ inverse depth.
2) Optional pinhole ground distance: Z=f*Hcam/(y_bottom-y_horizon).
   TTC_Z = Z/(-dZ/dt) when dZ/dt<0.
3) DRAC-like proxy: a_req = closing_speed^2/(2*Z), when calibrated Z is valid.
4) Headway proxy: proxy_distance/max(closing_rate,eps).
5) PET-like crossing proxy: |t_i-t_j| to a linear-motion closest-intersection
   approximation; here represented by nearest distance / relative speed when
   trajectories are converging, otherwise infinity.
"""
import numpy as np, pandas as pd
import config as C

def _risk_level(ttc):
    if np.isfinite(ttc):
        if ttc<C.TTC_CRITICAL:return "CRITICAL"
        if ttc<C.TTC_HIGH:return "HIGH"
        if ttc<C.TTC_MEDIUM:return "MEDIUM"
    return "LOW"

def assess(df):
    if df.empty:return df
    x=df.copy()
    approach=x.height_rate.fillna(0)>0
    x["ttc_image"]=np.where(approach,x.box_h_s.clip(lower=1)/x.height_rate.clip(lower=1e-6),np.inf)
    x["ttc_image"]=np.where(np.isfinite(x.ttc_image),np.minimum(x.ttc_image,C.TTC_MAX_SEC),np.inf)
    x["ground_Z_m"]=np.nan; x["ground_closing_mps"]=np.nan; x["ttc_ground"]=np.inf; x["drac_like"]=np.nan
    if C.USE_GROUND_PLANE:
        yh=x.frame_h*C.HORIZON_Y_NORM
        den=x.bottom_y_s-yh
        valid=den>1
        x.loc[valid,"ground_Z_m"]=C.FOCAL_LENGTH_PX*C.CAMERA_HEIGHT_M/den[valid]
        for tid,g in x.groupby("track_id"):
            dz=g.ground_Z_m.diff()/g.timestamp.diff().replace(0,np.nan)
            x.loc[g.index,"ground_closing_mps"]=-dz
        good=x.ground_closing_mps>0
        x.loc[good,"ttc_ground"]=x.loc[good,"ground_Z_m"]/x.loc[good,"ground_closing_mps"]
        x.loc[good,"drac_like"]=x.loc[good,"ground_closing_mps"]**2/(2*x.loc[good,"ground_Z_m"].clip(lower=.1))
    closing=x.relative_closing_rate.clip(lower=0)
    x["time_headway_proxy"]=np.minimum(C.TIME_HEADWAY_MAX,x.proxy_distance/(closing+1e-6))
    x["pet_like_proxy"]=np.where(x.converging_trajectory.astype(bool),
        x.nearest_neighbor_dist/(x.nearest_relative_velocity+1e-6),np.inf)
    ttc_term=np.where(np.isfinite(x.ttc_image),np.clip(1-x.ttc_image/C.TTC_MAX_SEC,0,1),0)
    dist_term=np.clip(1-x.proxy_distance/1.5,0,1)
    lane_term=np.clip(0.6*x.in_ego_lane+0.4*x.ego_lane_overlap,0,1)
    exp_term=np.clip(x.scale_rate_h.fillna(0)/0.5,0,1)
    vru=x.class_name.isin(["person","bicycle","motorcycle"]).astype(float)
    w=C.PRIORITY_WEIGHTS
    x["priority_score"]=100*np.clip(w["ttc"]*ttc_term+w["distance"]*dist_term+
        w["lane"]*lane_term+w["expansion"]*exp_term+w["vru"]*vru,0,1)
    x["risk_level"]=x.ttc_image.map(_risk_level)
    return x

def video_summary(x, row):
    finite=x.loc[np.isfinite(x.ttc_image),"ttc_image"] if len(x) else pd.Series(dtype=float)
    return dict(video_id=str(row.video_id).zfill(5),target=int(row.target),
        time_of_event=float(row.time_of_event) if pd.notna(row.time_of_event) else np.nan,
        window_start=float(row.window_start),window_end=float(row.window_end),
        min_ttc=float(finite.min()) if len(finite) else C.TTC_MAX_SEC,
        max_priority=float(x.priority_score.max()) if len(x) else 0,
        time_high=float(x.loc[x.priority_score>=C.PRIORITY_HIGH_THRESHOLD,"frame_idx"].nunique()/C.PROCESS_FPS) if len(x) else 0,
        critical_frames=int((x.risk_level=="CRITICAL").sum()) if len(x) else 0)
