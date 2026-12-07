"""Poster Step 3: Trajectory Features, including optical-flow ego-motion cue."""
import cv2, numpy as np, pandas as pd
import config as C
from utils.video_io import iter_sampled_frames

def _inside_poly(x,y,w,h):
    poly=np.array([(int(a*w),int(b*h)) for a,b in C.EGO_LANE_TRAPEZOID],np.int32)
    return cv2.pointPolygonTest(poly,(float(x),float(y)),False)>=0

def estimate_camera_motion(row, tracks):
    """Median sparse LK optical flow approximates global image/camera motion (px/s).
    Points inside current object boxes are rejected to emphasize background."""
    result={}; prev_gray=None; prev_pts=None; prev_t=None
    byf={k:g for k,g in tracks.groupby("frame_idx")}
    for fi,t,frame in iter_sampled_frames(row.video_path,row.window_start,row.window_end,C.PROCESS_FPS):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and prev_pts is not None and len(prev_pts)>=5:
            nxt,st,_=cv2.calcOpticalFlowPyrLK(prev_gray,gray,prev_pts,None)
            good=(st.reshape(-1)==1)
            p0=prev_pts.reshape(-1,2)[good]; p1=nxt.reshape(-1,2)[good]
            dt=max(t-prev_t,1e-3)
            flow=(p1-p0)/dt
            if len(flow): result[fi]=(float(np.median(flow[:,0])),float(np.median(flow[:,1])))
        mask=np.full(gray.shape,255,np.uint8)
        if fi in byf:
            for _,r in byf[fi].iterrows():
                m=C.OPTICAL_FLOW_BG_MARGIN
                cv2.rectangle(mask,(max(0,int(r.x1)-m),max(0,int(r.y1)-m)),
                              (min(gray.shape[1]-1,int(r.x2)+m),min(gray.shape[0]-1,int(r.y2)+m)),0,-1)
        prev_pts=cv2.goodFeaturesToTrack(gray,maxCorners=C.OPTICAL_FLOW_MAX_CORNERS,
              qualityLevel=C.OPTICAL_FLOW_QUALITY,minDistance=C.OPTICAL_FLOW_MIN_DISTANCE,mask=mask)
        prev_gray=gray; prev_t=t
    return result

def trajectory_features(row, force=False):
    vid=str(row.video_id).zfill(5); out=C.CACHE_DIR/"features"/f"{vid}_traj.parquet"
    if out.exists() and not force:return out
    tr=pd.read_parquet(C.CACHE_DIR/"tracks"/f"{vid}.parquet")
    if tr.empty: tr.to_parquet(out,index=False); return out
    cam=estimate_camera_motion(row,tr); allg=[]
    for tid,g in tr.groupby("track_id"):
        g=g.sort_values("frame_idx").copy()
        g["cx"]=(g.x1+g.x2)/2; g["cy"]=(g.y1+g.y2)/2
        g["box_w"]=g.x2-g.x1; g["box_h"]=g.y2-g.y1; g["box_area"]=g.box_w*g.box_h
        g["bottom_x"]=g.cx; g["bottom_y"]=g.y2
        for c in ["cx","cy","box_w","box_h","box_area","bottom_x","bottom_y"]:
            g[c+"_s"]=g[c].ewm(alpha=C.SMOOTH_ALPHA,adjust=False).mean()
        dt=g.timestamp.diff().replace(0,np.nan)
        g["vx"]=g.cx_s.diff()/dt; g["vy"]=g.cy_s.diff()/dt
        g["speed"]=np.hypot(g.vx,g.vy)
        g["acceleration"]=g.speed.diff()/dt
        g["heading"]=np.arctan2(g.vy,g.vx)
        g["height_rate"]=g.box_h_s.diff()/dt
        g["area_rate"]=g.box_area_s.diff()/dt
        g["scale_rate_h"]=g.height_rate/g.box_h_s.clip(lower=1)
        g["scale_rate_area"]=g.area_rate/g.box_area_s.clip(lower=1)
        g["lateral_offset_norm"]=(g.bottom_x_s-g.frame_w/2)/g.frame_w
        g["in_ego_lane"]=[int(_inside_poly(x,y,w,h)) for x,y,w,h in zip(g.bottom_x_s,g.bottom_y_s,g.frame_w,g.frame_h)]
        g["track_age_sec"]=(g.timestamp-g.timestamp.iloc[0]).clip(lower=0)
        # motion consistency: 1 - normalized std of recent heading changes
        dh=np.unwrap(g.heading.fillna(0).to_numpy())
        consistency=[]
        for i in range(len(g)):
            q=np.diff(dh[max(0,i-C.MOTION_HISTORY+1):i+1])
            consistency.append(float(np.exp(-np.std(q))) if len(q)>1 else 1.0)
        g["motion_consistency"]=consistency
        g["jerk"]=g.acceleration.diff()/dt
        g["cam_vx"]=[cam.get(int(f),(0,0))[0] for f in g.frame_idx]
        g["cam_vy"]=[cam.get(int(f),(0,0))[1] for f in g.frame_idx]
        g["ego_vx"]=g.vx-g.cam_vx; g["ego_vy"]=g.vy-g.cam_vy
        g["ego_speed"]=np.hypot(g.ego_vx,g.ego_vy)
        allg.append(g)
    x=pd.concat(allg,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    x.to_parquet(out,index=False); return out
