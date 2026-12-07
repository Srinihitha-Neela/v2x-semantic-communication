"""Poster Step 4: Ego-relative, pairwise, and scene interaction features."""
import cv2, numpy as np, pandas as pd
import config as C

def iou(a,b):
    xx1=max(a[0],b[0]); yy1=max(a[1],b[1]); xx2=min(a[2],b[2]); yy2=min(a[3],b[3])
    inter=max(0,xx2-xx1)*max(0,yy2-yy1)
    den=max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
    return inter/den

def lane_overlap(r):
    w,h=int(r.frame_w),int(r.frame_h)
    poly=np.array([(int(a*w),int(b*h)) for a,b in C.EGO_LANE_TRAPEZOID],np.int32)
    mask=np.zeros((h,w),np.uint8); cv2.fillPoly(mask,[poly],1)
    x1,y1,x2,y2=map(int,[r.x1,r.y1,r.x2,r.y2])
    x1=max(0,x1);y1=max(0,y1);x2=min(w,x2);y2=min(h,y2)
    if x2<=x1 or y2<=y1:return 0.0
    return float(mask[y1:y2,x1:x2].mean())

def add_interactions(df):
    if df.empty:return df
    out=[]
    for fi,g in df.groupby("frame_idx"):
        g=g.copy(); W=float(g.frame_w.iloc[0]); H=float(g.frame_h.iloc[0]); diag=np.hypot(W,H)
        g["proxy_distance"]=np.clip(1.0-(g.bottom_y_s/H),0,1)+0.5*np.clip(1.0-(g.box_h_s/H),0,1)
        g["relative_closing_rate"]=g["scale_rate_h"].fillna(0)
        g["ego_lane_overlap"]=g.apply(lane_overlap,axis=1)
        n=len(g); nearest=[]; neigh=[]; crowd=[]; pair_iou=[]; relv=[]; close=[]; conv=[]
        xy=g[["cx_s","cy_s"]].to_numpy(); vv=g[["ego_vx","ego_vy"]].fillna(0).to_numpy()
        boxes=g[["x1","y1","x2","y2"]].to_numpy()
        for i in range(n):
            if n==1:
                nearest.append(1.0); neigh.append(0); crowd.append(0); pair_iou.append(0);relv.append(0);close.append(0);conv.append(0);continue
            d=np.linalg.norm(xy-xy[i],axis=1)/diag; d[i]=np.inf; j=int(np.argmin(d))
            rv=vv[j]-vv[i]; direction=xy[j]-xy[i]; distpx=max(np.linalg.norm(direction),1e-6)
            closing=-float(np.dot(rv,direction/distpx))/diag
            # converging if relative velocity points substantially toward the neighbour
            cos=float(np.dot(rv,direction)/(max(np.linalg.norm(rv),1e-6)*distpx))
            nearest.append(float(d[j])); neigh.append(int(np.sum(d<C.NEIGHBOUR_RADIUS_NORM)))
            crowd.append(float(np.sum(d<C.NEIGHBOUR_RADIUS_NORM)/(np.pi*C.NEIGHBOUR_RADIUS_NORM**2)))
            pair_iou.append(iou(boxes[i],boxes[j])); relv.append(float(np.linalg.norm(rv)/diag))
            close.append(closing); conv.append(int(cos>C.PAIR_CONVERGE_COS))
        g["nearest_neighbor_dist"]=nearest; g["neighbors_radius"]=neigh; g["crowding_density"]=crowd
        g["nearest_iou"]=pair_iou; g["nearest_relative_velocity"]=relv
        g["nearest_closing_rate"]=close; g["converging_trajectory"]=conv
        g["scene_object_count"]=n
        g["scene_vru_count"]=int(g.class_name.isin(["person","bicycle","motorcycle"]).sum())
        g["scene_max_expansion"]=g.scale_rate_h.max()
        g["scene_min_proxy_distance"]=g.proxy_distance.min()
        out.append(g)
    return pd.concat(out,ignore_index=True)
