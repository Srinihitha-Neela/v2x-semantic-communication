from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(r"C:\Users\DELL\Downloads\Nexar") # contains train.csv and train/{id}.mp4
CSV_PATH = DATA_DIR / "train.csv"
VIDEO_DIR = DATA_DIR / "train"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "cache"

SEED = 42
N_POS = 100
N_NEG = 100
QUICK_N_POS, QUICK_N_NEG = 10, 10

PROCESS_FPS = 10.0
PRE_EVENT_SEC = 6.0
POST_EVENT_SEC = 1.0
WINDOW_SEC = PRE_EVENT_SEC + POST_EVENT_SEC

YOLO_MODEL = "yolo11n.pt" 
YOLO_CONF = 0.25
YOLO_IOU = 0.50
YOLO_IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"
KEEP_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}

TRACK_BUFFER = 30
TRACK_THRESH = 0.25
MATCH_THRESH = 0.80
MAX_INTERP_GAP = 3
MIN_TRACK_LEN = 5

SMOOTH_ALPHA = 0.35
MOTION_HISTORY = 8
OPTICAL_FLOW_MAX_CORNERS = 300
OPTICAL_FLOW_QUALITY = 0.01
OPTICAL_FLOW_MIN_DISTANCE = 8
OPTICAL_FLOW_BG_MARGIN = 10

# normalized trapezoid points: bottom-left, top-left, top-right, bottom-right
EGO_LANE_TRAPEZOID = [(0.12, 0.98), (0.42, 0.55), (0.58, 0.55), (0.88, 0.98)]
NEIGHBOUR_RADIUS_NORM = 0.18
PAIR_CONVERGE_COS = 0.35

# Optional monocular ground-plane proxy. Disable if not calibrated.
USE_GROUND_PLANE = False
CAMERA_HEIGHT_M = 1.5
FOCAL_LENGTH_PX = 900.0
HORIZON_Y_NORM = 0.42

TTC_MAX_SEC = 10.0
TTC_CRITICAL = 1.5
TTC_HIGH = 3.0
TTC_MEDIUM = 5.0
TIME_HEADWAY_MAX = 10.0
PET_DISTANCE_NORM = 0.05

PRIORITY_WEIGHTS = {
    "ttc": 0.35,
    "distance": 0.20,
    "lane": 0.15,
    "expansion": 0.20,
    "vru": 0.10,
}
PRIORITY_HIGH_THRESHOLD = 60.0
RULE_TTC_THRESHOLD = 3.0

FUTURE_HORIZON_SEC = 2.0
ML_TEST_SIZE = 0.20
CV_FOLDS = 5
ML_THRESHOLD = 0.50
N_JOBS = -1

DEMO_POS = 10
DEMO_NEG = 10

for p in [OUTPUT_DIR, CACHE_DIR, CACHE_DIR/"detections", CACHE_DIR/"tracks", CACHE_DIR/"features"]:
    p.mkdir(parents=True, exist_ok=True)
