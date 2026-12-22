"""Project-wide settings in one place: class names, colours, thresholds.

Every other module imports from here, so changing a value here changes it everywhere.
"""

# Class IDs are FIXED (SPEC Section 2). Every dataset is converted to these IDs.
# The model only outputs numbers 0-3; this dict turns them back into words.
CLASS_NAMES: dict[int, str] = {
    0: "longitudinal_crack",  # RDD2022 D00
    1: "transverse_crack",    # RDD2022 D10
    2: "alligator_crack",     # RDD2022 D20
    3: "pothole",             # RDD2022 D40
}

# Box colours for drawing. OpenCV uses BGR order, not RGB.
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 200, 0),   # light blue
    1: (255, 0, 200),   # purple
    2: (0, 165, 255),   # orange
    3: (0, 0, 255),     # red - potholes are the most serious
}

# Weights for the road health score (SPEC 6.1): worse damage counts more.
DAMAGE_WEIGHTS: dict[int, float] = {0: 1.0, 1: 1.0, 2: 2.0, 3: 3.0}

# Detections below this confidence are ignored (change it per run with --conf).
# 0.227 is where F1 peaks for models/best.pt (Run D2) on its 1,412 VALIDATION images, never the test set:
# see results/D2_videosplit_bharat/BoxF1_curve.png. It belongs to that model: after shipping other weights, pick
# it again with scripts/pick_threshold.py. For models/run_b_all_countries.pt use --conf 0.243.
DEFAULT_CONFIDENCE = 0.227

# "Uncertain" warning (SPEC Phase 8). Boxes from this confidence up to the threshold are too weak to count in
# the score, but many of them mean the model may be missing damage, so a "Good" should not be trusted blindly.
UNCERTAIN_CONFIDENCE = 0.15
# What "many" means. Chosen by judgement, not measured: one weak box is normal noise, three in one photo is a
# pattern. A video has many frames, so there we ask for weak boxes in at least a quarter of the checked frames.
UNCERTAIN_MIN_BOXES = 3
UNCERTAIN_MIN_FRAME_SHARE = 0.25

# For video, run the model on every Nth frame only - 5x less work on CPU.
DEFAULT_FRAME_STEP = 5

# Videos longer than this are rejected so the CPU app stays responsive.
MAX_VIDEO_SECONDS = 60

# Where the app looks for trained weights (downloaded from Kaggle in Phase 2).
MODEL_PATH = "models/best.pt"

# Road health score (SPEC 6.1): score = 100 - DAMAGE_SCALE * damage.
# 100 means one pothole covering 10% of the frame (damage 3 x 0.10 = 0.3) costs 30 points,
# and potholes covering a third of the frame (damage 1.0) bring the score to 0.
DAMAGE_SCALE = 100.0

# Score bands: (lowest score in band, label, colour)
SCORE_BANDS = [(80, "Good", "green"), (50, "Fair", "orange"), (0, "Poor", "red")]

