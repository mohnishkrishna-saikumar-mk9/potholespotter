# PotholeSpotter — Learning Notes

Plain-English notes, one section per phase, plus likely interview questions.

---

## Phase 0 — Setup: detection, YOLO, transfer learning

### 1. Classification vs object detection
- **Image classification** answers *"what is in this image?"* with one label for the whole image
  (e.g. "this road photo has a pothole: yes/no").
- **Object detection** answers *"what is in this image, and where?"*. It outputs a list of
  **bounding boxes**, and each box has a **class** (pothole, alligator crack…) and a **confidence** (0–1).
- We need detection because one road photo can have 3 potholes and 2 cracks. We want to count them,
  measure how big they are (box area → health score) and draw them for the user.

### 2. What YOLO is
- **YOLO = "You Only Look Once."** One neural network looks at the whole image **in one pass** and
  predicts all boxes at the same time. Older detectors first proposed regions, then classified each
  one, which is slower.
- Inside, YOLO has 3 parts:
  1. **Backbone** – a CNN that turns pixels into feature maps (edges → textures → shapes).
  2. **Neck** – mixes features from different scales, so it can find both small far-away cracks and
     big close potholes.
  3. **Head** – for positions on the feature map, predicts box coordinates + class scores.
- It predicts many overlapping boxes. **NMS (Non-Maximum Suppression)** keeps the most confident box
  and removes others that overlap it too much (high IoU).
- **Ultralytics** is the Python library we use. It is built on **PyTorch**. Sizes go n (nano) < s < m
  < l < x: bigger means more accurate but slower. We start with **nano** because the app runs on a laptop CPU.

### 3. Transfer learning (fine-tuning)
- Training a detector from zero needs millions of images and days of GPU time.
- Instead we start from weights **pretrained on COCO** (a dataset of 80 everyday objects). The backbone
  already knows general visual features like edges, corners and textures.
- We then **fine-tune** on road-damage images: the model keeps that general knowledge and learns our
  4 classes. This needs far less data and time (hours on a free Kaggle GPU).
- Analogy: someone who can already draw learns to draw cars faster than someone who has never held a pencil.

### 4. Project setup choices
- **`.gitignore`** keeps datasets, `runs/` and weights out of git. Repos must stay small, and the
  datasets have their own licences and hosting.
- **`src/config.py`** keeps the class IDs and thresholds in one place, so nothing gets out of sync.
- **Training on Kaggle, app on laptop**: training needs a GPU. Running a nano model on one image only
  needs a CPU.

### Interview questions
1. **Q: What's the difference between classification and object detection?**
   A: Classification gives one label per image. Detection gives a box, a class and a confidence for
   every object, so you know *where* things are and *how many* there are.
2. **Q: Why is YOLO called "You Only Look Once"?**
   A: It predicts all boxes and classes in one forward pass of the network. That makes it fast enough
   for real-time video.
3. **Q: What is NMS and why is it needed?**
   A: The model outputs many overlapping boxes for the same object. NMS keeps the highest-confidence
   box and removes others that overlap it above an IoU threshold.
4. **Q: What is transfer learning and why did you use it?**
   A: Starting from weights trained on a big dataset (COCO) and fine-tuning on my data. The model already
   knows general features, so it needs less data and GPU time and usually gets better accuracy.
5. **Q: Why YOLO nano instead of a bigger model?**
   A: The app runs on a CPU and must handle an image in under 1 s. Nano is the fastest. I can compare
   it with the small model if time allows, to see the accuracy-vs-speed trade-off.

---

## Phase 1 — Understand the data

### 1. YOLO label format
- Every image `x.jpg` has a text file `x.txt` with **one line per object**:
  `class_id  x_center  y_center  width  height`
- The 4 numbers are **normalised**, meaning they are fractions of the image size (0–1), not pixels. Example:
  `3 0.5 0.5 0.3 0.2` in a 640×480 image is a pothole centred at (320, 240), 192 px wide and 96 px tall.
  Because the numbers are fractions, the label stays correct when YOLO resizes the image to 640.
- **Empty `.txt` file = "no damage in this image".** These *background* images are useful: they teach the
  model *not* to fire on clean road, shadows or road markings.
- Images go in `.../images/`, labels in `.../labels/`. YOLO finds the label by swapping that folder name.
- Other formats exist. **Pascal VOC** uses one `.xml` per image with pixel corners (xmin, ymin, xmax, ymax).
  **COCO** uses one big `.json`. **Polygons** (`class x1 y1 x2 y2 ...`) trace the outline, which is used for
  segmentation. BharatPotHole had ~370 polygon lines; we turned each into the **smallest box around its
  points** (min/max of x and y).

### 2. Why we profiled first (what it caught)
- **Class IDs differ between datasets.** BharatPotHole calls pothole `0`, but our `0` is longitudinal crack.
  Without remapping, the model would learn "potholes are cracks", and nothing would crash to warn us.
- **RDD2022's test split has no labels.** All 9,035 test label files are empty, because the original
  competition kept them secret. Evaluating there would report "0 boxes found, 0 missed", which is
  meaningless. So we use the labelled `val/` as our **test set** and cut a new 10% validation set from
  `train/` with a fixed seed.
- **The country is in the file name** (`India_005776.jpg`), so the India-only experiment is possible.

### 3. Train / validation / test: three different jobs
- **Train**: the model learns from these.
- **Validation**: checked after every epoch to pick the best epoch and decide early stopping. Because we
  make choices based on it, it is slightly "used up".
- **Test**: touched **once at the end** to report the final number. It must never influence training.
- **Data leakage** means test images (or near-copies) end up in training. Scores then look great but lie.
  Example risk: BharatPotHole frames come from videos, and frame 21 and frame 22 look almost the same. We
  only *evaluate* on BharatPotHole, so it doesn't affect us, but if we ever trained on it we would have to
  split by video, not by frame.

### 4. Class imbalance
- RDD2022 boxes (train + val): longitudinal **47%**, transverse 22%, alligator 19%, **pothole only 12%**.
- The model sees four times more longitudinal cracks than potholes, so it gets more practice on them.
  Rare classes usually get **lower recall** (the model misses them more often).
- That's why we report **mAP per class**, not just the average: a good overall number can hide a weak
  pothole score. Possible fixes later: more pothole data (e.g. BharatPotHole), augmentation, or class
  weights. First we measure.

### 5. Domain shift
- RDD2022 USA images are **Google Street View**, Norway images are huge 4040×2035 photos, and India images
  are dusty roads. BharatPotHole is a **fisheye dashcam** with reflections and **water-filled** potholes.
- A model trained on one "look" can fail on another even if the object is the same. Run B (all countries)
  vs Run A (India only) and Run C (BharatPotHole) measure exactly this.

### Interview questions
1. **Q: What does a YOLO label line contain?**
   A: `class x_center y_center width height`, with the coordinates normalised to 0–1 by image width/height.
   One line per object, and an empty file means a background image.
2. **Q: How did you combine datasets with different class IDs?**
   A: I profiled each one first and found BharatPotHole used ID 0 for pothole, while 0 is a crack in my
   scheme. I wrote a converter that remaps 0 → 3, turns polygon labels into bounding boxes, and skips any
   unexpected class instead of guessing. It has unit tests that check exact output lines.
3. **Q: RDD2022 has a test split. Why didn't you use it?**
   A: Profiling showed all 9,035 test labels were empty, because the original competition never released
   them. Scoring there would be meaningless, so I used the labelled validation split as my test set and
   carved a new seeded validation set out of training.
4. **Q: Your dataset is imbalanced. How do you deal with it?**
   A: Potholes are only 12% of boxes. I report per-class mAP so the weak class can't hide behind the
   average. If pothole recall is low, I'd add pothole-rich data, use augmentation, or reweight, and then
   measure whether it actually helped.
5. **Q: What is data leakage, and where could it happen in your project?**
   A: When test data, or near-duplicates of it, gets into training, so the scores are inflated.
   Consecutive dashcam frames are near-duplicates, so splits must be made per video, not per frame. My
   splits are fixed-seed and disjoint, and a unit test checks that.
