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

---

## Phase 2 — First model (Run B baseline)

All numbers here come from our own run: `results/B_all_yolo26n/results.csv` and `results.png`.

### 1. What "training" actually does
- The model makes predictions on a **batch** of images (we used 32). A **loss** number measures how wrong
  they are, and the optimiser nudges all 2.5 million weights a little to make that loss smaller.
- **Epoch** = one full pass over all 29,365 training images (about 918 batches of 32). We ran 50 epochs,
  about 4.5 minutes each on a T4 GPU, 3.769 hours in total.
- **Augmentation:** every epoch YOLO shows each image slightly changed (flipped, recoloured, scaled, or
  4 images stitched into one "mosaic"). The model never sees the exact same picture twice, so it has to learn
  the damage itself, not memorise pixels.
- **Warm-up:** for the first 3 epochs the learning rate starts small and ramps up. That's why validation
  mAP50 *dipped* from 0.262 (epoch 1) to 0.154 (epoch 3) before climbing. Big early steps shake the
  pretrained weights before they settle.

### 2. The three losses (lower = better)
| loss | what it punishes | ours: epoch 1 → 50 (train) |
|---|---|---|
| `box_loss` | boxes in the wrong place or wrong size | 2.171 → 1.662 |
| `cls_loss` | wrong class (e.g. calling a pothole a crack) | 4.119 → 1.498 |
| `l1_loss` | raw distance between predicted and true box corners | 0.0170 → 0.0135 |

The numbers have no unit; only the **trend** matters, and train vs validation.

### 3. Reading the curves, and overfitting
- **Train loss** = how well it fits images it learns from. **Val loss** = how well it does on images it never trains on.
- Healthy learning: both go down together. Our epochs 1–40: val box loss 2.133 → 1.774.
- **Overfitting**: train loss keeps falling but val loss stops falling or rises. The model is memorising the
  training set instead of learning general patterns. Ours shows the **first mild sign**: after epoch 40,
  train box loss fell 1.783 → 1.662, but val box loss bottomed at 1.770 (epoch 45) and ended at 1.780. Val
  mAP50 barely moved (0.570 → 0.579).
- The sudden drop in train loss at epoch 41 is **not** a bug. Ultralytics turns mosaic augmentation off for
  the last 10 epochs (`close_mosaic=10`), so training images suddenly get easier.
- **Early stopping** (`patience=10`) would stop training if val fitness didn't improve for 10 epochs. It never
  fired, because the score kept inching up. `best.pt` = the epoch with the best val score, not just the last one.

### 4. How detection is scored
- **IoU** (Intersection over Union) = overlap area ÷ combined area of the predicted and true box. 1 = perfect,
  0 = no overlap. A prediction counts as **correct** if the class matches and IoU ≥ 0.5.
- **Precision** = of the boxes the model drew, how many were real damage. "When it says pothole, is it right?"
  Our India pothole precision is 0.539, so about half of its pothole alarms are real.
- **Recall** = of the real damage, how much the model found. "Did it miss potholes?"
  Our India pothole recall is 0.409, so it finds about 4 in 10 potholes.
- **Confidence threshold** trades them off: a higher threshold means fewer, surer boxes (precision up,
  recall down). A lower threshold means more boxes (recall up, more false alarms).
- **AP** (average precision) = area under the precision–recall curve for one class, which summarises
  every threshold at once. **mAP50** = mean of AP over the 4 classes, at IoU 0.5.
  **mAP50-95** = the same averaged over strict IoU levels 0.5, 0.55 … 0.95, so boxes must also be *tight*.
  That's why it is always lower (ours: 0.370 vs 0.166 on India).

### 5. What Run B taught us (real numbers)
- India test mAP50 **0.370** vs all-country test **0.571**: the same model does much worse on Indian roads.
- Potholes are found least reliably (recall 0.409 India), which is bad for a pothole app, so this is the
  number to push up in Phase 3.
- The India transverse-crack score (0.050) comes from **only 8 examples**. That's too few to trust, so it shouldn't be quoted alone.
- CPU speed on the laptop: median 58.1 ms per image, fine for the app (target < 1 s).

### Interview questions
1. **Q: What is an epoch, and how did you choose 50?**
   A: One full pass over the training set. 50 is a common starting point for fine-tuning. I turned on early
   stopping (patience 10) as a safety net, and the curves show validation mAP flattening after about 40
   epochs, so 50 was enough. More epochs would mostly add overfitting risk.
2. **Q: How do you spot overfitting in your training curves?**
   A: Training loss keeps going down while validation loss stops improving or goes up. In my run, train box
   loss fell from 1.78 to 1.66 over the last 10 epochs, but validation box loss went from its low of 1.770 to
   1.780. That's an early sign. I keep `best.pt` (the best validation epoch) rather than the last one.
3. **Q: Explain precision and recall for a pothole detector. Which matters more?**
   A: Precision is how many alarms are real. Recall is how many real potholes are found. For road safety,
   missing a pothole is worse than a false alarm, so I care more about recall. My model's pothole recall on
   India is only 0.41, which is the main weakness I'm working on.
4. **Q: What is mAP50, and why also report mAP50-95?**
   A: mAP50 averages, over classes, the area under the precision–recall curve, counting a box as correct at
   IoU ≥ 0.5. mAP50-95 repeats that at stricter overlaps up to 0.95, so it also rewards tight boxes. For
   counting damage, mAP50 matters most. mAP50-95 shows how precise the box edges are.
5. **Q: Your overall India mAP is 0.37. Is that good?**
   A: It's a baseline, not a final result. The same model gets 0.57 on all countries, so Indian roads are
   harder for it. One class has only 8 test examples, which drags the average down. I report per-class
   numbers and compare against an India-only model (Run A) to see whether the data, not just the model, is
   the issue.

---

## Phase 3 — Experiments: does more data help, and does the model work elsewhere?

All numbers come from `results/experiments.md` (Run A, Run B, Run C).

### 1. What an experiment is (and why we changed only one thing)
- Run A and Run B use **exactly the same code, model, epochs, image size and seed**. Only the training data
  differs: India only (5,861 images) vs all countries (29,365 images).
- Both are scored on the **same India test set** (1,204 images). If two things changed at once, we couldn't
  tell which one caused the difference. This is called a **controlled experiment** (or an **ablation**).

### 2. What we found
| | A: India only | B: all countries |
|---|---|---|
| India test mAP50 | 0.373 | 0.370 |
| precision / recall | 0.342 / 0.425 | 0.416 / 0.343 |
| all-country test mAP50 | 0.138 | 0.571 |
- On Indian roads it is a **tie**: 5× more data from Japan, Norway, the US and others did not make the model better
  at India. But it did not make it worse either, and B works everywhere, so B is the model the app ships.
- A is "trigger-happy" (finds more, wrong more often); B is more careful (fewer false alarms, misses more).
  This is the **precision/recall trade-off** showing up between two models.

### 3. Why cracks are harder than potholes (and alligator is easiest)
- A **thin crack** is a long, 1–5 pixel wide line. After resizing to 640 px it can almost disappear, and a box
  around a diagonal crack is mostly road, so the "right" box is fuzzy and IoU is low.
- **Look-alikes**: tar seams, lane-marking edges, shadows of poles and wires are also thin dark lines → false alarms.
- **Alligator cracking** is a big, textured patch. It's easy to see and the box is clear, which is why it scored highest
  (0.589 B / 0.610 A on India).
- Potholes are compact blobs, but they **change look a lot**: dry vs water-filled, shallow vs deep, near vs far.
  Recall stays around 0.41–0.48.
- **Transverse cracks** have only 54 India training boxes and 8 test boxes. Too few to learn from or to score fairly.

### 4. Why domain matters (Run C)
- **Domain** = everything about how pictures were taken: camera, height, angle, country, weather, road type,
  who drew the boxes. A model learns the domain along with the damage.
- **Domain shift** = testing on a different domain. A trained on India-RDD2022 drops from 0.373 to 0.138 on
  other countries. Both models drop to **≤ 0.025 mAP50 on BharatPotHole**, a *different Indian dataset* filmed
  from a dashcam with small, far-away, often water-filled potholes.
- Lesson: **"trained on India" does not mean "works on any Indian road."** To deploy, you collect and label a few
  hundred images from *your own camera*, then fine-tune.

### 5. Overfitting in Run A
- With only 5,861 images, A's validation mAP50 peaked at **epoch 35 (0.390)**, and validation loss was lowest at
  epoch 40 then rose, while training loss kept falling. The model started memorising the training images.
- `best.pt` is saved from the best validation epoch, so the shipped weights are not the overfitted last epoch.
  Smaller datasets need early stopping, more augmentation, or fewer epochs.

### 6. Failure analysis
- The script `scripts/find_failures.py` runs the model on every India test image, compares each prediction to the
  labels (same class and IoU ≥ 0.5 = match), and saves 20 images: the 10 with the most **misses** and the 10
  with the most **false alarms**.
- Looking at real failures tells you *what to fix* (e.g. more night images, more far potholes), which a single
  mAP number cannot. The grouped table is in `results/failures/README.md`.
- What we saw: the biggest group (7 of 20) is **box grouping**. The model finds the damaged area but boxes it
  differently from the labeller (one big box vs many small ones), so with IoU ≥ 0.5 it counts as a miss *and* a false
  alarm. Next: low contrast on dusty roads (4), look-alikes such as lane markings and patches (3), shadows (2),
  crack-type confusion (2), small/far (1) and blur (1). Some "false alarms" are real damage nobody labelled.

### Interview questions
1. **Q: Did adding data from other countries help on Indian roads?**
   A: No, mAP50 0.373 (India only) vs 0.370 (all countries), basically equal. But the all-country model generalises
   far better (0.571 vs 0.138 on the all-country test), so I ship that one.
2. **Q: What is domain shift? Give an example from your project.**
   A: The test images come from a different setting than training. My models score ~0.37 on RDD2022 India, but
   ≤ 0.025 on BharatPotHole dashcam frames, where potholes are small, far and often full of water.
3. **Q: Why are thin cracks harder to detect than potholes?**
   A: They are a few pixels wide, so they nearly vanish after resizing. Their boxes are mostly road, so IoU is unstable.
   And shadows, tar seams and lane edges look the same. Potholes and alligator patches are compact and textured.
4. **Q: How did you know Run A was overfitting?**
   A: Training loss kept going down, but validation loss bottomed at epoch 40 and went up. Validation mAP50 peaked
   at epoch 35 (0.390) and ended at 0.370.
5. **Q: How would you make the model work on a new city's dashcam?**
   A: Collect a few hundred frames from that camera, label them, and fine-tune the existing model (transfer learning).
   Then evaluate on a held-out set from the same camera. Possibly also train at a larger image size for small, far potholes.

## Phase 4 + 5: from model file to app

### 1. Load once, predict many times
Loading `best.pt` takes seconds (it rebuilds the network and reads 2.5 M weights); one prediction on CPU
takes about 50 ms (our measurement: median 51.5 ms on the i7-1360P). So `load_model` is called once and the
model is reused. In Streamlit, `@st.cache_resource` does this, because Streamlit re-runs the whole script
on every click.

### 2. What the model returns
For each image, YOLO gives three parallel arrays: boxes `(x1, y1, x2, y2)` in pixels, class ids (0-3) and
confidences (0-1). `src/detector.py` turns them into a list of `Detection` objects, so the rest of the
code never touches Ultralytics. That is why the scoring/report/video tests run without the real model:
they build fake `Detection`s by hand.

### 3. The road health score (`src/scoring.py`)
`damage = Σ weight[class] × box_area / image_area`, `score = max(0, 100 − 100 × damage)`.
- Weights (pothole 3, alligator 2, other cracks 1) encode "worse for vehicles counts more".
- Dividing by image area makes the score independent of the photo's resolution.
- The scale 100 means one pothole covering 10% of the frame costs 30 points.
- Limits (say these in an interview): overlapping boxes are counted twice; a pothole close to the camera
  looks bigger than one far away; a missed pothole (recall 0.409 on India) makes a road look healthier
  than it is. It's an indicator, not a measurement.

### 4. Video: every Nth frame
A 30 fps, 60 s video has 1,800 frames. At ~50 ms each that is ~90 s of model time; checking every 5th frame
cuts it to ~18 s. Consecutive frames are almost identical, so little is lost. On skipped frames we redraw
the last boxes so the output video doesn't flicker. Output is WebM (VP8) because browsers play it, and the
OpenCV pip wheel on Windows can't write H.264 without an extra DLL.

### 5. A real finding while testing
The trained model found 2 cracks (0.83, 0.73) on a US sample photo, but **nothing, even at confidence
0.05**, on the 5 BharatPotHole sample frames. That is a hint of **domain shift**: BharatPotHole dashcam
frames look different (camera height, angle, lighting, compression) from the RDD2022 photos it was trained
on. Run C in Phase 3 measures this properly on the whole BharatPotHole test set.

### Interview questions
1. **Why cache the model in Streamlit?** Streamlit re-runs the script on every interaction; without
   `st.cache_resource` the model would reload (seconds) on every slider move.
2. **How is your health score computed, and what are its weaknesses?** Weighted fraction of the image
   covered by damage boxes, scaled to 0-100. Weaknesses: perspective (near damage looks bigger), overlapping
   boxes double-count, and it inherits the detector's misses.
3. **Why process every 5th frame?** Speed on CPU (5× fewer model calls). Neighbouring frames are nearly
   identical, so detection quality barely drops. It's a slider so the user can trade speed for coverage.
4. **How do you test code that depends on a 5 MB model?** Separate model calls from logic. Tests build fake
   `Detection` objects, and the video test replaces `detect` with a fake function (pytest `monkeypatch`).
5. **Your model found nothing on BharatPotHole samples. Why might that be?** Domain shift: different
   cameras, angles and image quality from the training data. Fix by fine-tuning on some target-domain
   images, or with stronger augmentation. Measure it first (Run C).

### Phase 5 test on real videos: what it taught us
- The app pipeline works, but on the 3 `pothole-videos` clips the detector found almost nothing at confidence 0.35
  (1 box in 41 frames of a road covered in potholes, score 99.8 "Good"). At 0.15 it found 30 pothole boxes.
- **Lesson 1, domain shift again:** high or side camera angles, low resolution and water-filled holes look nothing
  like the RDD2022 training photos.
- **Lesson 2, a score built on detections inherits every miss:** a missed pothole costs 0 points, so the score is
  optimistic on unfamiliar roads. Always say this when you show the score.
- **Interview Q:** "Your app says a terrible road is 'Good'. Why?" **A:** The detector missed the potholes
  (domain shift: different camera angle and water-filled holes), and the score only counts what is detected.
  Fix: fine-tune on footage from the target camera, and show a warning when very few frames have detections.


---

## Phase 8 — Fixing the failures: data leakage and forgetting (in progress)

All numbers come from `results/experiments.md` (Run B, C, D, D2 and D3 sections) and
`results/D2_videosplit_bharat/metrics/`. Runs E, F1 and F2 have their own section at the end of this file.

| run | what it tries | status |
|---|---|---|
| D | fine-tune Run B on BharatPotHole + India images | done |
| D2 | same, but BharatPotHole re-split by video | done |
| D3 | D2, but replay images from all countries | done |
| E | D2 at a larger image size (960) | done |
| F1 | D2 + wet-pothole images | done |
| F2 | Run E + stronger augmentation | done |

### 1. Fine-tuning a second time
- Run C showed that Run B almost completely fails on BharatPotHole (mAP50 0.0248). The planned fix is to show
  the model some of that data.
- We don't start again from COCO. We start from **Run B's own weights**, which already know road damage, and
  train a bit more on the new images.
- The learning rate is **10× lower** than in Run B (0.001 vs 0.01). Big steps would overwrite what the model
  already knows; small steps adjust it.
- We set `optimizer=SGD` ourselves, because with `optimizer=auto` Ultralytics ignores the learning rate we give it.

### 2. Data leakage: the test was not really unseen
- In Phase 1 we warned that neighbouring video frames look almost the same, so splits must be made **by video**.
  Before training on BharatPotHole we checked its official splits, and they break this rule:
  **89 of the 93 test videos also have frames in train**.
- **Why it matters:** train on frame 21, test on frame 22, and the model can score well by remembering that
  piece of road. The score goes up, but the model is no better on a new road. Nothing crashes to warn you.
- **How we found it:** the video's name is inside each file name (`<video>_frame_00021...`). `video_id()` in
  `scripts/kaggle_finetune.py` cuts it out, and `leakage_report()` counts the videos that two splits share.
- Run C is **not** affected. Runs A and B never trained on BharatPotHole, so they had nothing to remember.

We fixed it in two ways:

| | Run D: remove the leaking frames | Run D2: split again by video |
|---|---|---|
| how | drop train/valid frames whose video is in test | pool all 7,074 frames, give each video to one split |
| BharatPotHole training frames | 395 (4,672 of 5,067 dropped) | 5,161 |
| videos shared between test and train | 0 | 0 |
| test set | the official one (662 images) | a new one (1,142 images, 25 videos) |
| BharatPotHole mAP50, Run B → this run | 0.0248 → 0.068 | 0.028 → **0.206** |

- D was honest but had very little left to learn from. D2 is just as clean and keeps every frame.
- **Don't compare 0.068 with 0.206 directly.** They come from different test sets. That is why we measured Run B
  again on D2's new test: 0.028 → 0.206 on the same images is the fair before/after, about 7× higher.
- 0.206 is a real gain but still weak. Recall is 0.252, so the model finds about 1 in 4 potholes.
- **A limit to admit:** we group by video name. If two different videos show the same road, our check can't see it.

### 3. Catastrophic forgetting: learning the new, losing the old
- A network keeps everything it knows in the same weights. Training on new data changes those weights, and
  nothing in the loss protects old skills that the new data doesn't show. Losing them is called
  **catastrophic forgetting**.
- The usual defence is **replay** (also called rehearsal): mix some old data into the new training set as a
  reminder. D2 used 5,161 BharatPotHole frames + 5,161 RDD2022 **India** images.
- You only see forgetting if you **test on the old data too**. D2 on three tests:

| test (mAP50) | Run B (before) | Run D2 (after) | what happened |
|---|---|---|---|
| BharatPotHole, new video split | 0.028 | **0.206** | learned the new domain |
| RDD2022 India | 0.370 | 0.365 | almost nothing lost |
| RDD2022 all countries | **0.571** | 0.467 | **forgot a lot** |

- On the all-country test every class dropped. Transverse cracks fell most (0.580 → 0.440), then potholes
  (0.466 → 0.341).
- **Our explanation:** every replay image was Indian, so the model was reminded of India and of nothing else.
  Run D3 tested this by changing one thing: the same number of replay images, but from all countries.
- If we had stopped after the India test, we would have written "almost no forgetting" and been wrong.

**What Run D3 showed (mAP50):**

| test | Run B | Run D2 (India replay) | Run D3 (all-country replay) |
|---|---|---|---|
| BharatPotHole, new video split | 0.028 | **0.206** | 0.185 |
| RDD2022 India | **0.370** | 0.365 | 0.332 |
| RDD2022 all countries | **0.571** | 0.467 | 0.532 |

- **The explanation held up.** With replay from all countries, the all-country score came back from 0.467 to
  0.532. It is still below Run B, so forgetting was reduced, not removed.
- **It was a trade-off, not a free fix.** Both Indian tests got worse than D2. The number of replay images stayed
  at 5,161, and India is only 20% of the all-country pool, so D3 saw far fewer Indian reminders.
- **A limit to admit:** each run used one seed, so small gaps between runs could partly be luck.
- **Decision:** no run wins everywhere. D2 is the India specialist, Run B is the generalist, and D3 sits in
  between. We ship D2 as `models/best.pt`, because the project targets Indian roads, and keep Run B beside it.

### 4. What the validation set is really choosing
- `best.pt` is the epoch with the best **validation** score, so the validation images decide what "best" means.
- In Run D, 641 of the 710 validation images were RDD2022 India. The "best epoch" was picked mostly on India
  performance, although the goal was BharatPotHole.
- D2 balanced it: 771 BharatPotHole + 641 India images.
- D2's validation set still has no RDD2022 images from other countries, so training gave no warning about the
  all-country drop. Only the extra test showed it.

### 5. Reusing the test set is a small leak too
- A test set is only fully honest while it influences nothing. We planned D3 *because of* a test result, so our
  test sets are no longer completely untouched.
- Each decision made from a test score makes later scores on that test a little too optimistic.
- That is why settings such as the best epoch and the confidence threshold are chosen on **validation** images.
- A brand-new set, such as our own road video with labels, would be the cleanest final check.

### Interview questions
1. **Q: Tell me about a time you found a problem in your data.**
   A: I wanted to fine-tune on BharatPotHole, which is made of dashcam video frames. Before training I counted
   videos shared between its official splits, and 89 of the 93 test videos were also in train. A score on that
   split would mostly measure memory. I pooled all 7,074 frames, split them again by video, checked that the
   overlap was 0, and measured my old model on the new test so the comparison stayed fair.
2. **Q: Why not just remove the leaking frames?**
   A: I tried that first, in Run D. It dropped 4,672 of 5,067 training frames and left 395, and mAP50 only
   reached 0.068. Splitting by video removes the leak without throwing data away: 5,161 training frames. The
   cost is a new test set, so I had to re-measure the baseline on it: 0.028 before, 0.206 after.
3. **Q: What is catastrophic forgetting, and did you see it?**
   A: It is when training on new data overwrites what a model knew. Yes: after fine-tuning, my model improved
   on BharatPotHole (0.028 to 0.206) and held on India (0.370 to 0.365), but fell from 0.571 to 0.467 on the
   all-country test. I had mixed in old images as replay, but only Indian ones. Replay from all countries brought
   it back to 0.532, but both Indian scores dropped, so with a fixed number of replay images it is a trade-off.
4. **Q: Which model would you deploy, Run B or D2?**
   A: It depends on where it runs. For Indian dashcams, D2: it is much better on BharatPotHole and about equal
   on RDD2022 India. For mixed countries, Run B. I ship D2 as the default because the project
   targets Indian roads, and keep Run B in the repo. Neither is ready for safety use, since D2 still finds only about 1 in 4 BharatPotHole potholes.
5. **Q: How would you catch leakage and forgetting automatically in an MLOps pipeline?**
   A: Two gates. Before training, count the groups (here, videos) shared between splits and stop if it isn't 0.
   Before replacing a model, test the new one on every domain the old one handled and block it if any score
   drops more than an agreed limit. My script already writes the overlap to `leakage.json` each run; the
   automatic stop and the release gate are things I would add.

## Phase 8 (continued) — picking a threshold without cheating, and the "uncertain" warning

### 1. What the confidence threshold does
The model gives every box a confidence from 0 to 1, and we ignore boxes below the threshold.
- **Higher threshold:** fewer false alarms (precision up), more missed damage (recall down).
- **Lower threshold:** more damage found (recall up), more false alarms (precision down).

### 2. Why F1
`F1 = 2 x precision x recall / (precision + recall)`. It is only high when **both** are high. Example: precision 0.9
and recall 0.1 gives F1 0.18, even though their plain average is 0.5. We compute F1 at 1,000 thresholds, average the
4 classes, smooth the curve (a single jagged point can be luck) and take the top of the hill.

For Run B the top is at **0.243** (F1 0.57), and for the shipped Run D2 at **0.227** (F1 0.34). The old 0.35 was a guess,
and it was too strict. Each model needs its own threshold, because two models can be differently "sure" of the same box.

### 3. Why not on the test set
The test set answers one question: how good is the model on images that influenced **nothing**? If we choose the
threshold on it, the test images have influenced a setting, and the score is too good to be true. That is a form of
data leakage. Validation images exist for exactly these choices: best epoch, threshold, image size.

### 4. The "uncertain" warning (`src/scoring.py`)
A missed pothole costs 0 points, so a bad road can score "Good". Boxes between 0.15 and the threshold are a hint that
this is happening. We don't count them in the score (many are false alarms), but we warn when there are many:
3 or more in a photo, or in at least a quarter of a video's checked frames. The model still runs only once: we ask for
boxes down to 0.15 and split them in Python.

The limits 0.15, 3 and a quarter are judgement calls, not measured. And the warning can't help when the model sees
nothing at all, not even weakly.

### Interview questions
1. **How did you choose the confidence threshold?** The peak of the mean F1 curve on the validation set: 0.227 for the
   shipped model (Run D2). The default 0.35 had never been tuned.
2. **Why not tune it on the test set?** Then the test score is no longer an honest estimate for new images, because the
   test images helped choose a setting.
3. **Is F1 always the right rule?** No. It treats a miss and a false alarm as equally bad. For road safety a miss may
   be worse, so you could choose F2 (recall counts more) or require a minimum recall.
4. **Does changing the threshold change mAP?** No. mAP is the area under the precision-recall curve, which already
   covers all thresholds. The threshold changes what the user sees: boxes, counts and the health score.
5. **Why warn instead of lowering the threshold to 0.15?** At 0.15 more false alarms would lower the score of good
   roads. The warning keeps the score at the best trade-off and still tells the user the model is unsure.

## Phase 8 (continued) — Runs E, F1 and F2: three ideas that did not beat D2

All numbers come from `results/experiments.md`.

| run | one change | BharatPotHole (test mAP50) | all countries (test mAP50) | validation mAP50 |
|---|---|---|---|---|
| D2 | (starting point) | 0.206 | 0.467 | 0.325 |
| E | image size 640 → 960 | 0.222 | 0.443 | 0.313 |
| F1 | + 2,929 wet-pothole images | 0.222 | 0.321 | 0.330 |
| F2 | E + stronger augmentation | 0.181 | 0.423 | 0.308 |

### 1. Image size: enlarging adds pixels, not detail
A bigger input helps small objects when the original photo has more detail than the model was shown. BharatPotHole images
are 640×640 to begin with, so 960 only stretches them. The price is real: 960 has 2.25 times as many pixels and took
about 1.7 to 2 times as long on the laptop.

### 2. More data can hurt: missing labels
The wet-pothole images only have pothole boxes. If a crack is visible but not labelled, the model is told "nothing here",
so it can unlearn cracks. That would explain why alligator cracks fell from 0.609 to 0.285 on all countries. We did not
test this explanation.

### 3. Augmentation is not free
Augmentation changes training images at random (brightness, colour, rotation, zoom) so the model sees more variety. Too
much, or the wrong kind, makes training images less like the real ones. We changed four settings at once and got worse
scores, so we know the package hurt but not which part.

### 4. Averages can fool you
Run E's India average rose from 0.365 to 0.385. All of that came from transverse cracks, which have 8 test boxes. The
other three classes went down. Always look at the per-class table and the number of boxes behind it.

### 5. Choosing the winner
We picked D2: level with the best on validation, least forgetting of the four, and half of E's CPU time. We also made a
mistake on the way: we built F2 on E after comparing only E and F1, without putting D2's validation score beside them.

### Interview questions
1. **Q: You tried three improvements and none worked. What did you learn?**
   A: The big gain came from clean data of the right kind: BharatPotHole split by video took mAP50 from 0.028 to 0.206.
   Bigger images, extra wet potholes and more augmentation moved it by about 0.02 either way, which one seed can't prove.
2. **Q: Why did you not ship Run E, which has the highest test scores on Indian roads?**
   A: Its gains were small, its validation score was lower than D2's, its India gain came from a class with 8 boxes, and
   it takes about twice as long on a CPU.
3. **Q: How can adding training data make a model worse?**
   A: If the new images have objects that are not labelled, the model learns to ignore them. New data also shifts the
   balance away from the old data, so the model forgets more.
4. **Q: Why change only one thing per run?**
   A: So a change in score has one possible cause. F2 changed four augmentation values together, so I can't say which one
   hurt. That is a weakness of that run.
5. **Q: What would you do next?**
   A: Repeat D2 with other seeds to measure the noise, and label a small set of our own Indian road video as a fresh test.
   After that, look for more dashcam data with all four classes labelled.
