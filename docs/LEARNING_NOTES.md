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
