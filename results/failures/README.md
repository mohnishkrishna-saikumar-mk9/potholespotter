# Failure analysis (Run A model, India test)

`scripts/find_failures.py` ran the Run A model (`best_A_india.pt`) on all 1,204 India test images at
confidence 0.35. A prediction counts as correct only if it has the same class and IoU ≥ 0.5 with a label.
It saved the 10 images with the most **misses** (`failure_01`–`10`) and the 10 with the most **false alarms**
(`failure_11`–`20`). Reasons were written by looking at each image; they are judgements, not measurements.

Colours in the images: **thick green = missed label**, thin green = found label, **thick red = false alarm**,
thin red = correct prediction.

Totals over the whole test set (from `summary.txt`):

| class | labels | found | missed | false alarms |
|---|---|---|---|---|
| longitudinal_crack | 225 | 59 | 166 | 35 |
| transverse_crack | 8 | 0 | 8 | 0 |
| alligator_crack | 322 | 170 | 152 | 73 |
| pothole | 524 | 142 | 382 | 57 |

## Grouped by reason

| reason | images | what happens |
|---|---|---|
| Box grouping / size disagreement | 7 (01, 03, 07, 08, 11, 13, 17) | Model sees the damage but draws one big box where labellers drew many small ones (or the other way round), so IoU < 0.5 counts it as both a miss *and* a false alarm |
| Low contrast (dust, haze, faded road) | 4 (02, 05, 09, 10) | Potholes on dusty or unpaved roads are almost the same colour as the surface |
| Look-alikes (lane markings, repair patches, stains) | 3 (14, 16, 19) | Dashed lane lines called cracks; dark patches and light sand patches called damage |
| Shadows | 2 (06, 18) | Pole shadows cross the road and hide faint cracks and small potholes |
| Class confusion | 2 (12, 20) | Groups of thin cracks called alligator; a pothole with cracked texture called alligator |
| Small / far damage | 1 (04) | Potholes near the horizon are only a few pixels tall |
| Motion blur | 1 (15) | Blurred frame; the predicted crack may be real but unlabelled |

Also noticed: in 4 images (11, 15, 19, 20) some "false alarms" look like real damage that nobody labelled, so
the true precision is probably a little higher than measured.

## What would help
1. **Box grouping** is the biggest group, and partly a labelling-style issue: the metric punishes the model for
   boxing a damaged area differently from the labeller. Consistent labelling rules would help both training and scoring.
2. More training images of **dusty/unpaved roads and shadows**, plus brightness/contrast augmentation.
3. Training at a **larger image size** (e.g. 960) for small, far potholes.
