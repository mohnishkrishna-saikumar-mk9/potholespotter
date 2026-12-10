"""Road health score (0-100) from detections. See SPEC 6.1.

Plan (built in Phase 4):
- damage = sum over detections of weight[class] * (box area / image area)
- score  = max(0, 100 - scale * damage)
- bands:   80-100 Good, 50-79 Fair, 0-49 Poor
- video:   average score over the processed frames
"""
