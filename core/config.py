# --- Video Source ---
# Use 0 for webcam or provide a path to a video file
VIDEO_SOURCE = "./data/traffic.mp4" 

# --- YOLOv5 Model Configuration ---
# 'yolov5s' is small and fast. Use 'yolov5m' or 'yolov5l' if you have a powerful GPU.
YOLO_MODEL_NAME = 'yolov5s'

# --- Detection Settings ---
# Confidence threshold for a detection to be considered valid
CONFIDENCE_THRESHOLD = 0.45 
# Classes to detect from the COCO dataset.
# 0: person, 2: car, 3: motorcycle, 5: bus, 7: truck
CLASSES_TO_DETECT = [0, 2, 3, 5, 7]

# --- Heuristic Thresholds ---
# Number of detected objects to be considered "Congested". Change this threshold based on road conditions.
CONGESTION_COUNT_THRESHOLD = 20