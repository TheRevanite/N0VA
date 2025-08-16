import torch
import cv2
from core.config import YOLO_MODEL_NAME, CONFIDENCE_THRESHOLD, CLASSES_TO_DETECT

class ObjectDetector:
    """
    Handles loading the YOLOv5 model and performing object detection.
    """
    def __init__(self):
        self.model = self._load_model()
        print("LOADED: Pre-trained YOLOv5 model loaded successfully.")

    def _load_model(self):
        """Loads the YOLOv5 model from PyTorch Hub."""
        model = torch.hub.load('ultralytics/yolov5', YOLO_MODEL_NAME, pretrained=True)
        model.conf = CONFIDENCE_THRESHOLD
        model.classes = CLASSES_TO_DETECT
        return model

    def score_frame(self, frame):
        """
        Takes a single frame as input and scores it using the YOLOv5 model.
        
        Args:
            frame: The frame to be processed.
            
        Returns:
            A tuple containing the labels and coordinates of detected objects.
        """
        results = self.model([frame])
        labels, cord = results.xyxyn[0][:, -1], results.xyxyn[0][:, :-1]
        return labels, cord

    def plot_boxes(self, results, frame):
        """
        Takes the results and a frame, and plots the bounding boxes.
        
        Args:
            results: A tuple of labels and coordinates.
            frame: The frame to plot on.
            
        Returns:
            The frame with plotted bounding boxes and the count of detections.
        """
        labels, cord = results
        n = len(labels)
        x_shape, y_shape = frame.shape[1], frame.shape[0]

        for i in range(n):
            row = cord[i]
            if row[4] >= CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = int(row[0]*x_shape), int(row[1]*y_shape), int(row[2]*x_shape), int(row[3]*y_shape)
                bgr = (0, 255, 0) # Green box; change color based on preference.
                cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
                label = f"{self.model.names[int(labels[i])]}"
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2)
        
        return frame, n