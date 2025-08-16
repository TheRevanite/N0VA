import numpy as np
import cv2

class Visualizer:
    def __init__(self, frame_dimensions):
        self.frame_height, self.frame_width = frame_dimensions
        # Create a blank image for accumulating heatmap points
        self.heatmap = np.zeros((self.frame_height, self.frame_width), dtype=np.float32)
        self.alpha = 0.95  # Decay factor for the heatmap; modify for faster/slower decay

    def update_heatmap(self, centroids):
        """
        Updates the heatmap with new centroid locations and applies a decay effect.
        """
        # Decay the existing heatmap
        self.heatmap *= self.alpha

        # Add new points to the heatmap
        for centroid in centroids:
            # Add a small "heat" value around the centroid; this creates a circular heatmap effect
            cv2.circle(self.heatmap, tuple(centroid.astype(int)), radius=15, color=(1,), thickness=-1)

    def draw_heatmap(self, frame):
        """
        Draws the heatmap on top of the original frame.
        """

        norm_heatmap = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        colored_heatmap = cv2.applyColorMap(norm_heatmap, cv2.COLORMAP_JET)
        overlaid_frame = cv2.addWeighted(frame, 0.6, colored_heatmap, 0.4, 0)
        return overlaid_frame

    def draw_tracked_objects(self, frame, tracked_objects):
        """Draws IDs on tracked objects."""
        for (object_id, centroid) in tracked_objects.items():
            text = f"ID {object_id}"
            cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)
        return frame