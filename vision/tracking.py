from collections import OrderedDict
import numpy as np

class CentroidTracker:
    def __init__(self, max_disappeared=50):
        """
        Initializes the object tracker with parameters for tracking and managing object IDs and their disappearance status.

        Args:
            max_disappeared (int, optional): The maximum number of consecutive frames an object can be marked as "disappeared" before it is deregistered. Defaults to 50.

        Attributes:
            next_object_ID (int): Unique ID for the next object to be registered.
            objects (OrderedDict): Maps object IDs to their centroids.
            disappeared (OrderedDict): Maps object IDs to the number of consecutive frames they have been marked as "disappeared".
            max_disappeared (int): Maximum allowed consecutive disappeared frames before deregistration.
        """
        self.next_object_ID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        # When registering an object, we use the next available object ID to store the centroid
        self.objects[self.next_object_ID] = centroid
        self.disappeared[self.next_object_ID] = 0
        self.next_object_ID += 1

    def deregister(self, object_id):
        # To deregister an object ID we delete the object ID from both of our respective dictionaries
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        """
        Updates the tracked objects using the provided list of bounding box rectangles.
        Registers new objects, updates existing ones, and manages disappeared objects based on centroid distances.
        Args:
            rects (list of tuples): List of bounding box rectangles in the format (startX, startY, endX, endY).
        Returns:
            dict: Dictionary mapping object IDs to their current centroid coordinates.
        """
        # This function updates the tracker with new bounding box detections.
        # It computes centroids for each detection, matches them to existing tracked objects using minimum distance,
        # registers new objects, updates existing ones, and manages objects that have disappeared.
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")

        for (i, (start_x, start_y, end_x, end_y)) in enumerate(rects):
            c_x = int((start_x + end_x) / 2.0)
            c_y = int((start_y + end_y) / 2.0)
            input_centroids[i] = (c_x, c_y)

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            else:
                for col in unused_cols:
                    self.register(input_centroids[col])

        return self.objects
