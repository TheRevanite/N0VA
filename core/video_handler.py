import cv2
from core.config import VIDEO_SOURCE

class VideoHandler:
    """
    A class to handle video stream input from various sources.
    It now includes logic to automatically downscale high-resolution videos.
    """
    def __init__(self, source=VIDEO_SOURCE):
        """
        Initializes the video handler.

        Args:
            source (str or int): The path to the video file or the device index for a webcam.
        """
        self.source = source
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise IOError(f"Cannot open video source: {self.source}")

        # --- Resizing Logic ---
        self.target_width = 1920
        self.original_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.original_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if self.original_width > self.target_width:
            aspect_ratio = self.original_height / self.original_width
            self.width = self.target_width
            self.height = int(self.target_width * aspect_ratio)
        else:
            self.width = self.original_width
            self.height = self.original_height
        
        print(f"INITIALISING: VideoHandler initialized. Stream opened successfully from: {self.source}")
        print(f"  - Original Dimensions: {self.original_width}x{self.original_height}")
        print(f"  - Processing Dimensions: {self.width}x{self.height}")

    def read(self):
        """
        Reads the next frame and resizes it if necessary.

        Returns:
            A tuple containing (success_flag, frame).
        """
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        if self.original_width > self.target_width:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        
        return True, frame

    def get_dimensions(self):
        """
        Returns the processing dimensions of the video frames (will be resized dimensions if applicable).

        Returns:
            A tuple (height, width).
        """
        return self.height, self.width

    def release(self):
        """
        Releases the video capture object.
        """
        if self.cap.isOpened():
            self.cap.release()
            print("END: Video stream released.")

