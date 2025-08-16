from core.config import CONGESTION_COUNT_THRESHOLD
import cv2

def check_congestion(detection_count: int):
    """
    Analyzes the number of detections to determine if there is congestion.
    
    Args:
        detection_count: The number of objects detected in the frame.
        
    Returns:
        A tuple containing a boolean for congestion status and a status string.
    """
    if detection_count > CONGESTION_COUNT_THRESHOLD:
        return True, "Congested"
    return False, "Normal"

def display_status(frame, status_text: str, is_congested: bool):
    """Displays the current traffic status on the frame."""
    color = (0, 0, 255) if is_congested else (0, 255, 0)
    cv2.putText(frame, f"Status: {status_text}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)