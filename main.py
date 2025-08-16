import cv2
import numpy as np
from core.video_handler import VideoHandler
from vision.detection import ObjectDetector
from vision.tracking import CentroidTracker
from vision.visualizer import Visualizer
from analysis.heuristics import check_congestion, display_status
from agent.decision_maker import DecisionMaker
import warnings
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore", category=FutureWarning) 

def main():
    """
    Main function to run the agentic traffic management system.
    """
    try:
        # --- Initialization ---
        video_handler = VideoHandler()
        frame_dims = video_handler.get_dimensions()

        detector = ObjectDetector()
        tracker = CentroidTracker(max_disappeared=20)
        visualizer = Visualizer(frame_dimensions=frame_dims)
        agent = DecisionMaker(alert_cooldown_seconds=30)
        
        print("INITIALISING: N0VA System Initialized. Starting analysis...")

        # --- Main Loop ---
        while True:
            ret, frame = video_handler.read()
            if not ret:
                print("END: End of video stream.")
                break

            # 1. Vision: Detect Objects
            labels, cord = detector.score_frame(frame)
            frame_with_boxes, detection_count = detector.plot_boxes((labels, cord), frame)
            
            # 2. Vision: Track Objects
            x_shape, y_shape = frame.shape[1], frame.shape[0]
            rects = []
            for i in range(len(labels)):
                row = cord[i]
                x1, y1, x2, y2 = int(row[0]*x_shape), int(row[1]*y_shape), int(row[2]*x_shape), int(row[3]*y_shape)
                rects.append((x1, y1, x2, y2))
            
            tracked_objects = tracker.update(rects)

            # 3. Vision: Visualize Tracking & Heatmap
            frame_with_tracking = visualizer.draw_tracked_objects(frame_with_boxes.copy(), tracked_objects)
            
            visualizer.update_heatmap(np.array(list(tracked_objects.values())))
            final_frame = visualizer.draw_heatmap(frame_with_tracking)
            
            # 4. Analysis: Check for congestion
            is_congested, status = check_congestion(detection_count)
            
            # 5. Agent: Decide and Act
            agent.decide_and_act(status, detection_count)
            
            display_status(final_frame, f"{status} (Tracked: {len(tracked_objects)})", is_congested)
            
            cv2.imshow("N0VA - Neural Observation for Vehicular Analysis", final_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except IOError as e:
        print(f"ERROR: {e}")
    finally:
        # --- Cleanup ---
        if 'video_handler' in locals():
            video_handler.release()
        cv2.destroyAllWindows()
        print("STOPPED: Application stopped successfully.")

if __name__ == "__main__":
    main()
