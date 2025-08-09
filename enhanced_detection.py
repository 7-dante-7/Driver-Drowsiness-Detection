"""
Enhanced Real-Time Drowsiness Detection System
Fixes all major issues from the original implementation
"""
import cv2
import numpy as np
import dlib
import time
import logging
import argparse
from imutils import face_utils
from typing import List, Tuple, Optional, Dict, Any

from utils import (
    ConfigManager, AlertSystem, DataLogger, CalibrationSystem,
    setup_logging, calculate_ear, check_lighting_quality,
    validate_face_landmarks, draw_alert_overlay
)


class FaceTracker:
    """Tracks individual faces across frames"""
    
    def __init__(self, face_id: int, face_rect: dlib.rectangle):
        self.face_id = face_id
        self.last_rect = face_rect
        self.sleep_counter = 0
        self.drowsy_counter = 0
        self.awake_counter = 0
        self.status = "Unknown"
        self.color = (128, 128, 128)
        self.last_seen = time.time()
        self.ear_history = []
        self.alert_triggered = False
    
    def update(self, face_rect: dlib.rectangle, left_ear: float, right_ear: float, config: ConfigManager) -> str:
        """Update face tracker with new detection"""
        self.last_rect = face_rect
        self.last_seen = time.time()
        
        # Store EAR history for trend analysis
        avg_ear = (left_ear + right_ear) / 2
        self.ear_history.append(avg_ear)
        if len(self.ear_history) > 30:  # Keep last 30 frames
            self.ear_history.pop(0)
        
        # Get thresholds from config
        awake_threshold = config.get("detection.ear_thresholds.awake", 0.25)
        drowsy_threshold = config.get("detection.ear_thresholds.drowsy", 0.19)
        
        awake_frames = config.get("detection.frame_thresholds.awake", 3)
        drowsy_frames = config.get("detection.frame_thresholds.drowsy", 15)
        sleeping_frames = config.get("detection.frame_thresholds.sleeping", 20)
        
        # Classify based on EAR
        if avg_ear <= drowsy_threshold:
            self.sleep_counter += 1
            self.drowsy_counter = 0
            self.awake_counter = 0
            
            if self.sleep_counter > sleeping_frames:
                self.status = "Sleeping"
                self.color = (0, 0, 255)  # Red
                self.alert_triggered = True
        elif avg_ear < awake_threshold:
            self.drowsy_counter += 1
            self.sleep_counter = 0
            self.awake_counter = 0
            
            if self.drowsy_counter > drowsy_frames:
                self.status = "Drowsy"
                self.color = (0, 165, 255)  # Orange
                self.alert_triggered = True
        else:
            self.awake_counter += 1
            self.drowsy_counter = 0
            self.sleep_counter = 0
            
            if self.awake_counter > awake_frames:
                self.status = "Awake"
                self.color = (0, 255, 0)  # Green
                self.alert_triggered = False
        
        return self.status
    
    def is_stale(self, timeout: float = 1.0) -> bool:
        """Check if face tracker is stale (not seen recently)"""
        return time.time() - self.last_seen > timeout


class EnhancedDrowsinessDetector:
    """Main drowsiness detection class with all enhancements"""
    
    def __init__(self, config_file: str = "config.json"):
        # Initialize components
        self.config = ConfigManager(config_file)
        setup_logging(self.config)
        
        self.alert_system = AlertSystem(self.config)
        self.data_logger = DataLogger(self.config)
        self.calibration_system = CalibrationSystem(self.config)
        
        # Initialize detection models
        self._init_models()
        
        # Face tracking
        self.face_trackers: Dict[int, FaceTracker] = {}
        self.next_face_id = 0
        
        # Performance tracking
        self.frame_count = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # State variables
        self.is_running = False
        self.show_debug = self.config.get("performance.show_debug_info", True)
        
        logging.info("Enhanced Drowsiness Detector initialized")
    
    def _init_models(self) -> None:
        """Initialize dlib models with error handling"""
        try:
            self.detector = dlib.get_frontal_face_detector()
            
            predictor_path = "shape_predictor_68_face_landmarks.dat"
            if not cv2.os.path.exists(predictor_path):
                raise FileNotFoundError(f"Landmark predictor not found: {predictor_path}")
            
            self.predictor = dlib.shape_predictor(predictor_path)
            logging.info("Models loaded successfully")
            
        except Exception as e:
            logging.error(f"Failed to initialize models: {e}")
            raise
    
    def _init_camera(self, camera_index: Optional[int] = None) -> cv2.VideoCapture:
        """Initialize camera with error handling and configuration"""
        if camera_index is None:
            camera_index = self.config.get("camera.default_index", 0)
        
        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open camera {camera_index}")
            
            # Set camera properties
            width = self.config.get("camera.width", 640)
            height = self.config.get("camera.height", 480)
            fps = self.config.get("camera.fps", 30)
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            
            logging.info(f"Camera initialized: {width}x{height} at {fps}fps")
            return cap
            
        except Exception as e:
            logging.error(f"Camera initialization failed: {e}")
            raise
    
    def _detect_faces(self, gray_frame: np.ndarray) -> List[dlib.rectangle]:
        """Detect faces in grayscale frame"""
        try:
            faces = self.detector(gray_frame)
            max_faces = self.config.get("performance.max_faces", 3)
            
            # Limit number of faces for performance
            if len(faces) > max_faces:
                # Sort by face size (larger faces first)
                faces = sorted(faces, key=lambda f: (f.right() - f.left()) * (f.bottom() - f.top()), reverse=True)
                faces = faces[:max_faces]
            
            return faces
            
        except Exception as e:
            logging.error(f"Face detection failed: {e}")
            return []
    
    def _match_face_to_tracker(self, face_rect: dlib.rectangle) -> Optional[int]:
        """Match detected face to existing tracker"""
        face_center = (
            (face_rect.left() + face_rect.right()) // 2,
            (face_rect.top() + face_rect.bottom()) // 2
        )
        
        min_distance = float('inf')
        best_match = None
        
        for face_id, tracker in self.face_trackers.items():
            if tracker.is_stale():
                continue
                
            tracker_center = (
                (tracker.last_rect.left() + tracker.last_rect.right()) // 2,
                (tracker.last_rect.top() + tracker.last_rect.bottom()) // 2
            )
            
            distance = np.sqrt(
                (face_center[0] - tracker_center[0]) ** 2 +
                (face_center[1] - tracker_center[1]) ** 2
            )
            
            if distance < min_distance and distance < 100:  # Distance threshold
                min_distance = distance
                best_match = face_id
        
        return best_match
    
    def _process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Process single frame and return annotated frame and detection results"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Check lighting quality
        lighting_quality = check_lighting_quality(frame)
        lighting_threshold = self.config.get("detection.lighting_threshold", 50)
        
        detection_results = []
        
        # Poor lighting check
        if lighting_quality < lighting_threshold:
            cv2.putText(frame, f"Poor Lighting (Quality: {lighting_quality:.1f})", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame, detection_results
        
        # Detect faces
        faces = self._detect_faces(gray)
        
        if len(faces) == 0:
            cv2.putText(frame, "No Face Detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Clean up stale trackers
            self._cleanup_stale_trackers()
            return frame, detection_results
        
        # Process each detected face
        for face in faces:
            try:
                # Get landmarks
                landmarks = self.predictor(gray, face)
                landmarks = face_utils.shape_to_np(landmarks)
                
                if not validate_face_landmarks(landmarks):
                    continue
                
                # Calculate EAR for both eyes
                left_eye = landmarks[36:42]
                right_eye = landmarks[42:48]
                
                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)
                
                # Match to existing tracker or create new one
                face_id = self._match_face_to_tracker(face)
                
                if face_id is None:
                    # Create new tracker
                    face_id = self.next_face_id
                    self.face_trackers[face_id] = FaceTracker(face_id, face)
                    self.next_face_id += 1
                
                # Update tracker
                tracker = self.face_trackers[face_id]
                status = tracker.update(face, left_ear, right_ear, self.config)
                
                # Handle calibration
                if self.calibration_system.is_calibrating:
                    calibration_complete = self.calibration_system.add_calibration_sample(left_ear, right_ear)
                    if calibration_complete:
                        logging.info("Calibration completed successfully")
                
                # Trigger alerts if needed
                if tracker.alert_triggered and status in ["Drowsy", "Sleeping"]:
                    self.alert_system.trigger_alert(status.lower(), f"Person {face_id} is {status.lower()}")
                
                # Draw face rectangle and landmarks
                self._draw_face_annotations(frame, face, landmarks, tracker)
                
                # Store detection result
                detection_results.append({
                    'face_id': face_id,
                    'status': status,
                    'left_ear': left_ear,
                    'right_ear': right_ear,
                    'lighting_quality': lighting_quality,
                    'alert_triggered': tracker.alert_triggered
                })
                
                # Log data
                self.data_logger.log_detection(
                    status, left_ear, right_ear, len(faces), 
                    lighting_quality, tracker.alert_triggered
                )
                
            except Exception as e:
                logging.error(f"Error processing face: {e}")
                continue
        
        # Clean up stale trackers
        self._cleanup_stale_trackers()
        
        # Draw alert overlay if any face is drowsy/sleeping
        critical_faces = [r for r in detection_results if r['status'] in ['Drowsy', 'Sleeping']]
        if critical_faces:
            most_critical = max(critical_faces, key=lambda x: 2 if x['status'] == 'Sleeping' else 1)
            frame = draw_alert_overlay(frame, most_critical['status'].lower(), 
                                     f"ALERT: {most_critical['status'].upper()} DETECTED!")
        
        return frame, detection_results
    
    def _draw_face_annotations(self, frame: np.ndarray, face: dlib.rectangle, 
                              landmarks: np.ndarray, tracker: FaceTracker) -> None:
        """Draw face annotations on frame"""
        # Draw face rectangle
        cv2.rectangle(frame, (face.left(), face.top()), 
                     (face.right(), face.bottom()), tracker.color, 2)
        
        # Draw status text
        cv2.putText(frame, f"ID:{tracker.face_id} {tracker.status}", 
                   (face.left(), face.top() - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, tracker.color, 2)
        
        # Draw landmarks if enabled
        if self.config.get("performance.show_landmarks", True):
            for (x, y) in landmarks:
                cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)
            
            # Highlight eye regions
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)
    
    def _cleanup_stale_trackers(self) -> None:
        """Remove stale face trackers"""
        stale_ids = [face_id for face_id, tracker in self.face_trackers.items() 
                    if tracker.is_stale()]
        
        for face_id in stale_ids:
            del self.face_trackers[face_id]
    
    def _draw_debug_info(self, frame: np.ndarray) -> None:
        """Draw debug information on frame"""
        if not self.show_debug:
            return
        
        height, width = frame.shape[:2]
        
        # FPS
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                   (width - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Active trackers
        cv2.putText(frame, f"Faces: {len(self.face_trackers)}", 
                   (width - 120, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Calibration status
        if self.calibration_system.is_calibrating:
            progress = self.calibration_system.get_calibration_progress()
            cv2.putText(frame, f"Calibrating: {progress:.1f}%", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        elif self.calibration_system.calibration_complete:
            cv2.putText(frame, "Calibrated", 
                       (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def _update_fps(self) -> None:
        """Update FPS counter"""
        self.frame_count += 1
        
        if self.frame_count % 30 == 0:  # Update every 30 frames
            current_time = time.time()
            elapsed = current_time - self.fps_start_time
            self.current_fps = 30 / elapsed
            self.fps_start_time = current_time
    
    def run_realtime(self, camera_index: Optional[int] = None) -> None:
        """Run real-time detection"""
        logging.info("Starting real-time detection...")
        
        try:
            cap = self._init_camera(camera_index)
            self.is_running = True
            frame_skip = self.config.get("performance.frame_skip", 2)
            frame_counter = 0
            
            # Start calibration if enabled
            if self.config.get("calibration.auto_calibrate", True):
                self.calibration_system.start_calibration()
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    logging.error("Failed to read frame from camera")
                    break
                
                frame_counter += 1
                
                # Skip frames for performance
                if frame_counter % (frame_skip + 1) != 0:
                    continue
                
                # Process frame
                processed_frame, results = self._process_frame(frame)
                
                # Draw debug info
                self._draw_debug_info(processed_frame)
                
                # Update FPS
                self._update_fps()
                
                # Display frame
                cv2.imshow("Enhanced Drowsiness Detection", processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord('c'):  # Start calibration
                    self.calibration_system.start_calibration()
                    logging.info("Manual calibration started")
                elif key == ord('r'):  # Reset alerts
                    self.alert_system.reset_alert()
                elif key == ord('d'):  # Toggle debug
                    self.show_debug = not self.show_debug
                
        except KeyboardInterrupt:
            logging.info("Detection stopped by user")
        except Exception as e:
            logging.error(f"Error during detection: {e}")
        finally:
            self._cleanup()
            if 'cap' in locals():
                cap.release()
            cv2.destroyAllWindows()
            logging.info("Real-time detection stopped")
    
    def process_video_file(self, video_path: str, output_path: Optional[str] = None) -> None:
        """Process video file"""
        logging.info(f"Processing video file: {video_path}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {video_path}")
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Setup video writer if output path specified
            writer = None
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_num = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_num += 1
                
                # Process frame
                processed_frame, results = self._process_frame(frame)
                
                # Draw debug info
                self._draw_debug_info(processed_frame)
                
                # Write frame if output specified
                if writer:
                    writer.write(processed_frame)
                
                # Display progress
                if frame_num % 30 == 0:
                    progress = (frame_num / total_frames) * 100
                    logging.info(f"Processing: {progress:.1f}% ({frame_num}/{total_frames})")
                
                # Show frame (optional)
                cv2.imshow("Video Processing", processed_frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop
                    break
            
            logging.info(f"Video processing complete: {frame_num} frames processed")
            
        except Exception as e:
            logging.error(f"Error processing video: {e}")
        finally:
            if 'cap' in locals():
                cap.release()
            if 'writer' in locals() and writer:
                writer.release()
            cv2.destroyAllWindows()
    
    def process_image(self, image_path: str, output_path: Optional[str] = None) -> Dict[str, Any]:
        """Process single image"""
        logging.info(f"Processing image: {image_path}")
        
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                raise RuntimeError(f"Failed to load image: {image_path}")
            
            # Process frame
            processed_frame, results = self._process_frame(frame)
            
            # Draw debug info
            self._draw_debug_info(processed_frame)
            
            # Save result if output path specified
            if output_path:
                cv2.imwrite(output_path, processed_frame)
                logging.info(f"Result saved to: {output_path}")
            
            # Display result
            cv2.imshow("Image Processing Result", processed_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            return {
                'image_path': image_path,
                'detections': results,
                'processed_successfully': True
            }
            
        except Exception as e:
            logging.error(f"Error processing image: {e}")
            return {
                'image_path': image_path,
                'detections': [],
                'processed_successfully': False,
                'error': str(e)
            }
    
    def _cleanup(self) -> None:
        """Cleanup resources"""
        self.is_running = False
        logging.info("Cleanup completed")


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Enhanced Drowsiness Detection System")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    parser.add_argument("--camera", type=int, help="Camera index for real-time detection")
    parser.add_argument("--video", help="Video file path for processing")
    parser.add_argument("--image", help="Image file path for processing")
    parser.add_argument("--output", help="Output file path")
    parser.add_argument("--calibrate", action="store_true", help="Force calibration on startup")
    
    args = parser.parse_args()
    
    try:
        detector = EnhancedDrowsinessDetector(args.config)
        
        if args.calibrate:
            detector.calibration_system.start_calibration()
        
        if args.video:
            detector.process_video_file(args.video, args.output)
        elif args.image:
            detector.process_image(args.image, args.output)
        else:
            detector.run_realtime(args.camera)
            
    except Exception as e:
        logging.error(f"Application error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
