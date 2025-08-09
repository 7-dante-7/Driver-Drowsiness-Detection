"""
Enhanced Video Processing Module
Production-ready video file processing with comprehensive error handling
"""
import cv2
import numpy as np
import dlib
import time
import logging
import argparse
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from imutils import face_utils

from utils import (
    ConfigManager, AlertSystem, DataLogger, CalibrationSystem,
    setup_logging, calculate_ear, check_lighting_quality,
    validate_face_landmarks, draw_alert_overlay
)


class VideoProcessor:
    """Enhanced video processing with production features"""
    
    def __init__(self, config_file: str = "config.json"):
        self.config = ConfigManager(config_file)
        setup_logging(self.config)
        
        self.alert_system = AlertSystem(self.config)
        self.data_logger = DataLogger(self.config)
        
        self._init_models()
        
        # Processing state
        self.detection_stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'faces_detected': 0,
            'drowsy_detections': 0,
            'sleeping_detections': 0,
            'processing_time': 0.0
        }
        
        logging.info("Video processor initialized")
    
    def _init_models(self) -> None:
        """Initialize dlib models with validation"""
        try:
            self.detector = dlib.get_frontal_face_detector()
            
            predictor_path = "shape_predictor_68_face_landmarks.dat"
            if not os.path.exists(predictor_path):
                raise FileNotFoundError(f"Landmark predictor not found: {predictor_path}")
            
            self.predictor = dlib.shape_predictor(predictor_path)
            logging.info("Models loaded successfully")
            
        except Exception as e:
            logging.error(f"Failed to initialize models: {e}")
            raise
    
    def _validate_video_file(self, video_path: str) -> bool:
        """Validate video file before processing"""
        if not os.path.exists(video_path):
            logging.error(f"Video file not found: {video_path}")
            return False
        
        # Check file size
        file_size = os.path.getsize(video_path)
        if file_size == 0:
            logging.error(f"Video file is empty: {video_path}")
            return False
        
        # Test if video can be opened
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.error(f"Cannot open video file: {video_path}")
            return False
        
        # Check if video has frames
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            logging.error(f"Video has no frames: {video_path}")
            cap.release()
            return False
        
        cap.release()
        return True
    
    def _process_frame(self, frame: np.ndarray, frame_number: int) -> Dict[str, Any]:
        """Process single video frame"""
        start_time = time.time()
        
        result = {
            'frame_number': frame_number,
            'faces': [],
            'lighting_quality': 0.0,
            'processing_time': 0.0,
            'has_alerts': False
        }
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Check lighting quality
            result['lighting_quality'] = check_lighting_quality(frame)
            lighting_threshold = self.config.get("detection.lighting_threshold", 50)
            
            if result['lighting_quality'] < lighting_threshold:
                cv2.putText(frame, "Poor Lighting", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                result['processing_time'] = time.time() - start_time
                return result
            
            # Detect faces
            faces = self.detector(gray)
            max_faces = self.config.get("performance.max_faces", 3)
            
            if len(faces) > max_faces:
                faces = sorted(faces, key=lambda f: (f.right() - f.left()) * (f.bottom() - f.top()), reverse=True)
                faces = faces[:max_faces]
            
            if len(faces) == 0:
                cv2.putText(frame, "No Face Detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                result['processing_time'] = time.time() - start_time
                return result
            
            # Process each face
            for i, face in enumerate(faces):
                try:
                    landmarks = self.predictor(gray, face)
                    landmarks = face_utils.shape_to_np(landmarks)
                    
                    if not validate_face_landmarks(landmarks):
                        continue
                    
                    # Calculate EAR
                    left_eye = landmarks[36:42]
                    right_eye = landmarks[42:48]
                    
                    left_ear = calculate_ear(left_eye)
                    right_ear = calculate_ear(right_eye)
                    avg_ear = (left_ear + right_ear) / 2
                    
                    # Classify drowsiness state
                    status, color = self._classify_drowsiness(avg_ear)
                    
                    # Draw annotations
                    self._draw_face_annotations(frame, face, landmarks, status, color, i)
                    
                    # Store face data
                    face_data = {
                        'face_id': i,
                        'status': status,
                        'left_ear': left_ear,
                        'right_ear': right_ear,
                        'avg_ear': avg_ear,
                        'bbox': [face.left(), face.top(), face.right(), face.bottom()]
                    }
                    
                    result['faces'].append(face_data)
                    
                    # Update statistics
                    self.detection_stats['faces_detected'] += 1
                    if status == "Drowsy":
                        self.detection_stats['drowsy_detections'] += 1
                        result['has_alerts'] = True
                    elif status == "Sleeping":
                        self.detection_stats['sleeping_detections'] += 1
                        result['has_alerts'] = True
                    
                    # Log detection
                    self.data_logger.log_detection(
                        status, left_ear, right_ear, len(faces),
                        result['lighting_quality'], result['has_alerts']
                    )
                    
                except Exception as e:
                    logging.warning(f"Error processing face {i} in frame {frame_number}: {e}")
                    continue
            
            # Draw alert overlay if needed
            if result['has_alerts']:
                critical_faces = [f for f in result['faces'] if f['status'] in ['Drowsy', 'Sleeping']]
                if critical_faces:
                    most_critical = max(critical_faces, key=lambda x: 2 if x['status'] == 'Sleeping' else 1)
                    frame = draw_alert_overlay(frame, most_critical['status'].lower(), 
                                             f"ALERT: {most_critical['status'].upper()} DETECTED!")
            
        except Exception as e:
            logging.error(f"Error processing frame {frame_number}: {e}")
        
        result['processing_time'] = time.time() - start_time
        return result
    
    def _classify_drowsiness(self, avg_ear: float) -> tuple:
        """Classify drowsiness state based on EAR"""
        awake_threshold = self.config.get("detection.ear_thresholds.awake", 0.25)
        drowsy_threshold = self.config.get("detection.ear_thresholds.drowsy", 0.19)
        
        if avg_ear <= drowsy_threshold:
            return "Sleeping", (0, 0, 255)  # Red
        elif avg_ear < awake_threshold:
            return "Drowsy", (0, 165, 255)  # Orange
        else:
            return "Awake", (0, 255, 0)  # Green
    
    def _draw_face_annotations(self, frame: np.ndarray, face: dlib.rectangle, 
                              landmarks: np.ndarray, status: str, color: tuple, face_id: int) -> None:
        """Draw face annotations on frame"""
        # Draw face rectangle
        cv2.rectangle(frame, (face.left(), face.top()), 
                     (face.right(), face.bottom()), color, 2)
        
        # Draw status text
        cv2.putText(frame, f"Face {face_id}: {status}", 
                   (face.left(), face.top() - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw landmarks if enabled
        if self.config.get("performance.show_landmarks", True):
            for (x, y) in landmarks:
                cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)
            
            # Highlight eye regions
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)
    
    def _draw_progress_info(self, frame: np.ndarray, frame_num: int, total_frames: int, 
                           fps: float, processing_fps: float) -> None:
        """Draw processing progress information"""
        height, width = frame.shape[:2]
        
        # Progress bar
        progress = frame_num / total_frames
        bar_width = width - 40
        bar_height = 20
        bar_x = 20
        bar_y = height - 40
        
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 0), -1)
        
        # Progress text
        progress_text = f"Progress: {progress * 100:.1f}% ({frame_num}/{total_frames})"
        cv2.putText(frame, progress_text, (bar_x, bar_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # FPS info
        cv2.putText(frame, f"Video FPS: {fps:.1f} | Processing FPS: {processing_fps:.1f}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def process_video(self, video_path: str, output_path: Optional[str] = None, 
                     show_preview: bool = True, save_report: bool = True) -> Dict[str, Any]:
        """Process video file with comprehensive analysis"""
        if not self._validate_video_file(video_path):
            return {'success': False, 'error': 'Invalid video file'}
        
        start_time = time.time()
        logging.info(f"Starting video processing: {video_path}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            logging.info(f"Video properties: {width}x{height}, {fps:.2f} FPS, {total_frames} frames, {duration:.2f}s")
            
            # Setup video writer
            writer = None
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # Processing variables
            frame_num = 0
            processing_start = time.time()
            frame_results = []
            
            # Frame skipping for performance
            frame_skip = self.config.get("performance.frame_skip", 2)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_num += 1
                self.detection_stats['total_frames'] = frame_num
                
                # Skip frames if configured
                if frame_num % (frame_skip + 1) != 0:
                    if writer:
                        writer.write(frame)
                    continue
                
                # Process frame
                result = self._process_frame(frame, frame_num)
                frame_results.append(result)
                self.detection_stats['processed_frames'] += 1
                
                # Calculate processing FPS
                elapsed = time.time() - processing_start
                processing_fps = self.detection_stats['processed_frames'] / elapsed if elapsed > 0 else 0
                
                # Draw progress info
                self._draw_progress_info(frame, frame_num, total_frames, fps, processing_fps)
                
                # Write frame
                if writer:
                    writer.write(frame)
                
                # Show preview
                if show_preview:
                    cv2.imshow("Video Processing", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:  # ESC to stop
                        logging.info("Processing stopped by user")
                        break
                
                # Log progress periodically
                if frame_num % 100 == 0:
                    progress = (frame_num / total_frames) * 100
                    logging.info(f"Processing: {progress:.1f}% ({frame_num}/{total_frames})")
            
            # Calculate final statistics
            total_processing_time = time.time() - start_time
            self.detection_stats['processing_time'] = total_processing_time
            
            # Generate analysis report
            analysis_report = self._generate_analysis_report(video_path, frame_results, total_processing_time)
            
            # Save report if requested
            if save_report:
                report_path = f"{Path(video_path).stem}_analysis_report.json"
                self._save_analysis_report(analysis_report, report_path)
            
            logging.info(f"Video processing completed in {total_processing_time:.2f}s")
            
            return {
                'success': True,
                'video_path': video_path,
                'output_path': output_path,
                'processing_time': total_processing_time,
                'frame_results': frame_results,
                'analysis_report': analysis_report,
                'statistics': self.detection_stats.copy()
            }
            
        except Exception as e:
            logging.error(f"Error during video processing: {e}")
            return {'success': False, 'error': str(e)}
        
        finally:
            if 'cap' in locals():
                cap.release()
            if 'writer' in locals() and writer:
                writer.release()
            if show_preview:
                cv2.destroyAllWindows()
    
    def _generate_analysis_report(self, video_path: str, frame_results: List[Dict[str, Any]], 
                                 processing_time: float) -> Dict[str, Any]:
        """Generate comprehensive analysis report"""
        total_frames = len(frame_results)
        
        if total_frames == 0:
            return {'error': 'No frames processed'}
        
        # Calculate statistics
        frames_with_faces = sum(1 for r in frame_results if len(r['faces']) > 0)
        frames_with_alerts = sum(1 for r in frame_results if r['has_alerts'])
        
        all_faces = [face for result in frame_results for face in result['faces']]
        
        if all_faces:
            avg_ear = np.mean([face['avg_ear'] for face in all_faces])
            
            status_counts = {}
            for face in all_faces:
                status = face['status']
                status_counts[status] = status_counts.get(status, 0) + 1
        else:
            avg_ear = 0.0
            status_counts = {}
        
        # Lighting analysis
        lighting_qualities = [r['lighting_quality'] for r in frame_results if r['lighting_quality'] > 0]
        avg_lighting = np.mean(lighting_qualities) if lighting_qualities else 0.0
        
        # Temporal analysis - find drowsiness periods
        drowsiness_periods = self._analyze_drowsiness_periods(frame_results)
        
        report = {
            'video_info': {
                'path': video_path,
                'total_frames': total_frames,
                'processing_time': processing_time,
                'frames_per_second_processed': total_frames / processing_time if processing_time > 0 else 0
            },
            'detection_summary': {
                'frames_with_faces': frames_with_faces,
                'frames_with_alerts': frames_with_alerts,
                'face_detection_rate': frames_with_faces / total_frames if total_frames > 0 else 0,
                'alert_rate': frames_with_alerts / total_frames if total_frames > 0 else 0
            },
            'drowsiness_analysis': {
                'total_faces_detected': len(all_faces),
                'status_distribution': status_counts,
                'average_ear': avg_ear,
                'drowsiness_periods': drowsiness_periods
            },
            'quality_metrics': {
                'average_lighting': avg_lighting,
                'poor_lighting_frames': sum(1 for q in lighting_qualities if q < 50)
            },
            'recommendations': self._generate_recommendations(status_counts, avg_lighting, frames_with_alerts, total_frames)
        }
        
        return report
    
    def _analyze_drowsiness_periods(self, frame_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Analyze periods of continuous drowsiness"""
        periods = []
        current_period = None
        
        for i, result in enumerate(frame_results):
            has_drowsy_face = any(face['status'] in ['Drowsy', 'Sleeping'] for face in result['faces'])
            
            if has_drowsy_face:
                if current_period is None:
                    current_period = {
                        'start_frame': i,
                        'end_frame': i,
                        'max_severity': 'Drowsy'
                    }
                else:
                    current_period['end_frame'] = i
                
                # Update severity
                for face in result['faces']:
                    if face['status'] == 'Sleeping':
                        current_period['max_severity'] = 'Sleeping'
            else:
                if current_period is not None:
                    current_period['duration_frames'] = current_period['end_frame'] - current_period['start_frame'] + 1
                    periods.append(current_period)
                    current_period = None
        
        # Close last period if needed
        if current_period is not None:
            current_period['duration_frames'] = current_period['end_frame'] - current_period['start_frame'] + 1
            periods.append(current_period)
        
        return periods
    
    def _generate_recommendations(self, status_counts: Dict[str, int], avg_lighting: float, 
                                 alert_frames: int, total_frames: int) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []
        
        # Drowsiness recommendations
        drowsy_rate = (status_counts.get('Drowsy', 0) + status_counts.get('Sleeping', 0)) / max(1, sum(status_counts.values()))
        
        if drowsy_rate > 0.3:
            recommendations.append("High drowsiness detected. Consider breaks or alertness interventions.")
        elif drowsy_rate > 0.1:
            recommendations.append("Moderate drowsiness detected. Monitor fatigue levels.")
        
        # Lighting recommendations
        if avg_lighting < 50:
            recommendations.append("Poor lighting conditions detected. Improve illumination for better detection accuracy.")
        
        # Alert frequency recommendations
        alert_rate = alert_frames / max(1, total_frames)
        if alert_rate > 0.1:
            recommendations.append("Frequent alerts detected. Review detection thresholds or investigate underlying fatigue causes.")
        
        if not recommendations:
            recommendations.append("Good alertness levels detected. Continue monitoring.")
        
        return recommendations
    
    def _save_analysis_report(self, report: Dict[str, Any], report_path: str) -> None:
        """Save analysis report to JSON file"""
        try:
            import json
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=4)
            logging.info(f"Analysis report saved to: {report_path}")
        except Exception as e:
            logging.error(f"Failed to save analysis report: {e}")


def main():
    """Command line interface for video processing"""
    parser = argparse.ArgumentParser(description="Enhanced Video Drowsiness Detection")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("--output", "-o", help="Path to output video file")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview window")
    parser.add_argument("--no-report", action="store_true", help="Disable analysis report generation")
    
    args = parser.parse_args()
    
    try:
        processor = VideoProcessor(args.config)
        
        result = processor.process_video(
            video_path=args.video_path,
            output_path=args.output,
            show_preview=not args.no_preview,
            save_report=not args.no_report
        )
        
        if result['success']:
            print(f"Video processing completed successfully!")
            print(f"Processing time: {result['processing_time']:.2f} seconds")
            print(f"Frames processed: {result['statistics']['processed_frames']}")
            print(f"Faces detected: {result['statistics']['faces_detected']}")
            print(f"Drowsy detections: {result['statistics']['drowsy_detections']}")
            print(f"Sleeping detections: {result['statistics']['sleeping_detections']}")
        else:
            print(f"Video processing failed: {result.get('error', 'Unknown error')}")
            return 1
            
    except Exception as e:
        logging.error(f"Application error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
