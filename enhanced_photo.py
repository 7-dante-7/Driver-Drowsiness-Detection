"""
Enhanced Photo Processing Module
Production-ready image analysis with comprehensive features
"""
import cv2
import numpy as np
import dlib
import logging
import argparse
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from imutils import face_utils

from utils import (
    ConfigManager, AlertSystem, DataLogger, setup_logging,
    calculate_ear, check_lighting_quality, validate_face_landmarks,
    draw_alert_overlay
)


class PhotoProcessor:
    """Enhanced photo processing with detailed analysis"""
    
    def __init__(self, config_file: str = "config.json"):
        self.config = ConfigManager(config_file)
        setup_logging(self.config)
        
        self.alert_system = AlertSystem(self.config)
        self.data_logger = DataLogger(self.config)
        
        self._init_models()
        
        logging.info("Photo processor initialized")
    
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
    
    def _validate_image_file(self, image_path: str) -> bool:
        """Validate image file before processing"""
        if not os.path.exists(image_path):
            logging.error(f"Image file not found: {image_path}")
            return False
        
        # Check file size
        file_size = os.path.getsize(image_path)
        if file_size == 0:
            logging.error(f"Image file is empty: {image_path}")
            return False
        
        # Check if it's a valid image
        try:
            img = cv2.imread(image_path)
            if img is None:
                logging.error(f"Cannot read image file: {image_path}")
                return False
            
            height, width = img.shape[:2]
            if height == 0 or width == 0:
                logging.error(f"Invalid image dimensions: {image_path}")
                return False
            
            return True
            
        except Exception as e:
            logging.error(f"Error validating image {image_path}: {e}")
            return False
    
    def _analyze_image_quality(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image quality metrics"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Lighting analysis
        lighting_quality = check_lighting_quality(image)
        
        # Blur detection using Laplacian variance
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Contrast analysis
        contrast = gray.std()
        
        # Noise estimation
        noise_level = np.std(cv2.GaussianBlur(gray, (5, 5), 0) - gray)
        
        # Resolution check
        height, width = image.shape[:2]
        
        quality_metrics = {
            'lighting_quality': lighting_quality,
            'blur_score': blur_score,
            'contrast': contrast,
            'noise_level': noise_level,
            'resolution': {'width': width, 'height': height},
            'quality_rating': self._calculate_quality_rating(lighting_quality, blur_score, contrast)
        }
        
        return quality_metrics
    
    def _calculate_quality_rating(self, lighting: float, blur: float, contrast: float) -> str:
        """Calculate overall image quality rating"""
        score = 0
        
        # Lighting score (0-30 points)
        if lighting >= 80:
            score += 30
        elif lighting >= 50:
            score += 20
        elif lighting >= 30:
            score += 10
        
        # Blur score (0-40 points)
        if blur >= 500:
            score += 40
        elif blur >= 200:
            score += 30
        elif blur >= 100:
            score += 20
        elif blur >= 50:
            score += 10
        
        # Contrast score (0-30 points)
        if contrast >= 50:
            score += 30
        elif contrast >= 30:
            score += 20
        elif contrast >= 20:
            score += 10
        
        if score >= 80:
            return "Excellent"
        elif score >= 60:
            return "Good"
        elif score >= 40:
            return "Fair"
        elif score >= 20:
            return "Poor"
        else:
            return "Very Poor"
    
    def _detect_and_analyze_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect and analyze all faces in the image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        
        max_faces = self.config.get("performance.max_faces", 10)  # Allow more faces for photos
        
        if len(faces) > max_faces:
            # Sort by face size (larger faces first)
            faces = sorted(faces, key=lambda f: (f.right() - f.left()) * (f.bottom() - f.top()), reverse=True)
            faces = faces[:max_faces]
        
        face_analyses = []
        
        for i, face in enumerate(faces):
            try:
                analysis = self._analyze_single_face(gray, face, i)
                if analysis:
                    face_analyses.append(analysis)
            except Exception as e:
                logging.warning(f"Error analyzing face {i}: {e}")
                continue
        
        return face_analyses
    
    def _analyze_single_face(self, gray: np.ndarray, face: dlib.rectangle, face_id: int) -> Optional[Dict[str, Any]]:
        """Analyze a single detected face"""
        try:
            # Get landmarks
            landmarks = self.predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)
            
            if not validate_face_landmarks(landmarks):
                return None
            
            # Calculate face metrics
            face_metrics = self._calculate_face_metrics(landmarks, face)
            
            # Calculate EAR for both eyes
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2
            
            # Classify drowsiness state
            status, confidence = self._classify_drowsiness_detailed(avg_ear, face_metrics)
            
            # Analyze eye characteristics
            eye_analysis = self._analyze_eye_characteristics(left_eye, right_eye, landmarks)
            
            # Face pose estimation
            pose_analysis = self._estimate_face_pose(landmarks)
            
            analysis = {
                'face_id': face_id,
                'bbox': [face.left(), face.top(), face.right(), face.bottom()],
                'landmarks': landmarks.tolist(),
                'drowsiness': {
                    'status': status,
                    'confidence': confidence,
                    'left_ear': left_ear,
                    'right_ear': right_ear,
                    'avg_ear': avg_ear
                },
                'face_metrics': face_metrics,
                'eye_analysis': eye_analysis,
                'pose_analysis': pose_analysis
            }
            
            return analysis
            
        except Exception as e:
            logging.error(f"Error in single face analysis: {e}")
            return None
    
    def _calculate_face_metrics(self, landmarks: np.ndarray, face: dlib.rectangle) -> Dict[str, Any]:
        """Calculate various face metrics"""
        # Face dimensions
        face_width = face.right() - face.left()
        face_height = face.bottom() - face.top()
        
        # Eye dimensions
        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]
        
        left_eye_width = np.max(left_eye[:, 0]) - np.min(left_eye[:, 0])
        left_eye_height = np.max(left_eye[:, 1]) - np.min(left_eye[:, 1])
        right_eye_width = np.max(right_eye[:, 0]) - np.min(right_eye[:, 0])
        right_eye_height = np.max(right_eye[:, 1]) - np.min(right_eye[:, 1])
        
        # Inter-eye distance
        left_eye_center = np.mean(left_eye, axis=0)
        right_eye_center = np.mean(right_eye, axis=0)
        inter_eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
        
        # Mouth metrics
        mouth = landmarks[48:68]
        mouth_width = np.max(mouth[:, 0]) - np.min(mouth[:, 0])
        mouth_height = np.max(mouth[:, 1]) - np.min(mouth[:, 1])
        
        return {
            'face_dimensions': {'width': face_width, 'height': face_height},
            'eye_dimensions': {
                'left': {'width': left_eye_width, 'height': left_eye_height},
                'right': {'width': right_eye_width, 'height': right_eye_height}
            },
            'inter_eye_distance': inter_eye_distance,
            'mouth_dimensions': {'width': mouth_width, 'height': mouth_height}
        }
    
    def _classify_drowsiness_detailed(self, avg_ear: float, face_metrics: Dict[str, Any]) -> Tuple[str, float]:
        """Classify drowsiness with confidence score"""
        awake_threshold = self.config.get("detection.ear_thresholds.awake", 0.25)
        drowsy_threshold = self.config.get("detection.ear_thresholds.drowsy", 0.19)
        
        # Calculate confidence based on how far from thresholds
        if avg_ear >= awake_threshold:
            status = "Awake"
            confidence = min(1.0, (avg_ear - awake_threshold) / 0.1 + 0.5)
        elif avg_ear >= drowsy_threshold:
            status = "Drowsy"
            # Lower confidence for borderline cases
            distance_from_awake = awake_threshold - avg_ear
            distance_from_drowsy = avg_ear - drowsy_threshold
            threshold_range = awake_threshold - drowsy_threshold
            confidence = 0.3 + 0.4 * (distance_from_drowsy / threshold_range)
        else:
            status = "Sleeping"
            confidence = min(1.0, (drowsy_threshold - avg_ear) / 0.1 + 0.5)
        
        # Adjust confidence based on face quality
        eye_size_factor = (face_metrics['eye_dimensions']['left']['width'] + 
                          face_metrics['eye_dimensions']['right']['width']) / 2
        if eye_size_factor < 10:  # Very small eyes might be less reliable
            confidence *= 0.8
        
        return status, min(1.0, max(0.1, confidence))
    
    def _analyze_eye_characteristics(self, left_eye: np.ndarray, right_eye: np.ndarray, 
                                   landmarks: np.ndarray) -> Dict[str, Any]:
        """Analyze detailed eye characteristics"""
        # Eye symmetry
        left_center = np.mean(left_eye, axis=0)
        right_center = np.mean(right_eye, axis=0)
        
        # Eye openness comparison
        left_height = np.max(left_eye[:, 1]) - np.min(left_eye[:, 1])
        right_height = np.max(right_eye[:, 1]) - np.min(right_eye[:, 1])
        
        eye_symmetry = 1.0 - abs(left_height - right_height) / max(left_height, right_height, 1)
        
        # Eyelid position analysis
        left_upper_lid = landmarks[37:39]  # Upper eyelid points
        left_lower_lid = landmarks[40:42]  # Lower eyelid points
        right_upper_lid = landmarks[43:45]
        right_lower_lid = landmarks[46:48]
        
        left_lid_separation = np.mean([np.linalg.norm(up - low) for up, low in zip(left_upper_lid, left_lower_lid)])
        right_lid_separation = np.mean([np.linalg.norm(up - low) for up, low in zip(right_upper_lid, right_lower_lid)])
        
        return {
            'symmetry_score': eye_symmetry,
            'left_eye_openness': left_height,
            'right_eye_openness': right_height,
            'left_lid_separation': left_lid_separation,
            'right_lid_separation': right_lid_separation,
            'eyes_balanced': abs(left_height - right_height) < 2
        }
    
    def _estimate_face_pose(self, landmarks: np.ndarray) -> Dict[str, Any]:
        """Estimate face pose and orientation"""
        # Simple pose estimation using key landmarks
        nose_tip = landmarks[30]
        left_eye_corner = landmarks[36]
        right_eye_corner = landmarks[45]
        
        # Calculate face center
        face_center_x = (left_eye_corner[0] + right_eye_corner[0]) / 2
        nose_offset = nose_tip[0] - face_center_x
        
        # Estimate yaw (left-right rotation)
        eye_distance = np.linalg.norm(left_eye_corner - right_eye_corner)
        yaw_ratio = nose_offset / eye_distance if eye_distance > 0 else 0
        
        # Estimate pitch (up-down rotation)
        eye_line_y = (left_eye_corner[1] + right_eye_corner[1]) / 2
        pitch_ratio = (nose_tip[1] - eye_line_y) / eye_distance if eye_distance > 0 else 0
        
        # Classify pose
        if abs(yaw_ratio) < 0.1 and abs(pitch_ratio) < 0.1:
            pose_quality = "Frontal"
        elif abs(yaw_ratio) < 0.3 and abs(pitch_ratio) < 0.3:
            pose_quality = "Slight Turn"
        else:
            pose_quality = "Significant Turn"
        
        return {
            'yaw_ratio': yaw_ratio,
            'pitch_ratio': pitch_ratio,
            'pose_quality': pose_quality,
            'frontal_face': abs(yaw_ratio) < 0.15 and abs(pitch_ratio) < 0.15
        }
    
    def _draw_detailed_annotations(self, image: np.ndarray, face_analyses: List[Dict[str, Any]], 
                                  quality_metrics: Dict[str, Any]) -> np.ndarray:
        """Draw detailed annotations on the image"""
        annotated = image.copy()
        
        # Draw quality information
        height, width = image.shape[:2]
        
        # Quality info background
        cv2.rectangle(annotated, (10, 10), (300, 100), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (300, 100), (255, 255, 255), 2)
        
        # Quality text
        cv2.putText(annotated, f"Quality: {quality_metrics['quality_rating']}", 
                   (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"Lighting: {quality_metrics['lighting_quality']:.1f}", 
                   (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated, f"Blur: {quality_metrics['blur_score']:.1f}", 
                   (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated, f"Faces: {len(face_analyses)}", 
                   (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw face analyses
        for analysis in face_analyses:
            self._draw_single_face_analysis(annotated, analysis)
        
        return annotated
    
    def _draw_single_face_analysis(self, image: np.ndarray, analysis: Dict[str, Any]) -> None:
        """Draw analysis for a single face"""
        bbox = analysis['bbox']
        landmarks = np.array(analysis['landmarks'])
        drowsiness = analysis['drowsiness']
        pose = analysis['pose_analysis']
        
        # Determine color based on status
        status = drowsiness['status']
        if status == "Awake":
            color = (0, 255, 0)  # Green
        elif status == "Drowsy":
            color = (0, 165, 255)  # Orange
        else:  # Sleeping
            color = (0, 0, 255)  # Red
        
        # Draw face rectangle
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        
        # Draw landmarks if enabled
        if self.config.get("performance.show_landmarks", True):
            for (x, y) in landmarks:
                cv2.circle(image, (int(x), int(y)), 1, (255, 255, 255), -1)
            
            # Highlight eye regions
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            cv2.drawContours(image, [cv2.convexHull(left_eye.astype(int))], -1, color, 1)
            cv2.drawContours(image, [cv2.convexHull(right_eye.astype(int))], -1, color, 1)
        
        # Status text with confidence
        status_text = f"ID{analysis['face_id']}: {status} ({drowsiness['confidence']:.2f})"
        cv2.putText(image, status_text, (bbox[0], bbox[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # EAR values
        ear_text = f"EAR: L{drowsiness['left_ear']:.3f} R{drowsiness['right_ear']:.3f}"
        cv2.putText(image, ear_text, (bbox[0], bbox[3] + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Pose quality
        if not pose['frontal_face']:
            cv2.putText(image, f"Pose: {pose['pose_quality']}", (bbox[0], bbox[3] + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    def process_image(self, image_path: str, output_path: Optional[str] = None, 
                     save_report: bool = True, show_result: bool = True) -> Dict[str, Any]:
        """Process single image with comprehensive analysis"""
        if not self._validate_image_file(image_path):
            return {'success': False, 'error': 'Invalid image file'}
        
        logging.info(f"Processing image: {image_path}")
        
        try:
            # Load image
            image = cv2.imread(image_path)
            
            # Analyze image quality
            quality_metrics = self._analyze_image_quality(image)
            
            # Detect and analyze faces
            face_analyses = self._detect_and_analyze_faces(image)
            
            # Create annotated image
            annotated_image = self._draw_detailed_annotations(image, face_analyses, quality_metrics)
            
            # Add alert overlay if needed
            critical_faces = [f for f in face_analyses if f['drowsiness']['status'] in ['Drowsy', 'Sleeping']]
            if critical_faces:
                most_critical = max(critical_faces, key=lambda x: 2 if x['drowsiness']['status'] == 'Sleeping' else 1)
                annotated_image = draw_alert_overlay(
                    annotated_image, 
                    most_critical['drowsiness']['status'].lower(),
                    f"ALERT: {most_critical['drowsiness']['status'].upper()} DETECTED!"
                )
            
            # Generate comprehensive report
            analysis_report = self._generate_image_report(image_path, quality_metrics, face_analyses)
            
            # Save annotated image
            if output_path:
                cv2.imwrite(output_path, annotated_image)
                logging.info(f"Annotated image saved to: {output_path}")
            
            # Save analysis report
            if save_report:
                report_path = f"{Path(image_path).stem}_analysis_report.json"
                self._save_image_report(analysis_report, report_path)
            
            # Show result
            if show_result:
                cv2.imshow("Image Analysis Result", annotated_image)
                print("\nPress any key to close the image window...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            
            # Log detections
            for analysis in face_analyses:
                self.data_logger.log_detection(
                    analysis['drowsiness']['status'],
                    analysis['drowsiness']['left_ear'],
                    analysis['drowsiness']['right_ear'],
                    len(face_analyses),
                    quality_metrics['lighting_quality'],
                    analysis['drowsiness']['status'] in ['Drowsy', 'Sleeping']
                )
            
            return {
                'success': True,
                'image_path': image_path,
                'output_path': output_path,
                'quality_metrics': quality_metrics,
                'face_analyses': face_analyses,
                'analysis_report': analysis_report
            }
            
        except Exception as e:
            logging.error(f"Error processing image {image_path}: {e}")
            return {'success': False, 'error': str(e)}
    
    def _generate_image_report(self, image_path: str, quality_metrics: Dict[str, Any], 
                              face_analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive image analysis report"""
        # Count drowsiness states
        status_counts = {}
        confidence_scores = []
        
        for analysis in face_analyses:
            status = analysis['drowsiness']['status']
            status_counts[status] = status_counts.get(status, 0) + 1
            confidence_scores.append(analysis['drowsiness']['confidence'])
        
        # Calculate average confidence
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0
        
        # Analyze pose quality
        frontal_faces = sum(1 for a in face_analyses if a['pose_analysis']['frontal_face'])
        
        report = {
            'image_info': {
                'path': image_path,
                'resolution': quality_metrics['resolution'],
                'quality_rating': quality_metrics['quality_rating']
            },
            'quality_analysis': quality_metrics,
            'detection_summary': {
                'total_faces': len(face_analyses),
                'frontal_faces': frontal_faces,
                'status_distribution': status_counts,
                'average_confidence': avg_confidence
            },
            'detailed_analyses': face_analyses,
            'alerts': {
                'has_drowsy_faces': any(a['drowsiness']['status'] == 'Drowsy' for a in face_analyses),
                'has_sleeping_faces': any(a['drowsiness']['status'] == 'Sleeping' for a in face_analyses),
                'alert_count': sum(1 for a in face_analyses if a['drowsiness']['status'] in ['Drowsy', 'Sleeping'])
            },
            'recommendations': self._generate_image_recommendations(quality_metrics, face_analyses)
        }
        
        return report
    
    def _generate_image_recommendations(self, quality_metrics: Dict[str, Any], 
                                      face_analyses: List[Dict[str, Any]]) -> List[str]:
        """Generate recommendations for the image analysis"""
        recommendations = []
        
        # Quality recommendations
        if quality_metrics['quality_rating'] in ['Poor', 'Very Poor']:
            recommendations.append("Image quality is poor. Consider better lighting and focus for improved accuracy.")
        
        if quality_metrics['lighting_quality'] < 50:
            recommendations.append("Lighting is insufficient. Improve illumination for better detection.")
        
        if quality_metrics['blur_score'] < 100:
            recommendations.append("Image appears blurry. Use a steadier camera or better focus.")
        
        # Face detection recommendations
        if len(face_analyses) == 0:
            recommendations.append("No faces detected. Ensure faces are clearly visible and properly lit.")
        
        non_frontal_faces = sum(1 for a in face_analyses if not a['pose_analysis']['frontal_face'])
        if non_frontal_faces > 0:
            recommendations.append(f"{non_frontal_faces} face(s) not in frontal pose. Frontal faces provide better accuracy.")
        
        # Drowsiness recommendations
        drowsy_faces = sum(1 for a in face_analyses if a['drowsiness']['status'] == 'Drowsy')
        sleeping_faces = sum(1 for a in face_analyses if a['drowsiness']['status'] == 'Sleeping')
        
        if sleeping_faces > 0:
            recommendations.append(f"Critical: {sleeping_faces} person(s) detected as sleeping.")
        elif drowsy_faces > 0:
            recommendations.append(f"Warning: {drowsy_faces} person(s) showing signs of drowsiness.")
        
        # Low confidence warnings
        low_confidence_faces = sum(1 for a in face_analyses if a['drowsiness']['confidence'] < 0.5)
        if low_confidence_faces > 0:
            recommendations.append(f"{low_confidence_faces} detection(s) have low confidence. Results may be unreliable.")
        
        if not recommendations:
            recommendations.append("Analysis completed successfully with good quality metrics.")
        
        return recommendations
    
    def _save_image_report(self, report: Dict[str, Any], report_path: str) -> None:
        """Save image analysis report to JSON file"""
        try:
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=4, default=str)  # default=str to handle numpy types
            logging.info(f"Image analysis report saved to: {report_path}")
        except Exception as e:
            logging.error(f"Failed to save image analysis report: {e}")
    
    def process_batch(self, image_directory: str, output_directory: Optional[str] = None,
                     file_pattern: str = "*.jpg") -> Dict[str, Any]:
        """Process batch of images in a directory"""
        import glob
        
        if not os.path.exists(image_directory):
            return {'success': False, 'error': 'Input directory not found'}
        
        # Find all matching images
        pattern = os.path.join(image_directory, file_pattern)
        image_paths = glob.glob(pattern)
        
        if not image_paths:
            return {'success': False, 'error': f'No images found matching pattern: {file_pattern}'}
        
        logging.info(f"Processing batch of {len(image_paths)} images")
        
        # Create output directory if specified
        if output_directory:
            os.makedirs(output_directory, exist_ok=True)
        
        results = []
        successful_count = 0
        
        for i, image_path in enumerate(image_paths, 1):
            try:
                logging.info(f"Processing {i}/{len(image_paths)}: {os.path.basename(image_path)}")
                
                # Determine output path
                output_path = None
                if output_directory:
                    filename = Path(image_path).stem + "_analyzed" + Path(image_path).suffix
                    output_path = os.path.join(output_directory, filename)
                
                # Process image
                result = self.process_image(
                    image_path=image_path,
                    output_path=output_path,
                    save_report=True,
                    show_result=False  # Don't show individual results in batch mode
                )
                
                results.append(result)
                
                if result['success']:
                    successful_count += 1
                
            except Exception as e:
                logging.error(f"Error processing {image_path}: {e}")
                results.append({'success': False, 'image_path': image_path, 'error': str(e)})
        
        # Generate batch summary
        batch_summary = self._generate_batch_summary(results)
        
        # Save batch report
        batch_report_path = os.path.join(output_directory or image_directory, "batch_analysis_report.json")
        try:
            with open(batch_report_path, 'w') as f:
                json.dump({
                    'batch_summary': batch_summary,
                    'individual_results': results
                }, f, indent=4, default=str)
            logging.info(f"Batch report saved to: {batch_report_path}")
        except Exception as e:
            logging.error(f"Failed to save batch report: {e}")
        
        logging.info(f"Batch processing completed: {successful_count}/{len(image_paths)} successful")
        
        return {
            'success': True,
            'total_images': len(image_paths),
            'successful_count': successful_count,
            'failed_count': len(image_paths) - successful_count,
            'results': results,
            'batch_summary': batch_summary
        }
    
    def _generate_batch_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics for batch processing"""
        successful_results = [r for r in results if r.get('success', False)]
        
        if not successful_results:
            return {'error': 'No successful analyses in batch'}
        
        # Aggregate statistics
        total_faces = sum(len(r.get('face_analyses', [])) for r in successful_results)
        
        all_statuses = []
        all_confidences = []
        quality_ratings = []
        
        for result in successful_results:
            face_analyses = result.get('face_analyses', [])
            for analysis in face_analyses:
                all_statuses.append(analysis['drowsiness']['status'])
                all_confidences.append(analysis['drowsiness']['confidence'])
            
            quality_metrics = result.get('quality_metrics', {})
            if 'quality_rating' in quality_metrics:
                quality_ratings.append(quality_metrics['quality_rating'])
        
        # Count statuses
        status_counts = {}
        for status in all_statuses:
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Count quality ratings
        quality_counts = {}
        for rating in quality_ratings:
            quality_counts[rating] = quality_counts.get(rating, 0) + 1
        
        return {
            'total_processed_images': len(successful_results),
            'total_faces_detected': total_faces,
            'status_distribution': status_counts,
            'average_confidence': np.mean(all_confidences) if all_confidences else 0.0,
            'quality_distribution': quality_counts,
            'alert_images': sum(1 for r in successful_results 
                              if any(a['drowsiness']['status'] in ['Drowsy', 'Sleeping'] 
                                   for a in r.get('face_analyses', [])))
        }


def main():
    """Command line interface for photo processing"""
    parser = argparse.ArgumentParser(description="Enhanced Photo Drowsiness Detection")
    parser.add_argument("image_path", help="Path to input image file or directory for batch processing")
    parser.add_argument("--output", "-o", help="Path to output file or directory")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    parser.add_argument("--no-display", action="store_true", help="Don't display result image")
    parser.add_argument("--no-report", action="store_true", help="Don't generate analysis report")
    parser.add_argument("--batch", action="store_true", help="Process directory of images")
    parser.add_argument("--pattern", default="*.jpg", help="File pattern for batch processing")
    
    args = parser.parse_args()
    
    try:
        processor = PhotoProcessor(args.config)
        
        if args.batch or os.path.isdir(args.image_path):
            # Batch processing
            result = processor.process_batch(
                image_directory=args.image_path,
                output_directory=args.output,
                file_pattern=args.pattern
            )
            
            if result['success']:
                print(f"Batch processing completed!")
                print(f"Processed: {result['successful_count']}/{result['total_images']} images")
                print(f"Total faces detected: {result['batch_summary'].get('total_faces_detected', 0)}")
                print(f"Alert images: {result['batch_summary'].get('alert_images', 0)}")
            else:
                print(f"Batch processing failed: {result.get('error', 'Unknown error')}")
                return 1
        else:
            # Single image processing
            result = processor.process_image(
                image_path=args.image_path,
                output_path=args.output,
                save_report=not args.no_report,
                show_result=not args.no_display
            )
            
            if result['success']:
                print(f"Image processing completed successfully!")
                print(f"Quality: {result['quality_metrics']['quality_rating']}")
                print(f"Faces detected: {len(result['face_analyses'])}")
                
                for i, analysis in enumerate(result['face_analyses']):
                    status = analysis['drowsiness']['status']
                    confidence = analysis['drowsiness']['confidence']
                    print(f"Face {i}: {status} (confidence: {confidence:.2f})")
            else:
                print(f"Image processing failed: {result.get('error', 'Unknown error')}")
                return 1
                
    except Exception as e:
        logging.error(f"Application error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
