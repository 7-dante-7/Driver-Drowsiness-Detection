"""
Utility functions for drowsiness detection system
"""
import json
import os
import logging
import csv
import time
import threading
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import numpy as np
import cv2
import pygame


class ConfigManager:
    """Manages configuration loading and validation"""
    
    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    return json.load(f)
            else:
                logging.warning(f"Config file {self.config_file} not found, using defaults")
                return self._get_default_config()
        except Exception as e:
            logging.error(f"Error loading config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Return default configuration"""
        return {
            "detection": {
                "ear_thresholds": {"awake": 0.25, "drowsy": 0.19, "sleeping": 0.19},
                "frame_thresholds": {"awake": 3, "drowsy": 15, "sleeping": 20},
                "lighting_threshold": 50,
                "face_confidence_threshold": 0.5
            },
            "camera": {"default_index": 0, "width": 640, "height": 480, "fps": 30},
            "alerts": {"audio_enabled": True, "visual_enabled": True, "alert_cooldown": 5.0},
            "performance": {"frame_skip": 2, "max_faces": 3, "show_landmarks": True},
            "logging": {"enabled": True, "log_file": "drowsiness_log.csv", "log_level": "INFO"},
            "calibration": {"auto_calibrate": True, "calibration_frames": 100, "baseline_adjustment": 0.02}
        }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get config value using dot notation (e.g., 'detection.ear_thresholds.awake')"""
        keys = key_path.split('.')
        value = self.config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def update(self, key_path: str, value: Any) -> None:
        """Update config value and save to file"""
        keys = key_path.split('.')
        config_section = self.config
        
        for key in keys[:-1]:
            if key not in config_section:
                config_section[key] = {}
            config_section = config_section[key]
        
        config_section[keys[-1]] = value
        self._save_config()
    
    def _save_config(self) -> None:
        """Save current config to file"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            logging.error(f"Error saving config: {e}")


class AlertSystem:
    """Comprehensive alert system for drowsiness detection"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.last_alert_time = 0
        self.alert_active = False
        self._init_audio()
    
    def _init_audio(self) -> None:
        """Initialize pygame for audio alerts"""
        try:
            pygame.mixer.init()
            self.audio_enabled = True
        except Exception as e:
            logging.warning(f"Audio initialization failed: {e}")
            self.audio_enabled = False
    
    def trigger_alert(self, alert_type: str, message: str) -> None:
        """Trigger appropriate alert based on type"""
        current_time = time.time()
        cooldown = self.config.get("alerts.alert_cooldown", 5.0)
        
        # Check cooldown period
        if current_time - self.last_alert_time < cooldown:
            return
        
        self.last_alert_time = current_time
        self.alert_active = True
        
        # Visual alert
        if self.config.get("alerts.visual_enabled", True):
            self._visual_alert(alert_type, message)
        
        # Audio alert
        if self.config.get("alerts.audio_enabled", True) and self.audio_enabled:
            self._audio_alert(alert_type)
        
        # Log alert
        logging.warning(f"ALERT: {alert_type} - {message}")
    
    def _visual_alert(self, alert_type: str, message: str) -> None:
        """Create visual alert overlay"""
        # This will be used by the main detection loop
        pass
    
    def _audio_alert(self, alert_type: str) -> None:
        """Play audio alert"""
        try:
            # Create simple beep sound if no file specified
            frequency = 1000 if alert_type == "drowsy" else 1500
            duration = 0.5
            
            # Generate sine wave
            sample_rate = 22050
            frames = int(duration * sample_rate)
            arr = np.zeros((frames, 2))
            
            for i in range(frames):
                time_val = float(i) / sample_rate
                wave = np.sin(frequency * 2 * np.pi * time_val)
                arr[i] = [wave, wave]
            
            arr = (arr * 32767).astype(np.int16)
            sound = pygame.sndarray.make_sound(arr)
            sound.play()
            
        except Exception as e:
            logging.error(f"Audio alert failed: {e}")
    
    def reset_alert(self) -> None:
        """Reset alert state"""
        self.alert_active = False


class DataLogger:
    """Logs detection data and events"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.log_file = config.get("logging.log_file", "drowsiness_log.csv")
        self.enabled = config.get("logging.enabled", True)
        self._init_log_file()
    
    def _init_log_file(self) -> None:
        """Initialize CSV log file with headers"""
        if not self.enabled:
            return
        
        try:
            if not os.path.exists(self.log_file):
                with open(self.log_file, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'timestamp', 'status', 'left_ear', 'right_ear', 
                        'face_count', 'lighting_quality', 'alert_triggered'
                    ])
        except Exception as e:
            logging.error(f"Failed to initialize log file: {e}")
    
    def log_detection(self, status: str, left_ear: float, right_ear: float, 
                     face_count: int, lighting_quality: float, alert_triggered: bool) -> None:
        """Log detection event"""
        if not self.enabled:
            return
        
        try:
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    status,
                    round(left_ear, 4),
                    round(right_ear, 4),
                    face_count,
                    round(lighting_quality, 2),
                    alert_triggered
                ])
        except Exception as e:
            logging.error(f"Failed to log detection data: {e}")


class CalibrationSystem:
    """Handles user-specific calibration"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.is_calibrating = False
        self.calibration_data = []
        self.baseline_ear = None
        self.calibration_complete = False
    
    def start_calibration(self) -> None:
        """Start calibration process"""
        self.is_calibrating = True
        self.calibration_data = []
        self.calibration_complete = False
        logging.info("Starting user calibration...")
    
    def add_calibration_sample(self, left_ear: float, right_ear: float) -> bool:
        """Add calibration sample and return True if calibration complete"""
        if not self.is_calibrating:
            return False
        
        avg_ear = (left_ear + right_ear) / 2
        self.calibration_data.append(avg_ear)
        
        required_frames = self.config.get("calibration.calibration_frames", 100)
        
        if len(self.calibration_data) >= required_frames:
            self._complete_calibration()
            return True
        
        return False
    
    def _complete_calibration(self) -> None:
        """Complete calibration and update thresholds"""
        if not self.calibration_data:
            return
        
        # Calculate baseline EAR (normal awake state)
        self.baseline_ear = np.mean(self.calibration_data)
        adjustment = self.config.get("calibration.baseline_adjustment", 0.02)
        
        # Update thresholds based on baseline
        new_drowsy_threshold = max(0.15, self.baseline_ear - adjustment)
        new_awake_threshold = max(0.20, self.baseline_ear + adjustment)
        
        self.config.update("detection.ear_thresholds.drowsy", new_drowsy_threshold)
        self.config.update("detection.ear_thresholds.awake", new_awake_threshold)
        
        self.is_calibrating = False
        self.calibration_complete = True
        
        logging.info(f"Calibration complete. Baseline EAR: {self.baseline_ear:.3f}")
        logging.info(f"New thresholds - Awake: {new_awake_threshold:.3f}, Drowsy: {new_drowsy_threshold:.3f}")
    
    def get_calibration_progress(self) -> float:
        """Get calibration progress as percentage"""
        if not self.is_calibrating:
            return 100.0 if self.calibration_complete else 0.0
        
        required_frames = self.config.get("calibration.calibration_frames", 100)
        return min(100.0, (len(self.calibration_data) / required_frames) * 100)


def setup_logging(config: ConfigManager) -> None:
    """Setup logging configuration"""
    log_level = getattr(logging, config.get("logging.log_level", "INFO").upper())
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('drowsiness_detection.log'),
            logging.StreamHandler()
        ]
    )


def compute_distance(ptA: np.ndarray, ptB: np.ndarray) -> float:
    """Compute Euclidean distance between two points"""
    return np.linalg.norm(ptA - ptB)


def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """Calculate Eye Aspect Ratio for given eye landmarks"""
    try:
        # Vertical distances
        A = compute_distance(eye_landmarks[1], eye_landmarks[5])
        B = compute_distance(eye_landmarks[2], eye_landmarks[4])
        
        # Horizontal distance
        C = compute_distance(eye_landmarks[0], eye_landmarks[3])
        
        # Calculate EAR
        if C == 0:
            return 0.0
        
        ear = (A + B) / (2.0 * C)
        return ear
    except (IndexError, ZeroDivisionError):
        return 0.0


def check_lighting_quality(frame: np.ndarray) -> float:
    """Check lighting quality of the frame"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def validate_face_landmarks(landmarks: np.ndarray) -> bool:
    """Validate if face landmarks are properly detected"""
    if landmarks is None or len(landmarks) != 68:
        return False
    
    # Check if eye landmarks are reasonable
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    
    # Basic validation - eyes should have some width
    left_width = np.max(left_eye[:, 0]) - np.min(left_eye[:, 0])
    right_width = np.max(right_eye[:, 0]) - np.min(right_eye[:, 0])
    
    return left_width > 5 and right_width > 5


def draw_alert_overlay(frame: np.ndarray, alert_type: str, message: str) -> np.ndarray:
    """Draw alert overlay on frame"""
    overlay = frame.copy()
    height, width = frame.shape[:2]
    
    # Create semi-transparent overlay
    if alert_type == "sleeping":
        color = (0, 0, 255)  # Red
        alpha = 0.3
    elif alert_type == "drowsy":
        color = (0, 165, 255)  # Orange
        alpha = 0.2
    else:
        return frame
    
    cv2.rectangle(overlay, (0, 0), (width, height), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Add text
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
    text_x = (width - text_size[0]) // 2
    text_y = height // 2
    
    cv2.putText(frame, message, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    return frame
