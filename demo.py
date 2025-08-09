#!/usr/bin/env python3
"""
Demo script for Enhanced Drowsiness Detection System
Demonstrates all major capabilities of the enhanced system
"""
import os
import sys
import time
import logging
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhanced_detection import EnhancedDrowsinessDetector
from enhanced_video import VideoProcessor
from enhanced_photo import PhotoProcessor
from utils import ConfigManager, setup_logging


def demo_photo_analysis():
    """Demo photo analysis capabilities"""
    print("\n" + "="*60)
    print("📸 PHOTO ANALYSIS DEMO")
    print("="*60)
    
    processor = PhotoProcessor()
    
    # Check for test images
    test_images = ["p1.jpg", "p2.jpg", "p3.jpg"]
    available_images = [img for img in test_images if os.path.exists(img)]
    
    if not available_images:
        print("❌ No test images found. Please ensure p1.jpg, p2.jpg, or p3.jpg exist in the current directory.")
        return
    
    for image_path in available_images:
        print(f"\n🔍 Analyzing {image_path}...")
        
        result = processor.process_image(
            image_path=image_path,
            output_path=f"demo_output_{image_path}",
            save_report=True,
            show_result=False  # Don't show window in demo
        )
        
        if result['success']:
            print(f"✅ Analysis complete!")
            print(f"   Quality: {result['quality_metrics']['quality_rating']}")
            print(f"   Faces detected: {len(result['face_analyses'])}")
            
            for i, analysis in enumerate(result['face_analyses']):
                status = analysis['drowsiness']['status']
                confidence = analysis['drowsiness']['confidence']
                ear = analysis['drowsiness']['avg_ear']
                print(f"   Face {i}: {status} (EAR: {ear:.3f}, Confidence: {confidence:.2f})")
        else:
            print(f"❌ Failed: {result.get('error', 'Unknown error')}")


def demo_video_analysis():
    """Demo video analysis capabilities"""
    print("\n" + "="*60)
    print("🎥 VIDEO ANALYSIS DEMO")
    print("="*60)
    
    processor = VideoProcessor()
    
    test_video = "v1.mp4"
    if not os.path.exists(test_video):
        print(f"❌ Test video {test_video} not found. Skipping video demo.")
        return
    
    print(f"🔍 Analyzing {test_video}...")
    print("   Note: This will process the video without preview window")
    
    result = processor.process_video(
        video_path=test_video,
        output_path="demo_output_video.mp4",
        show_preview=False,  # Don't show window in demo
        save_report=True
    )
    
    if result['success']:
        print(f"✅ Video analysis complete!")
        stats = result['statistics']
        print(f"   Processing time: {result['processing_time']:.2f} seconds")
        print(f"   Total frames: {stats['total_frames']}")
        print(f"   Processed frames: {stats['processed_frames']}")
        print(f"   Faces detected: {stats['faces_detected']}")
        print(f"   Drowsy detections: {stats['drowsy_detections']}")
        print(f"   Sleeping detections: {stats['sleeping_detections']}")
        
        report = result['analysis_report']
        if 'detection_summary' in report:
            summary = report['detection_summary']
            print(f"   Alert rate: {summary.get('alert_rate', 0)*100:.1f}%")
    else:
        print(f"❌ Failed: {result.get('error', 'Unknown error')}")


def demo_configuration():
    """Demo configuration system"""
    print("\n" + "="*60)
    print("⚙️ CONFIGURATION DEMO")
    print("="*60)
    
    config = ConfigManager()
    
    print("📋 Current Configuration:")
    print(f"   EAR Thresholds:")
    print(f"     Awake: {config.get('detection.ear_thresholds.awake')}")
    print(f"     Drowsy: {config.get('detection.ear_thresholds.drowsy')}")
    print(f"     Sleeping: {config.get('detection.ear_thresholds.sleeping')}")
    
    print(f"   Alert Settings:")
    print(f"     Audio enabled: {config.get('alerts.audio_enabled')}")
    print(f"     Visual enabled: {config.get('alerts.visual_enabled')}")
    print(f"     Cooldown: {config.get('alerts.alert_cooldown')}s")
    
    print(f"   Performance:")
    print(f"     Frame skip: {config.get('performance.frame_skip')}")
    print(f"     Max faces: {config.get('performance.max_faces')}")
    print(f"     Show landmarks: {config.get('performance.show_landmarks')}")
    
    print(f"   Logging:")
    print(f"     Enabled: {config.get('logging.enabled')}")
    print(f"     Log file: {config.get('logging.log_file')}")
    
    # Demo configuration update
    print("\n🔧 Testing configuration update...")
    original_value = config.get('alerts.alert_cooldown')
    config.update('alerts.alert_cooldown', 3.0)
    new_value = config.get('alerts.alert_cooldown')
    print(f"   Updated alert cooldown: {original_value} → {new_value}")
    
    # Restore original value
    config.update('alerts.alert_cooldown', original_value)
    print(f"   Restored to original value: {config.get('alerts.alert_cooldown')}")


def demo_realtime_capabilities():
    """Demo real-time capabilities (without actually running)"""
    print("\n" + "="*60)
    print("📹 REAL-TIME DETECTION CAPABILITIES")
    print("="*60)
    
    print("🎯 Real-time detection features:")
    print("   ✅ Multi-face tracking with individual IDs")
    print("   ✅ Automatic calibration system")
    print("   ✅ Audio and visual alerts")
    print("   ✅ Performance optimization with frame skipping")
    print("   ✅ Quality checks (lighting, pose, etc.)")
    print("   ✅ Real-time data logging")
    print("   ✅ Interactive controls (ESC, c, r, d keys)")
    
    print("\n🎮 Controls available in real-time mode:")
    print("   ESC - Exit application")
    print("   c   - Start manual calibration")
    print("   r   - Reset alerts")
    print("   d   - Toggle debug information")
    
    print("\n💡 To run real-time detection:")
    print("   python enhanced_detection.py")
    print("   python enhanced_detection.py --camera 1")
    print("   python enhanced_detection.py --calibrate")


def demo_system_validation():
    """Validate system components"""
    print("\n" + "="*60)
    print("🔧 SYSTEM VALIDATION")
    print("="*60)
    
    # Check required files
    required_files = [
        "shape_predictor_68_face_landmarks.dat",
        "config.json",
        "utils.py",
        "enhanced_detection.py",
        "enhanced_video.py",
        "enhanced_photo.py"
    ]
    
    print("📁 Checking required files:")
    all_files_present = True
    for file_path in required_files:
        exists = os.path.exists(file_path)
        status = "✅" if exists else "❌"
        print(f"   {status} {file_path}")
        if not exists:
            all_files_present = False
    
    # Check dependencies
    print("\n📦 Checking dependencies:")
    dependencies = [
        ("cv2", "opencv-python"),
        ("dlib", "dlib"),
        ("numpy", "numpy"),
        ("pygame", "pygame"),
        ("imutils", "imutils")
    ]
    
    all_deps_available = True
    for module_name, package_name in dependencies:
        try:
            __import__(module_name)
            print(f"   ✅ {package_name}")
        except ImportError:
            print(f"   ❌ {package_name} - Run: pip install {package_name}")
            all_deps_available = False
    
    # Overall status
    print(f"\n🎯 System Status:")
    if all_files_present and all_deps_available:
        print("   ✅ System ready for operation!")
    else:
        print("   ❌ System not ready. Please install missing dependencies and files.")
    
    return all_files_present and all_deps_available


def main():
    """Run the complete demo"""
    print("🚀 Enhanced Drowsiness Detection System - Demo")
    print("="*60)
    print("This demo showcases all the enhanced features and fixes")
    print("implemented in the new drowsiness detection system.")
    
    # Setup logging for demo
    setup_logging(ConfigManager())
    
    # Validate system first
    if not demo_system_validation():
        print("\n❌ Cannot proceed with demo due to missing dependencies or files.")
        print("Please run: pip install -r requirements.txt")
        return 1
    
    # Run demos
    demo_configuration()
    demo_photo_analysis()
    demo_video_analysis()
    demo_realtime_capabilities()
    
    # Summary
    print("\n" + "="*60)
    print("🎉 DEMO COMPLETE")
    print("="*60)
    print("✅ All major system components have been demonstrated!")
    print("\n📝 Generated demo files:")
    
    # List generated files
    demo_files = [
        "demo_output_p1.jpg", "demo_output_p2.jpg", "demo_output_p3.jpg",
        "demo_output_video.mp4",
        "p1_analysis_report.json", "p2_analysis_report.json", "p3_analysis_report.json",
        "v1_analysis_report.json",
        "drowsiness_log.csv",
        "drowsiness_detection.log"
    ]
    
    for file_path in demo_files:
        if os.path.exists(file_path):
            print(f"   📄 {file_path}")
    
    print("\n🔗 Next steps:")
    print("   1. Review the generated analysis reports")
    print("   2. Try real-time detection: python enhanced_detection.py")
    print("   3. Process your own images/videos using the enhanced modules")
    print("   4. Customize config.json for your specific needs")
    print("   5. Read the README.md for detailed usage instructions")
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        logging.exception("Demo failed")
        sys.exit(1)
