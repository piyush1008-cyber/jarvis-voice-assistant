import sys
import os
import cv2
import time
import threading
import logging

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Suppress TensorFlow logging warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception as e:
    print(f"DeepFace fallback active: {e}")
    DEEPFACE_AVAILABLE = False

def detect_emotion(frame):
    """
    Analyzes the given image frame and returns the dominant emotion.
    Returns:
        dominant_emotion (str): Capitalized dominant emotion (e.g., 'Happy', 'Neutral').
        full_result (dict): Complete raw analysis output or error details.
    """
    if not DEEPFACE_AVAILABLE:
        return "Neutral", {"dominant_emotion": "Neutral", "message": "DeepFace not installed"}

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        dominant = result.get('dominant_emotion', 'neutral')
        return dominant.capitalize(), result
    except Exception as e:
        return "Neutral", {"dominant_emotion": "neutral", "error": str(e)}


class ContinuousEmotionTracker:
    """
    Background thread that keeps the camera open and continuously
    runs DeepFace emotion detection every ~1 second.
    
    - self.current_emotion: always holds the latest detected emotion string
    - self.current_frame: always holds the latest BGR frame (for display)
    - self.emotion_scores: holds the full emotion probability dict
    - self.running: controls the loop
    """
    def __init__(self, camera_index=0, analysis_interval=1.0):
        self.camera_index = camera_index
        self.analysis_interval = analysis_interval  # seconds between DeepFace calls
        
        self.current_emotion = "Neutral"
        self.emotion_scores = {}
        self.current_frame = None
        self.running = False
        self._thread = None
        self._lock = threading.Lock()
        self._cap = None
    
    def start(self):
        """Start the background camera + emotion detection loop."""
        if self.running:
            return  # Already running
        self.running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        print("[EmotionTracker] Background thread started.")
    
    def stop(self):
        """Stop the background loop and release camera."""
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        print("[EmotionTracker] Background thread stopped.")
    
    def get_emotion(self):
        """Thread-safe read of current emotion."""
        with self._lock:
            return self.current_emotion
    
    def get_emotion_scores(self):
        """Thread-safe read of full emotion probability scores."""
        with self._lock:
            return dict(self.emotion_scores) if self.emotion_scores else {}
    
    def get_frame_rgb(self):
        """Thread-safe read of latest camera frame as RGB numpy array."""
        with self._lock:
            if self.current_frame is not None:
                return cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            return None
    
    def _run_loop(self):
        """Main background loop: capture frames, run DeepFace periodically."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            print("[EmotionTracker] ERROR: Cannot open camera.")
            self.running = False
            return
        
        # Skip initial dark frames (auto-exposure calibration)
        for _ in range(8):
            self._cap.grab()
        
        last_analysis_time = 0
        
        while self.running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            
            # Mirror the frame for natural selfie view
            frame = cv2.flip(frame, 1)
            
            # Always update the display frame (fast, every loop ~30fps)
            with self._lock:
                self.current_frame = frame.copy()
            
            # Run DeepFace analysis at the configured interval
            now = time.time()
            if now - last_analysis_time >= self.analysis_interval:
                last_analysis_time = now
                try:
                    emotion_str, result = detect_emotion(frame)
                    with self._lock:
                        self.current_emotion = emotion_str
                        if isinstance(result, dict) and 'emotion' in result:
                            self.emotion_scores = result['emotion']
                except Exception as e:
                    print(f"[EmotionTracker] Analysis error: {e}")
            
            # Small sleep to prevent CPU hogging (~30 FPS capture rate)
            time.sleep(0.033)
        
        # Cleanup
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        print("[EmotionTracker] Camera released.")
