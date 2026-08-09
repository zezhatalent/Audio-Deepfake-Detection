import numpy as np
import threading
import time
from collections import deque
from app.classifier import AudioDeepfakeClassifier


class RealTimePipeline:
    """Near-real-time audio deepfake detection pipeline"""

    def __init__(self, classifier, window_size=3.0, step_size=1.0, sample_rate=16000):
        self.classifier = classifier
        self.window_size = window_size
        self.step_size = step_size
        self.sample_rate = sample_rate
        self.window_samples = int(window_size * sample_rate)
        self.step_samples = int(step_size * sample_rate)

        self.buffer = deque(maxlen=self.window_samples)
        self.predictions = deque(maxlen=50)  # Keep last 50 predictions
        self.running = False
        self.lock = threading.Lock()

    def add_audio(self, audio_chunk):
        """Add audio chunk to buffer"""
        with self.lock:
            self.buffer.extend(audio_chunk)

    def get_window(self):
        """Get current window from buffer"""
        with self.lock:
            if len(self.buffer) < self.window_samples:
                return None
            # Take last window_samples
            window = np.array(list(self.buffer)[-self.window_samples:])
            return window

    def process_window(self, window):
        """Process a single window and return prediction"""
        # Extract features
        from app.feature_extractor import extract_features
        mel_spec = extract_features(waveform=window, sample_rate=self.sample_rate)

        # Predict
        result = self.classifier.predict(mel_spec)
        return result

    def run_inference(self):
        """Run inference on current buffer"""
        window = self.get_window()
        if window is None:
            return None

        result = self.process_window(window)
        with self.lock:
            self.predictions.append({
                'timestamp': time.time(),
                'result': result
            })
        return result

    def get_risk_score(self):
        """Get aggregated risk score from recent predictions"""
        if not self.predictions:
            return 0.0, "UNKNOWN", 0.0

        with self.lock:
            recent = list(self.predictions)[-10:]  # Last 10 predictions

        fake_count = sum(1 for p in recent if p['result']['class'] == 1)
        risk_score = fake_count / len(recent)

        # Get most recent prediction
        latest = recent[-1]['result']
        status = latest['label']
        confidence = latest['confidence']

        return risk_score, status, confidence

    def get_prediction_history(self):
        """Get recent prediction history"""
        with self.lock:
            return list(self.predictions)[-20:]


class RollingWindowAnalyzer:
    """Analyze rolling window predictions for stability"""

    def __init__(self, window_size=10, threshold=0.5):
        self.window_size = window_size
        self.threshold = threshold
        self.predictions = deque(maxlen=window_size)

    def add_prediction(self, is_fake):
        self.predictions.append(is_fake)

    def get_stability(self):
        """Get stability of recent predictions (0-1)"""
        if len(self.predictions) < 3:
            return 0.0
        return 1.0 - np.std(list(self.predictions))

    def is_stable_fake(self):
        """Check if we have stable fake detection"""
        if len(self.predictions) < self.window_size:
            return False
        fake_ratio = sum(self.predictions) / len(self.predictions)
        return fake_ratio >= self.threshold and self.get_stability() > 0.7


if __name__ == "__main__":
    # Demo usage
    print("Real-time pipeline demo")

    # Create a dummy classifier for testing
    class DummyClassifier:
        def predict(self, x):
            return {'class': np.random.randint(0, 2), 'confidence': 0.9, 'label': 'FAKE'}

    clf = DummyClassifier()
    pipeline = RealTimePipeline(clf)

    # Simulate audio stream
    for i in range(20):
        audio_chunk = np.random.randn(1600)  # 0.1 seconds at 16kHz
        pipeline.add_audio(audio_chunk)

        if i % 3 == 0:
            result = pipeline.run_inference()
            if result:
                print(f"Step {i}: {result['label']} (conf: {result['confidence']:.2f})")

    risk_score, status, conf = pipeline.get_risk_score()
    print(f"\nFinal risk score: {risk_score:.2f}, status: {status}")