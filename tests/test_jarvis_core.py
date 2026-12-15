import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

# Ensure repository root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_hardware_stubs():
    """Install lightweight module stubs when headless audio/camera drivers are absent."""
    stub_names = [
        "cv2",
        "deepface",
        "pyttsx3",
        "sounddevice",
        "scipy",
        "scipy.io",
        "scipy.io.wavfile",
        "speech_recognition",
        "sentence_transformers",
    ]
    for name in stub_names:
        if name not in sys.modules:
            sys.modules[name] = MagicMock()


_install_hardware_stubs()

import assistant
import emotion_detector
from rag_engine import LocalRAGEngine


def test_format_jarvis_prompt_with_history_and_rag_context():
    history = [
        {"role": "user", "text": "Hi Jarvis"},
        {"role": "assistant", "text": "Hello! How can I assist?"},
    ]
    prompt = assistant.format_jarvis_prompt(
        question="Summarize section 2",
        emotion="Happy",
        context="Section 2 covers cosine similarity vector indexing.",
        chat_history=history,
    )

    assert "detected emotional state is 'Happy'" in prompt
    assert "User: Hi Jarvis" in prompt
    assert "Jarvis: Hello! How can I assist?" in prompt
    assert "cosine similarity vector indexing" in prompt
    assert 'User\'s Question: "Summarize section 2"' in prompt


def test_stream_query_ollama_parses_ndjson_tokens():
    ndjson_lines = [
        json.dumps({"response": "Hello ", "done": False}).encode("utf-8"),
        json.dumps({"response": "world!", "done": True}).encode("utf-8"),
    ]
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.iter_lines.return_value = ndjson_lines

    with patch.object(assistant.requests, "post", return_value=mock_resp):
        reply = assistant.query_ollama("Test prompt")

    assert reply == "Hello world!"


def test_stream_query_ollama_handles_connection_error():
    with patch.object(
        assistant.requests,
        "post",
        side_effect=assistant.requests.exceptions.ConnectionError("offline"),
    ):
        reply = assistant.query_ollama("Test prompt")

    assert "Cannot connect to Ollama" in reply


def test_rag_engine_cosine_similarity_ranking():
    engine = LocalRAGEngine.__new__(LocalRAGEngine)
    engine.chunks = [
        "Distributed Redis token bucket rate limiting.",
        "Cosine similarity ranks dense sentence embeddings.",
        "Spring Boot JPA relational student portal.",
    ]
    engine.embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    mock_encoder = MagicMock()
    mock_encoder.encode.return_value = np.array([[0.05, 0.98, 0.02]], dtype=float)
    engine.model = mock_encoder

    results = engine.search("How does vector similarity work?", top_k=2)
    assert len(results) == 2
    assert results[0]["text"] == "Cosine similarity ranks dense sentence embeddings."
    assert results[0]["score"] > results[1]["score"]


def test_emotion_tracker_defaults_safely():
    tracker = emotion_detector.ContinuousEmotionTracker()
    assert tracker.get_emotion() == "Neutral"
    assert tracker.get_emotion_scores() == {}
    assert tracker.get_frame_rgb() is None
