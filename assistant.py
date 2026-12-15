import os
import requests
import pyttsx3
import threading
import sounddevice as sd
from scipy.io import wavfile
import speech_recognition as sr

# Local Ollama endpoint
OLLAMA_URL = "http://localhost:11434/api/generate"

def run_tts(text):
    """
    Initializes pyttsx3 and speaks the given text.
    Runs inside a separate thread to prevent blocking the UI.
    """
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 175) # Set speech speed
        
        # Look for a male voice (Jarvis style)
        voices = engine.getProperty('voices')
        if voices:
            # Typically voices[0] is male (David/default), voices[1] is female (Zira)
            engine.setProperty('voice', voices[0].id)
            
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Text-to-Speech Error: {e}")

def speak(text):
    """
    Wrapper to run TTS asynchronously in a background thread.
    """
    t = threading.Thread(target=run_tts, args=(text,))
    t.start()

def record_audio(duration=6, sample_rate=16000, filename="temp_query.wav"):
    """
    Records audio from the default microphone using sounddevice.
    Avoids PyAudio dependency issues on Windows.
    """
    try:
        print(f"Recording voice for {duration} seconds...")
        # Record mono channel 16-bit audio
        recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
        sd.wait() # Wait until recording is completed
        print("Recording complete.")
        
        # Save recording to WAV file
        wavfile.write(filename, sample_rate, recording)
        return True
    except Exception as e:
        print(f"Audio Recording Error: {e}")
        return False

def transcribe_audio(filename="temp_query.wav"):
    """
    Transcribes the recorded WAV file using SpeechRecognition (Google Web Speech API).
    """
    if not os.path.exists(filename):
        return ""
        
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(filename) as source:
            # Adjust for ambient noise and record
            audio_data = recognizer.record(source)
            print("Transcribing audio...")
            text = recognizer.recognize_google(audio_data)
            return text
    except sr.UnknownValueError:
        print("Speech recognition could not understand audio.")
        return ""
    except sr.RequestError as e:
        print(f"Speech recognition service error: {e}")
        return ""
    except Exception as e:
        print(f"Transcription Error: {e}")
        return ""

import json

def stream_query_ollama(prompt_text, model_name="llama3.2"):
    """
    Streams response tokens from local Ollama server in real-time.
    Yields string tokens one by one as generated.
    """
    payload = {
        "model": model_name,
        "prompt": prompt_text,
        "stream": True
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120)
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line.decode('utf-8'))
                    token = chunk.get('response', '')
                    yield token
                    if chunk.get('done', False):
                        break
        else:
            yield f"Error connecting to Ollama: Code {response.status_code}"
    except requests.exceptions.ConnectionError:
        yield "Error: Cannot connect to Ollama. Make sure Ollama is running (`ollama serve`)."
    except Exception as e:
        yield f"Error communicating with Ollama: {str(e)}"

def query_ollama(prompt_text, model_name="llama3.2"):
    """
    Sends a query prompt to local Ollama server running Llama-3.2 (synchronous).
    """
    tokens = []
    for token in stream_query_ollama(prompt_text, model_name):
        tokens.append(token)
    return "".join(tokens).strip()

def format_jarvis_prompt(question, emotion, context=None, chat_history=None):
    """
    Constructs an intelligent multimodal prompt for Llama-3.2 incorporating:
    - Current User Question
    - Real-Time Detected Emotion
    - PDF Document Context (RAG)
    - Multi-Turn Conversational Memory (Past turns)
    """
    prompt = "You are Jarvis, an advanced, highly intelligent multimodal AI companion inspired by sci-fi.\n"
    prompt += f"System State: User's detected emotional state is '{emotion}'.\n\n"
    
    # 1. Multi-turn Conversational Memory
    if chat_history and len(chat_history) > 0:
        prompt += "Recent Conversation History:\n"
        # Include up to the last 4 messages for context
        recent_history = chat_history[-4:]
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Jarvis"
            prompt += f"{role}: {msg['text']}\n"
        prompt += "\n"
        
    # 2. PDF Document Context (RAG)
    if context:
        prompt += f"""Retrieved Knowledge Context from Uploaded Document:
---
{context}
---
Instructions:
1. Prioritize and ground your answer in the provided document context.
2. If the context does not contain the answer, answer from your knowledge base while mentioning that the document doesn't specify.
3. Keep your response concise, insightful, and natural (2 to 4 sentences), perfectly tuned for vocal delivery.
4. Adapt your tone empathetically to the user's emotion ({emotion}):
   - If Sad/Fear: Be encouraging, supportive, and reassuring.
   - If Angry: Be calm, concise, and respectful.
   - If Happy/Surprise: Be enthusiastic, energetic, and engaging.
   - If Neutral: Be sharp, objective, and intellectually poised.

User's Question: "{question}"
Jarvis:"""
    else:
        prompt += f"""Instructions:
1. Provide a clever, helpful, and articulate answer (2 to 3 sentences), ideal for voice playback.
2. Adapt your tone empathetically to the user's emotion ({emotion}):
   - If Sad/Fear: Be warm, encouraging, and supportive.
   - If Angry: Be calm, polite, and direct.
   - If Happy/Surprise: Be bright, enthusiastic, and conversational.
   - If Neutral: Be crisp, clear, and professional.

User's Question: "{question}"
Jarvis:"""
    return prompt
