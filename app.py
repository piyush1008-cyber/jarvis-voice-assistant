import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import os
import cv2
import streamlit as st
import numpy as np
from PIL import Image
from datetime import datetime

# Import local engines
from emotion_detector import detect_emotion, ContinuousEmotionTracker
from rag_engine import LocalRAGEngine
from assistant import (
    record_audio, 
    transcribe_audio, 
    query_ollama, 
    stream_query_ollama,
    format_jarvis_prompt, 
    speak
)
import time

# Page configuration
st.set_page_config(
    page_title="Jarvis-AI | Multimodal Voice Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# PROFESSIONAL UI STYLING
# ==========================================
st.markdown("""
<style>
    /* ===== IMPORT FONTS ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ===== GLOBAL RESET & BASE ===== */
    .stApp {
        background: linear-gradient(165deg, #0a0e1a 0%, #0d1225 35%, #111833 70%, #0f1529 100%);
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit elements for clean look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    header[data-testid="stHeader"] {
        background: rgba(10, 14, 26, 0.85);
        backdrop-filter: blur(20px);
        border-bottom: 1px solid rgba(99, 102, 241, 0.1);
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.5); }
    ::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99, 102, 241, 0.5); }

    /* ===== TYPOGRAPHY ===== */
    h1, h2, h3, h4, h5, h6, p, label, span, div {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    h1, h2, h3 { color: #f1f5f9 !important; }

    /* ===== HERO HEADER ===== */
    .hero-container {
        position: relative;
        padding: 1.5rem 0 1rem 0;
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 900;
        letter-spacing: -0.03em;
        line-height: 1.1;
        background: linear-gradient(135deg, #818cf8 0%, #6366f1 30%, #a78bfa 60%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        font-weight: 400;
        color: #64748b;
        letter-spacing: 0.02em;
        margin-top: 4px;
    }

    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .badge-online {
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.25);
    }

    .badge-offline {
        background: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.25);
    }

    .badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }

    .badge-dot-green {
        background: #34d399;
        box-shadow: 0 0 6px rgba(52, 211, 153, 0.6);
        animation: dot-pulse 2s infinite;
    }

    .badge-dot-red {
        background: #f87171;
        box-shadow: 0 0 6px rgba(248, 113, 113, 0.6);
    }

    @keyframes dot-pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 6px rgba(52, 211, 153, 0.6); }
        50% { opacity: 0.6; box-shadow: 0 0 12px rgba(52, 211, 153, 0.9); }
    }

    /* ===== DIVIDER ===== */
    .gradient-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(99, 102, 241, 0.3) 20%, rgba(167, 139, 250, 0.4) 50%, rgba(99, 102, 241, 0.3) 80%, transparent 100%);
        margin: 0.8rem 0 1.2rem 0;
    }

    /* ===== GLASS CARD SYSTEM ===== */
    .glass-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.6) 0%, rgba(30, 41, 59, 0.4) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(148, 163, 184, 0.08);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }

    .glass-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(167, 139, 250, 0.3), transparent);
    }

    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.2);
        transform: translateY(-1px);
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.08);
    }

    /* ===== SECTION HEADERS ===== */
    .section-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 0.8rem;
        padding-bottom: 0.5rem;
    }

    .section-icon {
        width: 32px;
        height: 32px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
    }

    .section-icon-purple { background: rgba(99, 102, 241, 0.15); }
    .section-icon-emerald { background: rgba(16, 185, 129, 0.15); }
    .section-icon-amber { background: rgba(245, 158, 11, 0.15); }
    .section-icon-rose { background: rgba(244, 63, 94, 0.15); }

    .section-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748b;
    }

    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0;
        line-height: 1.2;
    }

    /* ===== EMOTION STATUS ===== */
    .emotion-card {
        text-align: center;
        padding: 1rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.7), rgba(30, 41, 59, 0.5));
        border: 1px solid rgba(148, 163, 184, 0.08);
        position: relative;
        overflow: hidden;
    }

    .emotion-label {
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 4px;
    }

    .emotion-value {
        font-size: 1.6rem;
        font-weight: 800;
        margin: 2px 0;
        letter-spacing: -0.02em;
    }

    .emotion-indicator {
        width: 100%;
        height: 3px;
        border-radius: 2px;
        margin-top: 8px;
        opacity: 0.6;
    }

    /* ===== RAG DOCUMENT STATUS ===== */
    .rag-card {
        padding: 0.8rem 1rem;
        border-radius: 12px;
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 0.8rem;
    }

    .rag-active {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.2);
    }

    .rag-inactive {
        background: rgba(245, 158, 11, 0.06);
        border: 1px solid rgba(245, 158, 11, 0.15);
    }

    .rag-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
        flex-shrink: 0;
    }

    .rag-icon-active { background: rgba(16, 185, 129, 0.15); }
    .rag-icon-inactive { background: rgba(245, 158, 11, 0.12); }

    .rag-text-label {
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #64748b;
        margin: 0;
        line-height: 1;
    }

    .rag-text-value {
        font-size: 0.85rem;
        font-weight: 600;
        margin: 2px 0 0 0;
        line-height: 1.2;
    }

    /* ===== VOICE BUTTON ===== */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.01em !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.45) !important;
        background: linear-gradient(135deg, #4338ca 0%, #4f46e5 50%, #6d28d9 100%) !important;
    }

    .stButton > button:active {
        transform: translateY(0px) !important;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.3) !important;
    }

    /* ===== CHAT SYSTEM ===== */
    .chat-container {
        max-height: 420px;
        overflow-y: auto;
        padding-right: 4px;
    }

    .message-bubble {
        padding: 0.9rem 1.1rem;
        border-radius: 16px;
        margin-bottom: 0.65rem;
        line-height: 1.6;
        position: relative;
        animation: fadeIn 0.4s ease;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .msg-user {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(79, 70, 229, 0.08) 100%);
        border: 1px solid rgba(99, 102, 241, 0.15);
        margin-left: 1.5rem;
        border-bottom-right-radius: 4px;
    }

    .msg-jarvis {
        background: linear-gradient(135deg, rgba(167, 139, 250, 0.08) 0%, rgba(139, 92, 246, 0.06) 100%);
        border: 1px solid rgba(167, 139, 250, 0.12);
        margin-right: 1.5rem;
        border-bottom-left-radius: 4px;
    }

    .msg-header {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
    }

    .msg-avatar {
        width: 22px;
        height: 22px;
        border-radius: 7px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        flex-shrink: 0;
    }

    .msg-avatar-user { background: rgba(99, 102, 241, 0.2); }
    .msg-avatar-jarvis { background: rgba(167, 139, 250, 0.2); }

    .msg-name {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .msg-name-user { color: #818cf8; }
    .msg-name-jarvis { color: #c084fc; }

    .msg-emotion-tag {
        font-size: 0.6rem;
        font-weight: 600;
        padding: 1px 8px;
        border-radius: 10px;
        background: rgba(99, 102, 241, 0.1);
        color: #a5b4fc;
        letter-spacing: 0.03em;
    }

    .msg-content {
        font-size: 0.88rem;
        font-weight: 400;
        color: #cbd5e1;
        line-height: 1.65;
    }

    /* ===== EMPTY STATE ===== */
    .empty-state {
        text-align: center;
        padding: 2.5rem 1rem;
    }

    .empty-icon {
        font-size: 2.5rem;
        margin-bottom: 0.8rem;
        opacity: 0.4;
    }

    .empty-text {
        font-size: 0.85rem;
        color: #475569;
        font-weight: 500;
        line-height: 1.5;
    }

    /* ===== LISTENING PULSE ===== */
    .pulse-container {
        text-align: center;
        padding: 1rem;
        border-radius: 14px;
        margin: 0.5rem 0;
        animation: breathe 2s infinite ease-in-out;
    }

    .pulse-listening {
        background: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }

    .pulse-analyzing {
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.2);
    }

    .pulse-generating {
        background: rgba(167, 139, 250, 0.08);
        border: 1px solid rgba(167, 139, 250, 0.2);
    }

    .pulse-text {
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }

    @keyframes breathe {
        0%, 100% { opacity: 0.7; }
        50% { opacity: 1; }
    }

    /* ===== CAMERA PLACEHOLDER ===== */
    .cam-placeholder {
        text-align: center;
        padding: 2rem 1rem;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.5);
        border: 1px dashed rgba(100, 116, 139, 0.25);
    }

    .cam-placeholder-icon { font-size: 1.8rem; opacity: 0.3; margin-bottom: 0.5rem; }
    .cam-placeholder-text { font-size: 0.8rem; color: #475569; font-weight: 500; }

    /* ===== FILE UPLOADER STYLING ===== */
    .stFileUploader > div > div {
        border-radius: 12px !important;
        border-color: rgba(100, 116, 139, 0.2) !important;
    }

    /* ===== TOGGLE STYLING ===== */
    .stToggle > label {
        color: #94a3b8 !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
    }

    /* ===== INSTRUCTION TEXT ===== */
    .instruction-text {
        font-size: 0.78rem;
        color: #475569;
        font-weight: 400;
        line-height: 1.5;
        margin-top: 6px;
    }

    /* ===== FOOTER ===== */
    .footer-bar {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
        margin-top: 1.5rem;
        border-top: 1px solid rgba(100, 116, 139, 0.1);
    }

    .footer-text {
        font-size: 0.65rem;
        color: #334155;
        font-weight: 500;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# INITIALIZE SESSION STATE
# ==========================================
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = LocalRAGEngine()
if 'pdf_name' not in st.session_state:
    st.session_state.pdf_name = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'current_emotion' not in st.session_state:
    st.session_state.current_emotion = "Neutral"
if 'emotion_tracker' not in st.session_state:
    st.session_state.emotion_tracker = None
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False

# ==========================================
# HEADER SECTION
# ==========================================
col_header, col_spacer, col_badges = st.columns([4, 1, 2])

with col_header:
    st.markdown('<div class="hero-container">', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Jarvis-AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Multimodal Voice Intelligence with Emotion-Aware Document RAG</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_badges:
    # Ollama health check (cached for 30 seconds to avoid delay on every rerun)
    @st.cache_data(ttl=30)
    def check_ollama():
        try:
            import requests
            res = requests.get("http://localhost:11434/", timeout=0.5)
            return True
        except Exception:
            return False
    
    ollama_online = check_ollama()
    if ollama_online:
        ollama_badge = '<span class="hero-badge badge-online"><span class="badge-dot badge-dot-green"></span> LLM ENGINE ACTIVE</span>'
    else:
        ollama_badge = '<span class="hero-badge badge-offline"><span class="badge-dot badge-dot-red"></span> LLM ENGINE OFFLINE</span>'

    st.markdown(f"""
    <div style="text-align: right; margin-top: 1.2rem;">
        {ollama_badge}
        <div style="font-size: 0.6rem; color: #334155; margin-top: 6px; letter-spacing: 0.05em; text-transform: uppercase;">
            Ollama &bull; LLaMA 3.2 &bull; CUDA
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# ==========================================
# MAIN LAYOUT: LEFT + RIGHT
# ==========================================
col_left, col_gap, col_right = st.columns([1, 0.05, 1.8])

# ==========================================
# LEFT COLUMN: PERCEPTION PANEL
# ==========================================
with col_left:
    # --- CAMERA SECTION ---
    st.markdown("""
    <div class="section-header">
        <div class="section-icon section-icon-rose">📷</div>
        <div>
            <div class="section-label">Computer Vision</div>
            <div class="section-title">Live Emotion Tracking</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    run_cam = st.toggle("Enable Real-Time Camera", value=st.session_state.camera_active)

    camera_placeholder = st.empty()
    emotion_status_placeholder = st.empty()
    emotion_bars_placeholder = st.empty()

    # Handle camera toggle state changes
    if run_cam and not st.session_state.camera_active:
        # User just turned ON the camera
        st.session_state.camera_active = True
        tracker = ContinuousEmotionTracker(camera_index=0, analysis_interval=0.8)
        tracker.start()
        st.session_state.emotion_tracker = tracker
    elif not run_cam and st.session_state.camera_active:
        # User just turned OFF the camera
        st.session_state.camera_active = False
        if st.session_state.emotion_tracker is not None:
            st.session_state.emotion_tracker.stop()
            st.session_state.emotion_tracker = None

    if run_cam and st.session_state.emotion_tracker is not None:
        tracker = st.session_state.emotion_tracker
        
        # Get latest frame and emotion from background thread
        rgb_frame = tracker.get_frame_rgb()
        live_emotion = tracker.get_emotion()
        emotion_scores = tracker.get_emotion_scores()
        
        # Update session state with live emotion
        st.session_state.current_emotion = live_emotion
        
        if rgb_frame is not None:
            camera_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        
        # Show emotion probability bars if available
        if emotion_scores:
            sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
            bars_html = '<div style="margin-top: 0.5rem;">'
            bar_colors = {
                "happy": "#10b981", "sad": "#3b82f6", "angry": "#ef4444",
                "fear": "#8b5cf6", "surprise": "#ec4899", "neutral": "#6b7280",
                "disgust": "#f59e0b"
            }
            for emo_name, emo_val in sorted_emotions[:4]:
                color = bar_colors.get(emo_name, "#6b7280")
                pct = min(emo_val, 100)
                bars_html += f'''
                <div style="display: flex; align-items: center; margin-bottom: 4px; gap: 8px;">
                    <div style="width: 65px; font-size: 0.65rem; font-weight: 600; color: #94a3b8; text-transform: capitalize;">{emo_name}</div>
                    <div style="flex: 1; height: 6px; background: rgba(30,41,59,0.6); border-radius: 3px; overflow: hidden;">
                        <div style="width: {pct}%; height: 100%; background: {color}; border-radius: 3px; transition: width 0.3s;"></div>
                    </div>
                    <div style="width: 38px; font-size: 0.6rem; font-weight: 600; color: #64748b; text-align: right;">{pct:.1f}%</div>
                </div>'''
            bars_html += '</div>'
            emotion_bars_placeholder.markdown(bars_html, unsafe_allow_html=True)
        
        # Auto-refresh camera feed — ONLY if not processing a query
        # Uses st.fragment if available, otherwise manual refresh button
        if not st.session_state.is_processing:
            # Add a small refresh button instead of aggressive auto-rerun
            # The background thread ALWAYS tracks emotion even without refresh
            col_ref1, col_ref2 = st.columns([1, 1])
            with col_ref1:
                if st.button("🔄 Refresh Feed", key="refresh_cam", use_container_width=True):
                    st.rerun()
            with col_ref2:
                st.markdown(f'<div style="font-size:0.7rem; color:#64748b; padding-top:10px;">Emotion updates live in background</div>', unsafe_allow_html=True)
    else:
        camera_placeholder.markdown("""
        <div class="cam-placeholder">
            <div class="cam-placeholder-icon">🎥</div>
            <div class="cam-placeholder-text">Toggle camera above to activate<br>real-time facial expression analysis</div>
        </div>
        """, unsafe_allow_html=True)

    # Emotion status card
    color_map = {
        "Happy": ("#10b981", "😊"),
        "Sad": ("#3b82f6", "😢"),
        "Angry": ("#ef4444", "😠"),
        "Fear": ("#8b5cf6", "😨"),
        "Surprise": ("#ec4899", "😲"),
        "Neutral": ("#6b7280", "😐"),
        "Disgust": ("#f59e0b", "🤢")
    }

    emotion = st.session_state.current_emotion
    em_color, em_emoji = color_map.get(emotion, ("#6b7280", "😐"))

    emotion_status_placeholder.markdown(f"""
    <div class="emotion-card" style="border-left: 4px solid {em_color};">
        <div class="emotion-label">Detected Emotion</div>
        <div class="emotion-value" style="color: {em_color};">{em_emoji} {emotion}</div>
        <div class="emotion-indicator" style="background: {em_color};"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # --- RAG DOCUMENT SECTION ---
    st.markdown("""
    <div class="section-header">
        <div class="section-icon section-icon-emerald">📄</div>
        <div>
            <div class="section-label">Knowledge Base</div>
            <div class="section-title">PDF Document (RAG)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload Document / Syllabus PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file is not None:
        if st.session_state.pdf_name != uploaded_file.name:
            with st.spinner("Indexing PDF sections locally..."):
                success = st.session_state.rag_engine.process_pdf(uploaded_file)
                if success:
                    st.session_state.pdf_name = uploaded_file.name
                    st.success(f"Indexed: {uploaded_file.name}")
                else:
                    st.error("Failed to parse or index PDF file.")

    if st.session_state.pdf_name:
        st.markdown(f"""
        <div class="rag-card rag-active">
            <div class="rag-icon rag-icon-active">📗</div>
            <div>
                <div class="rag-text-label">Active Document</div>
                <div class="rag-text-value" style="color: #34d399;">{st.session_state.pdf_name}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="rag-card rag-inactive">
            <div class="rag-icon rag-icon-inactive">📂</div>
            <div>
                <div class="rag-text-label">No Document Loaded</div>
                <div class="rag-text-value" style="color: #fbbf24;">Upload a PDF to enable grounded Q&A</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# RIGHT COLUMN: CONVERSATION PANEL
# ==========================================
with col_right:
    # --- VOICE & INTERACTIVE CONTROL ---
    col_trans_header, col_clear = st.columns([3, 1])
    with col_trans_header:
        st.markdown("""
        <div class="section-header">
            <div class="section-icon section-icon-purple">🎙️</div>
            <div>
                <div class="section-label">Multimodal Command Center</div>
                <div class="section-title">Communicate with Jarvis</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_clear:
        if st.session_state.chat_history:
            if st.button("🗑️ Reset Chat", help="Clear conversation history and memory"):
                st.session_state.chat_history = []
                st.rerun()

    # Tabs for Voice vs Text input for maximum versatility
    tab_voice, tab_text = st.tabs(["🎤 Voice Command", "⌨️ Text Prompt"])

    pending_query = None
    
    with tab_voice:
        col_btn, col_info = st.columns([1.2, 2])
        recording_active = False
        with col_btn:
            if st.button("🎤 Talk to Jarvis", use_container_width=True, key="btn_talk"):
                recording_active = True
        with col_info:
            st.markdown("""
            <div class="instruction-text">
                Records your speech, fuses your facial emotion with indexed PDF knowledge, and replies verbally in real time.
            </div>
            """, unsafe_allow_html=True)

        if recording_active:
            st.session_state.is_processing = True
            pulse_ph = st.empty()
            pulse_ph.markdown("""
            <div class="pulse-container pulse-listening">
                <div class="pulse-text" style="color: #f87171;">🔴 Jarvis is listening... Speak clearly.</div>
            </div>
            """, unsafe_allow_html=True)

            record_success = record_audio(duration=6)

            if record_success:
                pulse_ph.markdown("""
                <div class="pulse-container pulse-analyzing">
                    <div class="pulse-text" style="color: #818cf8;">⚡ Transcribing audio and searching knowledge base...</div>
                </div>
                """, unsafe_allow_html=True)

                transcribed_text = transcribe_audio()
                pulse_ph.empty()
                if transcribed_text.strip():
                    pending_query = transcribed_text.strip()
                else:
                    st.warning("Jarvis couldn't understand any audio. Try speaking closer to the microphone.")
                    speak("I'm sorry, I couldn't hear you clearly. Could you please try again?")
            else:
                pulse_ph.empty()
                st.error("Failed to record audio from microphone.")

    with tab_text:
        with st.form(key="text_query_form", clear_on_submit=True):
            col_input, col_sub = st.columns([4, 1])
            with col_input:
                typed_query = st.text_input(
                    "Ask anything or query your uploaded document:",
                    placeholder="e.g. What are the key concepts in this syllabus?",
                    label_visibility="collapsed"
                )
            with col_sub:
                submit_text = st.form_submit_button("Send ➔", use_container_width=True)
            if submit_text and typed_query.strip():
                pending_query = typed_query.strip()

    # --- PROCESS QUERY WITH STREAMING & MULTI-TURN MEMORY ---
    if pending_query:
        st.session_state.is_processing = True
        
        # 1. Retrieve RAG Document Context
        context = None
        if st.session_state.pdf_name:
            results = st.session_state.rag_engine.search(pending_query, top_k=2)
            if results:
                context = "\n---\n".join([r['text'] for r in results])

        # 2. Capture Current Emotion (live from tracker if running)
        if st.session_state.emotion_tracker is not None:
            current_emotion = st.session_state.emotion_tracker.get_emotion()
            st.session_state.current_emotion = current_emotion
        else:
            current_emotion = st.session_state.current_emotion

        # 3. Construct Multi-turn Prompt with Past Conversation History
        prompt = format_jarvis_prompt(
            question=pending_query,
            emotion=current_emotion,
            context=context,
            chat_history=st.session_state.chat_history
        )

        # 4. Add User Message to History immediately
        st.session_state.chat_history.append({
            "role": "user",
            "text": pending_query,
            "emotion": current_emotion
        })

        # 5. Live Stream Jarvis Response Token by Token
        live_stream_placeholder = st.empty()
        full_response = ""
        
        for token in stream_query_ollama(prompt):
            full_response += token
            live_stream_placeholder.markdown(f"""
            <div class="message-bubble msg-jarvis">
                <div class="msg-header">
                    <div class="msg-avatar msg-avatar-jarvis">🤖</div>
                    <span class="msg-name msg-name-jarvis">Jarvis</span>
                </div>
                <div class="msg-content">{full_response} <span style="color:#a78bfa; animation: blink 1s infinite;">▌</span></div>
            </div>
            """, unsafe_allow_html=True)

        # 6. Save Complete Response & Clear Live Placeholder
        live_stream_placeholder.empty()
        st.session_state.chat_history.append({
            "role": "jarvis",
            "text": full_response.strip()
        })

        # 7. Asynchronous Audio Vocalization
        speak(full_response.strip())
        st.session_state.is_processing = False
        st.rerun()

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    # --- CHAT TRANSCRIPT ---
    st.markdown("""
    <div class="section-header">
        <div class="section-icon section-icon-amber">💬</div>
        <div>
            <div class="section-label">Memory Stream</div>
            <div class="section-title">Conversation History</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.chat_history:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🤖</div>
            <div class="empty-text">
                No conversations yet.<br>
                Click <strong>"Talk to Jarvis"</strong> to start a voice interaction.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                emotion_tag = f'<span class="msg-emotion-tag">{msg.get("emotion", "Neutral")}</span>'
                st.markdown(f"""
                <div class="message-bubble msg-user">
                    <div class="msg-header">
                        <div class="msg-avatar msg-avatar-user">👤</div>
                        <span class="msg-name msg-name-user">You</span>
                        {emotion_tag}
                    </div>
                    <div class="msg-content">{msg['text']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="message-bubble msg-jarvis">
                    <div class="msg-header">
                        <div class="msg-avatar msg-avatar-jarvis">🤖</div>
                        <span class="msg-name msg-name-jarvis">Jarvis</span>
                    </div>
                    <div class="msg-content">{msg['text']}</div>
                </div>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# FOOTER
# ==========================================
st.markdown("""
<div class="footer-bar">
    <div class="footer-text">Jarvis-AI &bull; Edge-Native Multimodal Assistant &bull; Powered by LLaMA 3.2 + Sentence-BERT + DeepFace &bull; Zero Cloud Dependencies</div>
</div>
""", unsafe_allow_html=True)
