"""
Configuration module for Vision-Talk.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""
    
    # ============================================================================
    # PATHS
    # ============================================================================
    
    BASE_DIR = Path(__file__).parent
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    DOWNLOAD_FOLDER = BASE_DIR / "downloads"
    RECORDINGS_FOLDER = BASE_DIR / "recordings"
    CHROMA_DB_PATH = BASE_DIR / "chroma_db"
    
    # ============================================================================
    # AI MODELS (Paths from .env)
    # ============================================================================
    
    EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL_PATH', '')
    RERANKING_MODEL = os.environ.get('RERANKING_MODEL_PATH', '')
    
    # Model names (hardcoded - not in .env)
    GEMINI_MODEL = "models/gemini-3-flash-preview"
    MOONDREAM_MODEL = "Moondream-3-Preview"
    
    NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
    NEMOTRON_MODEL = "nvidia/nemotron-nano-12b-v2-vl"
    LLAMA_90B_VISION_MODEL = "meta/llama-3.2-90b-vision-instruct"
    LLAMA_11B_VISION_MODEL = "meta/llama-3.2-11b-vision-instruct"
    
  
    # ============================================================================
    # EMAIL (SMTP) - From .env
    # ============================================================================
    
    SMTP_SERVER = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
    SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
    SMTP_EMAIL = os.environ.get('SMTP_EMAIL', '')
    SMTP_PASSWORD = os.environ.get('SMTP_PASSWORD', '')
    
    # ============================================================================
    # VIDEO PROCESSING
    # ============================================================================
    
    FRAME_INTERVAL = 5
    COLLECTION_NAME = "vision_talk_videos"
    MAX_CONTENT_LENGTH = None
    
    # ============================================================================
    # SEARCH & Q&A
    # ============================================================================
    
    QA_MAX_SEGMENTS = 15
    RERANKING_MULTIPLIER = 3
    
    # ============================================================================
    # REAL-TIME PROCESSING
    # ============================================================================
    
    REALTIME_MAX_QUEUE_SIZE = 5
    REALTIME_MAX_BUFFER_SIZE = 3
    
    # ============================================================================
    # DIRECTORY MANAGEMENT
    # ============================================================================
    
    def __init__(self):
        """Initialize configuration and create required directories."""
        self._create_directories()
        self._clean_download_folder()
    
    def _create_directories(self):
        """Create all required directories if they don't exist."""
        self.UPLOAD_FOLDER.mkdir(exist_ok=True)
        self.DOWNLOAD_FOLDER.mkdir(exist_ok=True)
        self.RECORDINGS_FOLDER.mkdir(exist_ok=True)
        self.CHROMA_DB_PATH.mkdir(exist_ok=True)
    
    def _clean_download_folder(self):
        """Clean the download folder to prevent file accumulation."""
        try:
            for file in self.DOWNLOAD_FOLDER.glob("*"):
                if file.is_file():
                    file.unlink()
        except Exception as e:
            print(f"Could not clean download folder: {e}")