"""
Video analysis module for uploaded files.
Inherits from BaseVideoAnalyzer for common logic.
Supports Gemini, Moondream, and NVIDIA Multimodal LLMs.
"""

import cv2
import time
from typing import List, Dict, Optional, Callable
from pathlib import Path
import gc

from modules.base_analyzer import BaseVideoAnalyzer
from utils.model_loader import load_model_by_display_name, get_stats_display_name, supports_qa


class VideoWatcher(BaseVideoAnalyzer):
    """Analyzer for uploaded videos."""

    def __init__(self, config):
        """Initialize with configuration."""
        super().__init__(config, mode='watcher')

    # ============================================================================
    # MODEL LOADING (with NVIDIA support)
    # ============================================================================

    def load_model_by_name(self, model_name: str, api_key: str = None, nvidia_api_key: str = None) -> bool:
        """
        Load model by display name.
        
        Args:
            model_name: 'Gemini Flash 3', 'Moondream', 'NeMoVision', 'Llama 90B Vision', 'Llama 11B Vision'
            api_key: API key for Gemini or Moondream
            nvidia_api_key: NVIDIA API key for NeMoVision/Llama models
        
        Returns:
            True if successful
        """
        success, error = load_model_by_display_name(self, model_name, api_key, nvidia_api_key)
        if error:
            print(f"❌ {error}")
        return success


    # ============================================================================
    # Q&A METHOD 
    # ============================================================================

    def answer_question(self, question: str, context_data: Dict) -> Dict:
        """
        Answer a question using the loaded multimodal LLM.
        Delegates to base class implementation.
        """
        return super().answer_question(question, context_data)