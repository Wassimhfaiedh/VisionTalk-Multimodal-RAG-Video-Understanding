"""
Unified model loading utilities for Vision-Talk.
Single source of truth for all model loading logic.
"""

from typing import Optional, Tuple


# Model name to internal type mapping
MODEL_TYPE_MAP = {
    'Gemini Flash 3': 'gemini',
    'Moondream': 'moondream',
    'NeMoVision': 'nemotron',
    'Llama 90B Vision': 'llama90b',
    'Llama 11B Vision': 'llama11b',
}

# Internal type to display name mapping
DISPLAY_NAMES = {
    'gemini': 'Gemini Flash 3',
    'moondream': 'Moondream',
    'nemotron': 'NeMoVision',
    'llama90b': 'Llama 90B Vision',
    'llama11b': 'Llama 11B Vision',
}

# Models that require NVIDIA API key
NVIDIA_MODELS = {'nemotron', 'llama90b', 'llama11b'}

# Models that support Q&A
QA_SUPPORTED = {'gemini', 'nemotron', 'llama90b', 'llama11b'}

# Display names for stats
STATS_DISPLAY_NAMES = {
    'gemini': 'Gemini',
    'moondream': 'Moondream',
    'nemotron': 'NeMoVision',
    'llama90b': 'Llama 90B Vision',
    'llama11b': 'Llama 11B Vision',
}


def get_model_type(model_name: str) -> str:
    """Convert display name to internal model type."""
    return MODEL_TYPE_MAP.get(model_name, '')


def get_display_name(model_type: str) -> str:
    """Convert internal model type to display name."""
    return DISPLAY_NAMES.get(model_type, model_type)


def get_stats_display_name(model_type: str) -> str:
    """Get display name for statistics."""
    return STATS_DISPLAY_NAMES.get(model_type, model_type or 'Unknown')


def is_nvidia_model(model_type: str) -> bool:
    """Check if model requires NVIDIA API key."""
    return model_type in NVIDIA_MODELS


def supports_qa(model_type: str) -> bool:
    """Check if model supports Q&A."""
    return model_type in QA_SUPPORTED


def load_model_by_display_name(
    analyzer,
    model_name: str,
    api_key: Optional[str] = None,
    nvidia_api_key: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """
    Load a model by its display name.
    
    Args:
        analyzer: VideoWatcher or RealTimeAnalyzer instance
        model_name: Display name (e.g., 'Gemini Flash 3')
        api_key: API key for Gemini/Moondream
        nvidia_api_key: NVIDIA API key for NVIDIA models
    
    Returns:
        (success, error_message)
    """
    model_type = get_model_type(model_name)
    
    if not model_type:
        return False, f"Unknown model: {model_name}"
    
    return load_model_by_type(analyzer, model_type, api_key, nvidia_api_key)


def load_model_by_type(
    analyzer,
    model_type: str,
    api_key: Optional[str] = None,
    nvidia_api_key: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """
    Load a model by its internal type.
    
    Args:
        analyzer: VideoWatcher or RealTimeAnalyzer instance
        model_type: Internal model type (e.g., 'gemini', 'nemotron')
        api_key: API key for Gemini/Moondream
        nvidia_api_key: NVIDIA API key for NVIDIA models
    
    Returns:
        (success, error_message)
    """
    if model_type == 'gemini':
        if not api_key:
            return False, "Gemini API key is required"
        return analyzer.load_gemini_model(api_key), None
    
    elif model_type == 'moondream':
        if not api_key:
            return False, "Moondream API key is required"
        return analyzer.load_moondream_model(api_key), None
    
    elif model_type in NVIDIA_MODELS:
        if not nvidia_api_key:
            return False, f"NVIDIA API key is required for {get_display_name(model_type)}"
        return analyzer.load_nvidia_model(model_type, nvidia_api_key), None
    
    return False, f"Unknown model type: {model_type}"