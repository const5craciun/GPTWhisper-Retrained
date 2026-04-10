from dataclasses import dataclass
from typing import Optional

@dataclass
class EvaluationConfig:
    """Configuration for ASR model evaluation"""
    base_model_path: str = "openai/whisper-small"
    finetuned_model_path: str = "cbc/whisper-small-ftspeech"
    num_samples: Optional[int] = None  # None means evaluate all samples
    language: str = "da"
    task: str = "transcribe"
    save_plot_path: str = "asr_analysis.png"
    dataset_name: str = "mozilla-foundation/common_voice_15_0"
    dataset_config: str = "da"
    dataset_split: str = "test"
    batch_size: int = 16  # Add batch processing
    max_audio_length: float = 30.0  # Add maximum audio length in seconds

def get_model_name(model_path: str) -> str:
    """Get a clean model name for display purposes"""
    return model_path.split('/')[-1]
