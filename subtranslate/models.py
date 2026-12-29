"""Data models for video subtitle extraction, editing, and translation."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator


ExtractionMode = Literal["speech", "ocr", "hybrid"]
SegmentSource = Literal["speech", "ocr", "hybrid", "manual"]
SpeechEngine = Literal["whisper", "whisper+gemini", "gemini-audio"]
TranslatorEngine = Literal[
    "gemini-auto",
    "gemini-free-auto",
    "gemini-3.5-flash-lite",
    "nllb-600m",
    "nllb-1.3b",
    "ollama",
    "none",
]
WhisperModelSize = Literal["auto", "tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]
ExportVariant = Literal["translated", "bilingual", "original"]
ContentRating = Literal["normal", "suggestive", "nsfw", "violence"]


class VisualSceneCue(BaseModel):
    """Visual analysis of a sampled video keyframe or standalone image."""

    timestamp: float = Field(default=0.0, ge=0.0)
    time_label: str = "00:00.0"
    description: str = ""
    rating: ContentRating = "normal"


class VisualAnalysisResult(BaseModel):
    """Structured Gemini Vision analysis covering both normal and mature/NSFW visual content."""

    media_type: Literal["image", "video"] = "video"
    content_rating: ContentRating = "normal"
    rating_label_th: str = "เนื้อหาทั่วไป (Normal)"
    is_nsfw: bool = False
    safety_tags: list[str] = Field(default_factory=list)
    scene_summary: str = ""
    characters: str = ""
    pronoun_and_tone_guide: str = ""
    on_screen_text: str = ""
    sampled_frames: int = 0
    timeline_scenes: list[VisualSceneCue] = Field(default_factory=list)
    model_used: str = ""


class WordTiming(BaseModel):
    """Exact timing metadata for a single transcribed word or token."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float = 1.0


class SubtitleSegment(BaseModel):
    """Single timestamped subtitle cue with original and translated text."""

    id: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    translated_text: str = ""
    source: SegmentSource = "speech"
    confidence: float = 1.0
    detected_lang: str = ""
    words: list[WordTiming] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_valid_range(self) -> "SubtitleSegment":
        if self.end < self.start:
            self.end = round(self.start + 0.1, 3)
        self.start = round(max(0.0, self.start), 3)
        self.end = round(max(self.start, self.end), 3)
        return self


class ROI(BaseModel):
    """Normalized region of interest (0.0..1.0) for hardsub OCR scanning."""

    x1: float = Field(default=0.04, ge=0.0, le=1.0)
    y1: float = Field(default=0.72, ge=0.0, le=1.0)
    x2: float = Field(default=0.96, ge=0.0, le=1.0)
    y2: float = Field(default=0.98, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ROI":
        if not (0.0 <= self.x1 < self.x2 <= 1.0):
            raise ValueError(f"Invalid horizontal ROI bounds: x1={self.x1}, x2={self.x2}")
        if not (0.0 <= self.y1 < self.y2 <= 1.0):
            raise ValueError(f"Invalid vertical ROI bounds: y1={self.y1}, y2={self.y2}")
        return self

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width - 2, int(round(self.x1 * width))))
        py1 = max(0, min(height - 2, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2


class ProcessOptions(BaseModel):
    """User configuration for extraction, Gemini Vision scene analysis, and translation."""

    mode: ExtractionMode = "hybrid"
    source_lang: str = "auto"
    target_lang: str = "th"
    speech_engine: SpeechEngine = "whisper"
    vocal_enhance: bool = True
    whisper_model: WhisperModelSize = "base"
    translator_engine: TranslatorEngine = "nllb-600m"
    gemini_model: str = "auto"
    gemini_api_key: str = ""
    visual_analysis: bool = True
    vision_max_frames: int = Field(default=6, ge=1, le=16)
    ollama_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    roi: ROI = Field(default_factory=ROI)
    ocr_fps: float = Field(default=5.0, ge=1.0, le=30.0)
    ocr_engine: Literal["auto", "rapidocr", "tesseract"] = "auto"
    max_segment_duration: float = Field(default=5.5, ge=1.0, le=15.0)
    min_segment_duration: float = Field(default=0.65, ge=0.15, le=3.0)
    bilingual: bool = False
    opaque_box: bool = False
    glossary: dict[str, str] = Field(default_factory=dict)


class SubtitleProject(BaseModel):
    """Complete project state persisted to disk and served to the Web UI."""

    project_id: str
    video_filename: str
    video_path: str
    duration: float = 0.0
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    has_audio: bool = True
    detected_lang: str = ""
    target_lang: str = "th"
    mode: ExtractionMode = "hybrid"
    segments: list[SubtitleSegment] = Field(default_factory=list)
    options: ProcessOptions = Field(default_factory=ProcessOptions)
    burned_video_path: str | None = None
    speech_model_used: str = ""
    translator_model_used: str = ""
    vision_model_used: str = ""
    story_summary: str = ""
    visual_analysis: VisualAnalysisResult | None = None
    created_at: str = ""
    updated_at: str = ""


class JobStatus(BaseModel):
    """Live background task status for UI progress polling."""

    state: Literal["idle", "queued", "running", "completed", "error"] = "idle"
    stage: str = ""
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    message: str = ""
    error: str | None = None
