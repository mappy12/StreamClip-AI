from dataclasses import dataclass
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('large-v3', 'turbo', 'medium', 'small', 'base', 'tiny')
OLLAMA_MODEL = 'qwen3:4b'
VISION_MODEL = 'qwen3-vl:4b-instruct'
RECORDING_TYPES = {'stream': 'Стрим', 'film': 'Фильм'}
LOW_VRAM_WHISPER_MODEL = 'medium'


class AppError(RuntimeError):
    pass


class Stopped(AppError):
    pass


@dataclass(frozen=True)
class Settings:
    root: Path
    whisper_model: str
    device: str
    audio_track: int
    chunk_seconds: int
    minimum: int
    maximum: int
    score: int
    limit: int
    encoder: str
    layout: str
    port: int
    ollama_port: int
    ollama_timeout: int
    font: str
    visual_analysis: bool = False
    low_vram: bool = False
    series_port: int = 7861
    series_ollama_port: int = 11435

    @property
    def work(self):
        return self.root / 'work'

    @property
    def exports(self):
        return self.root / 'exports'

    @property
    def previews(self):
        return self.work / 'previews'


def load_settings(path=ROOT / 'config.toml'):
    try:
        with path.open('rb') as file:
            data = tomllib.load(file)
        settings = Settings(ROOT, **data)
        ports = (settings.port, settings.ollama_port, settings.series_port, settings.series_ollama_port)
        if not (all(type(value) is int and 1 <= value <= 65535 for value in ports)
                and settings.ollama_port != settings.port
                and type(settings.chunk_seconds) is int and 30 <= settings.chunk_seconds <= 900
                and type(settings.ollama_timeout) is int and 5 <= settings.ollama_timeout <= 3600
                and isinstance(settings.font, str) and re.fullmatch(r'[\w .-]{1,48}', settings.font)):
            raise ValueError('проверьте порты, chunk_seconds, ollama_timeout и font')
        AnalysisOptions.from_settings(settings)
        if settings.encoder not in ('auto', 'cpu') or settings.layout not in ('fit', 'crop'):
            raise ValueError('проверьте encoder и layout')
        return settings
    except (OSError, ValueError, TypeError) as exc:
        raise AppError(f'Ошибка в {path}: {exc}') from exc


@dataclass(frozen=True)
class AnalysisOptions:
    whisper_model: str
    device: str
    audio_track: int
    minimum: int
    maximum: int
    score: int
    limit: int
    visual_analysis: bool = False
    fast_vision: bool = False
    recording_type: str = 'stream'
    low_vram: bool = False

    def __post_init__(self):
        if self.whisper_model not in MODELS or self.device not in ('auto', 'cuda', 'cpu'):
            raise AppError('Выберите модель Whisper и устройство из списка.')
        limits = ((self.audio_track, 0, 99), (self.minimum, 3, 120), (self.maximum, 3, 180),
                  (self.score, 0, 100), (self.limit, 1, 500))
        if any(type(value) is not int or not low <= value <= high for value, low, high in limits):
            raise AppError('Проверьте номер аудиодорожки, длительности, оценку и лимит клипов.')
        if self.minimum > self.maximum:
            raise AppError('Минимальная длительность должна быть не больше максимальной.')
        if type(self.visual_analysis) is not bool:
            raise AppError('Укажите, нужно ли анализировать картинку.')
        if type(self.fast_vision) is not bool or (self.fast_vision and not self.visual_analysis):
            raise AppError('Быстрый режим требует анализа картинки.')
        if self.recording_type not in RECORDING_TYPES:
            raise AppError('Выберите тип записи: стрим или фильм.')
        if type(self.low_vram) is not bool:
            raise AppError('Укажите, нужен ли профиль на 8 ГБ видеопамяти.')

    @property
    def effective_whisper_model(self):
        if self.low_vram and self.whisper_model in ('large-v3', 'turbo'):
            return LOW_VRAM_WHISPER_MODEL
        return self.whisper_model

    @property
    def speech_language(self):
        return 'ru' if self.recording_type == 'stream' else None

    @classmethod
    def from_settings(cls, settings):
        return cls(settings.whisper_model, settings.device, settings.audio_track, settings.minimum,
                   settings.maximum, settings.score, settings.limit, settings.visual_analysis,
                   low_vram=settings.low_vram)
