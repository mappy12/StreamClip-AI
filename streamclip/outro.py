from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .media import check_stop, probe, render
from .settings import AppError
from .storage import check_source, file_lock, key, local_source, read_json, source_signature, write_json


VERSION = 1
EXTENSIONS = ('.mp4', '.mov', '.mkv')


@dataclass(frozen=True)
class SeriesOutro:
    path: Path
    name: str
    digest: str
    duration: float
    video_index: int
    has_audio: bool
    signature: dict

    @property
    def cache_options(self):
        return ['series-outro', VERSION, self.digest]


def load_outro(job):
    metadata = job.directory / 'series-outro.json'
    if not job.is_series or not metadata.is_file():
        return None
    saved = read_json(metadata)
    if not re.fullmatch(r'[0-9a-f]{64}', saved['digest']) or saved['extension'] not in EXTENSIONS:
        raise AppError('Не удалось открыть настройки концовки серии.')
    path = job.directory / 'outro' / (saved['digest'] + saved['extension'])
    signature = {**saved['signature'], 'path': str(path)}
    try:
        check_source(signature)
    except AppError as exc:
        raise AppError('Файл концовки недоступен или изменился. Загрузите концовку заново.') from exc
    return SeriesOutro(path, saved['name'], saved['digest'], saved['duration'],
                       saved['video_index'], saved['has_audio'], signature)


def save_outro(settings, job, upload, stop=None):
    if not job.is_series:
        raise AppError('Общая концовка доступна в «Ышортс».')
    source = local_source(upload, settings, for_subtitles=True)
    signature = source_signature(source)
    extension = source.suffix.lower()
    directory = job.directory / 'outro'
    with file_lock(job.directory / '.lock'):
        directory.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='upload-', dir=directory) as scratch:
            temp = Path(scratch) / ('outro' + extension)
            digest = sha256()
            with source.open('rb') as original, temp.open('wb') as copy:
                while chunk := original.read(1024 * 1024):
                    check_stop(stop)
                    digest.update(chunk)
                    copy.write(chunk)
            check_source(signature)
            info = probe(temp, stop)
            check_stop(stop)
            fingerprint = digest.hexdigest()
            target = directory / (fingerprint + extension)
            copied = source_signature(temp)
            existing = source_signature(target) if target.is_file() else None
            if existing is not None and (existing['size'], existing['sample']) == (copied['size'], copied['sample']):
                copied = existing
            else:
                temp.replace(target)
            copied.pop('path')
        write_json(job.directory / 'series-outro.json',
                   {'name': source.name, 'extension': extension, 'digest': fingerprint, 'duration': info.duration,
                    'video_index': info.video_index, 'has_audio': bool(info.audio), 'signature': copied})
        return load_outro(job)


def remove_outro(job):
    if not job.is_series:
        raise AppError('Общая концовка доступна в «Ышортс».')
    with file_lock(job.directory / '.lock'):
        (job.directory / 'series-outro.json').unlink(missing_ok=True)


def render_outro(outro, dimensions, encoder, *, thumbnail, with_audio, stop):
    check_source(outro.signature)
    directory = outro.path.parent

    def target(codec):
        suffix = key([*outro.cache_options, dimensions, codec, thumbnail, with_audio])
        return directory / f'render-{suffix}.mp4'

    path = target(encoder)
    if path.is_file():
        return path, encoder
    with TemporaryDirectory(prefix='render-', dir=directory) as scratch:
        temp = Path(scratch) / 'outro.mp4'
        codec = render(outro.path, temp, start=0, end=outro.duration, video_index=outro.video_index,
                       audio_track=0 if outro.has_audio else None, dimensions=dimensions, layout='fit',
                       words=(), subtitles=False, font='', encoder=encoder, signature=outro.signature,
                       preview=thumbnail, stop=stop, pad_video=True, silent_audio=with_audio and not outro.has_audio)
        path = target(codec)
        temp.replace(path)
    return path, codec
