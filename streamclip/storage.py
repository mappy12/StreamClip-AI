from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

from .settings import AppError


LOG = logging.getLogger(__name__)


def read_json(path):
    with path.open(encoding='utf-8') as file:
        return json.load(file)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                                         encoding='utf-8', delete=False) as file:
            temp = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def key(value):
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode('ascii')).hexdigest()[:24]


def local_source(raw, settings, *, for_subtitles=False):
    extensions = ('.mp4', '.mov', '.mkv') if for_subtitles else ('.mp4', '.mkv')
    formats = '/'.join(ext.lstrip('.').upper() for ext in extensions)
    if not raw or not str(raw).strip():
        raise AppError(f'Выберите {formats} или укажите путь к файлу.')
    path = Path(str(raw).strip().strip('"')).expanduser()
    if is_network_path(path):
        raise AppError('Выберите файл на локальном диске.')
    try:
        path = path.resolve(strict=True)
    except (OSError, ValueError, RuntimeError) as exc:
        raise AppError('Исходный файл не найден или недоступен.') from exc
    if is_network_path(path):
        raise AppError('Выберите файл на локальном диске.')
    internal = (settings.previews, settings.work / 'jobs')
    if not for_subtitles:
        internal += (settings.exports,)
    if not path.is_file() or path.suffix.lower() not in extensions:
        raise AppError(f'Поддерживаются локальные файлы {formats}.')
    if any(path.is_relative_to(folder.resolve()) for folder in internal):
        raise AppError('Выберите исходник вне папок кэша и экспорта.')
    return path


def is_network_path(path):
    return os.name == 'nt' and (
        path.drive.startswith('\\') or (path.anchor and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4)
    )


def source_signature(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as file:
        digest.update(file.read(1024 * 1024))
        if before.st_size > 1024 * 1024:
            file.seek(max(0, before.st_size - 1024 * 1024))
            digest.update(file.read(1024 * 1024))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise AppError('Файл ещё меняется. Дождитесь завершения записи.')
    return {'path': str(path), 'size': after.st_size, 'mtime_ns': after.st_mtime_ns, 'sample': digest.hexdigest()}


def check_source(signature):
    path = Path(signature['path'])
    try:
        stat = path.stat()
    except OSError as exc:
        raise AppError('Исходник перемещён или недоступен.') from exc
    if (stat.st_size, stat.st_mtime_ns) != (signature['size'], signature['mtime_ns']):
        raise AppError('Исходник изменился. Создайте задачу для новой версии файла.')


@contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as file:
        file.seek(0, os.SEEK_END)
        if file.tell() == 0:
            file.write(b'\0')
            file.flush()
        file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AppError('Задача уже выполняется в другом экземпляре StreamClip AI.') from exc
        yield


@dataclass(frozen=True)
class Job:
    directory: Path
    meta: dict

    @property
    def id(self):
        return self.directory.name

    @property
    def is_series(self):
        return 'series_target' in self.meta

    @property
    def is_recap(self):
        return 'recap_minutes' in self.meta

    @property
    def is_quick(self):
        return self.meta.get('quick_short', False)

    @property
    def source(self):
        return Path(self.meta['source']['path'])

    @property
    def duration(self):
        return self.meta['duration']

    @property
    def transcript_dir(self):
        return self.directory.parent.parent / 'transcripts' / self.meta['transcript_id']

    @property
    def candidates_path(self):
        return self.directory / 'candidates.json'

    def candidates(self):
        return read_json(self.candidates_path) if self.candidates_path.exists() else []

    def state(self):
        path = self.directory / 'progress.json'
        return read_json(path) if path.exists() else {'phase': 'created', 'done': 0, 'total': 1}

    def progress(self, phase, done, total, message):
        write_json(self.directory / 'progress.json', {'phase': phase, 'done': done,
                                                     'total': total, 'message': message})


def load_job(settings, identifier):
    if not isinstance(identifier, str) or not re.fullmatch('[0-9a-f]{24}', identifier):
        raise AppError('Выберите сохранённую задачу.')
    path = settings.work / 'jobs' / identifier
    if not (path / 'job.json').is_file():
        raise AppError('Сохранённая задача не найдена.')
    return Job(path, read_json(path / 'job.json'))


def stored_jobs(settings):
    for path in (settings.work / 'jobs').glob('*/job.json'):
        try:
            job = load_job(settings, path.parent.name)
            _ = job.source
            yield path.stat().st_mtime, job
        except (OSError, KeyError, ValueError, AppError):
            LOG.warning('Пропущена повреждённая задача %s', path.parent.name)


def list_jobs(settings, *, series_only=False, recap_only=False, recording_type=None):
    rows = []
    for modified, job in stored_jobs(settings):
        if job.is_quick or (job.is_series, job.is_recap) != (series_only, recap_only):
            continue
        if recording_type is not None and job.meta['options'].get('recording_type', 'stream') != recording_type:
            continue
        target = f' · цель {job.meta["recap_minutes"]} мин' if recap_only else ''
        rows.append((modified, f'{job.source.name}{target} · {job.id[:8]}', job.id))
    return [(label, identifier) for _, label, identifier in sorted(rows, reverse=True)]
