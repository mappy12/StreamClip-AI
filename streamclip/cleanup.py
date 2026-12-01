from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import stat

from .media import safe_title
from .settings import AppError
from .storage import file_lock, key, load_job, stored_jobs


LOG = logging.getLogger(__name__)
JOB = 'Данные задачи'
PREVIEWS = 'Предпросмотры и промежуточные видео'
TRANSCRIPT = 'Транскрипция и кэш анализа'
UPLOAD = 'Загруженная копия записи'
EXPORTS = 'Готовые видео'
EXPORT_NAME = re.compile(r'(?:.+-(?:shorts|wide)|Подборка|Обзор-стрима)-[0-9a-f]{10}\.mp4')


@dataclass(frozen=True)
class CleanupPlan:
    files: tuple
    directories: tuple
    remove_transcript: bool

    @property
    def fingerprint(self):
        return key([(str(path), group, data.st_size, data.st_mtime_ns) for path, group, data in self.files])

    def totals(self):
        totals = defaultdict(lambda: [0, 0])
        for _, group, data in self.files:
            totals[group][0] += 1
            totals[group][1] += data.st_size
        return totals


def choices(settings):
    rows = []
    for modified, job in stored_jobs(settings):
        kind = ('Готовый отрезок' if job.is_quick else 'Ышортс' if job.is_series else 'Обзор стрима' if job.is_recap
                else 'Фильм' if job.meta.get('options', {}).get('recording_type') == 'film' else 'Стрим')
        rows.append((modified, f'{kind} · {job.source.name} · {job.id[:8]}', job.id))
    return [(label, identifier) for _, label, identifier in sorted(rows, reverse=True)]


def checked(settings, path):
    root = settings.root.resolve()
    path = path.absolute()
    if not path.is_relative_to(root) or path == root or path.resolve() != path:
        raise AppError('Путь выходит за границы папки StreamClip AI.')
    data = path.lstat()
    if stat.S_ISLNK(data.st_mode) or getattr(data, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise AppError('Очистка пропущена: в папке найдена ссылка.')
    return data


def inspect(settings, job, *, remove_exports=False, remove_upload=False):
    others = [other for _, other in stored_jobs(settings) if other.id != job.id]
    other_sources = {other.source.resolve() for other in others}
    source = job.source.resolve()
    protected = other_sources | {source}
    files = {}
    directories = set()

    def file(path, group):
        data = checked(settings, path)
        if not stat.S_ISREG(data.st_mode):
            raise AppError('В списке удаления появился объект неожиданного типа.')
        files[path] = (group, data)

    def folder(path, group):
        if not path.exists():
            return
        if not stat.S_ISDIR(checked(settings, path).st_mode):
            raise AppError('Не удалось проверить папку задачи.')
        if any(saved.is_relative_to(path) for saved in protected):
            raise AppError('В папке задачи находится исходное видео.')
        directories.add(path)
        for child in path.iterdir():
            if child.name == '.lock':
                continue
            data = checked(settings, child)
            if stat.S_ISDIR(data.st_mode):
                folder(child, group)
            else:
                file(child, group)

    folder(job.directory, JOB)
    folder(settings.previews / job.id, PREVIEWS)
    folder(settings.previews / 'recap-parts' / job.id, PREVIEWS)
    if not any(other.id[:8] == job.id[:8] for other in others):
        pattern = re.compile(rf'.+-(?:shorts|wide)-{job.id[:8]}-[0-9a-f]{{10}}\.mp4')
        for path in (settings.previews / 'join-parts').glob('*.mp4'):
            if pattern.fullmatch(path.name) and path.resolve() not in protected:
                file(path, PREVIEWS)

    transcript_id = job.meta['transcript_id']
    if not isinstance(transcript_id, str) or not re.fullmatch(r'[0-9a-f]{24}', transcript_id):
        raise AppError('Не удалось подтвердить папку транскрипции.')
    transcript = job.transcript_dir
    shared = (any(other.meta.get('transcript_id') == transcript_id for other in others)
              or (settings.work / 'subtitle-jobs' / transcript_id).exists())
    delete_transcript = transcript.is_dir() and not shared
    if delete_transcript:
        folder(transcript, TRANSCRIPT)

    if remove_upload and source not in other_sources and not shared:
        for cache in (settings.work / 'http', settings.work / 'http-shorts'):
            if source.is_relative_to(cache):
                parts = source.relative_to(cache).parts
                if len(parts) == 2 and re.fullmatch('[0-9a-f]{64}', parts[0]) and source.is_file():
                    file(source, UPLOAD)
                    directories.add(source.parent)
                break

    if remove_exports and not any(other.id[:8] == job.id[:8] for other in others):
        output = settings.exports / f'{safe_title(job.source.stem)[:32]}-{job.id[:8]}'
        if output.is_dir():
            checked(settings, output)
            for path in output.glob('*.mp4'):
                if EXPORT_NAME.fullmatch(path.name) and path.resolve() not in protected:
                    file(path, EXPORTS)
            directories.add(output)

    # Gradio may cache generated video. Verify that each copy is identical before including it.
    for path, (group, data) in tuple(files.items()):
        if group not in (PREVIEWS, EXPORTS) or path.suffix.lower() != '.mp4':
            continue
        for cache in (settings.work / 'http', settings.work / 'http-shorts'):
            for copy in cache.glob(f'*/{path.name}'):
                if (copy.resolve() in protected or not re.fullmatch('[0-9a-f]{64}', copy.parent.name)
                        or checked(settings, copy).st_size != data.st_size):
                    continue
                with path.open('rb') as first, copy.open('rb') as second:
                    while (chunk := first.read(1024 * 1024)) == second.read(1024 * 1024) and chunk:
                        pass
                if not chunk:
                    file(copy, group)
                    directories.add(copy.parent)

    ordered = sorted(files, key=lambda path: (files[path][0] == JOB, path.name == 'job.json', str(path)))
    return CleanupPlan(tuple((path, *files[path]) for path in ordered),
                       tuple(sorted(directories, key=lambda path: (-len(path.parts), str(path)))), delete_transcript)


def remove(settings, identifier, fingerprint, *, remove_exports=False, remove_upload=False):
    job = load_job(settings, identifier)
    checked(settings, job.directory)
    locked = [job.directory]
    with ExitStack() as stack:
        stack.enter_context(file_lock(job.directory / '.lock'))
        flags = {'remove_exports': remove_exports, 'remove_upload': remove_upload}
        plan = inspect(settings, job, **flags)
        if plan.remove_transcript:
            stack.enter_context(file_lock(job.transcript_dir / '.lock'))
            locked.append(job.transcript_dir)
            plan = inspect(settings, job, **flags)
        if plan.fingerprint != fingerprint:
            raise AppError('Список файлов изменился. Проверьте его перед удалением ещё раз.')
        for path, _, expected in plan.files:
            current = checked(settings, path)
            if (current.st_size, current.st_mtime_ns) != (expected.st_size, expected.st_mtime_ns):
                raise AppError('Файл изменился во время очистки. Проверьте оставшиеся файлы.')
            path.unlink()
    for directory in locked:
        (directory / '.lock').unlink(missing_ok=True)
    for directory in plan.directories:
        try:
            directory.rmdir()
        except OSError:
            LOG.debug('Папка после очистки сохранена: %s', directory)
    return sum(data.st_size for _, _, data in plan.files)
