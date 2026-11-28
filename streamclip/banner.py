from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import tempfile

from .settings import AppError
from .storage import file_lock, read_json, write_json


@dataclass(frozen=True)
class StreamBanner:
    path: Path
    name: str
    digest: str


def is_stream(job):
    return job.meta['options'].get('recording_type', 'stream') == 'stream'


def banner_path(job, digest):
    return job.directory / f'twitch-banner-{digest}.png'


def load_banner(job):
    metadata = job.directory / 'twitch-banner.json'
    if not is_stream(job) or not metadata.is_file():
        return None
    saved = read_json(metadata)
    if not saved or not re.fullmatch('[0-9a-f]{64}', saved['digest']):
        return None
    path = banner_path(job, saved['digest'])
    return StreamBanner(path, saved['name'], saved['digest']) if path.is_file() else None


def encode_banner(source):
    from PIL import Image, ImageOps

    try:
        if source.stat().st_size > 24 * 1024**2:
            raise AppError('Выберите изображение баннера до 24 МБ.')
        with Image.open(source, formats=['PNG', 'JPEG', 'WEBP']) as original:
            if original.width * original.height > 24_000_000 or getattr(original, 'is_animated', False):
                raise AppError('Выберите статичное изображение баннера до 24 мегапикселей.')
            image = ImageOps.exif_transpose(original).convert('RGBA')
    except (OSError, Image.DecompressionBombError) as exc:
        raise AppError('Не удалось открыть баннер. Выберите PNG, JPG или WebP.') from exc
    bounds = image.getchannel('A').getbbox()
    if bounds is None:
        raise AppError('На изображении нет видимой части баннера.')
    image = image.crop(bounds)
    image.thumbnail((1600, 800), Image.Resampling.LANCZOS)
    image.info.clear()
    data = BytesIO()
    image.save(data, format='PNG')
    return data.getvalue()


def save_banner(job, upload):
    if not is_stream(job):
        raise AppError('Баннер Twitch доступен для записей типа «Стрим».')
    if not upload:
        raise AppError('Выберите изображение для баннера Twitch.')
    source = Path(upload)
    contents = encode_banner(source)
    digest = sha256(contents).hexdigest()
    path = banner_path(job, digest)
    with file_lock(job.directory / '.lock'):
        previous = load_banner(job)
        if not path.is_file():
            with tempfile.TemporaryDirectory(prefix='banner-', dir=job.directory) as scratch:
                temp = Path(scratch) / 'banner.png'
                temp.write_bytes(contents)
                temp.replace(path)
        name = source.name
        write_json(job.directory / 'twitch-banner.json', {'name': name, 'digest': digest})
        if previous and previous.path != path:
            previous.path.unlink(missing_ok=True)
    return StreamBanner(path, name, digest)


def remove_banner(job):
    with file_lock(job.directory / '.lock'):
        banner = load_banner(job)
        if is_stream(job):
            (job.directory / 'twitch-banner.json').unlink(missing_ok=True)
        if banner:
            banner.path.unlink(missing_ok=True)
