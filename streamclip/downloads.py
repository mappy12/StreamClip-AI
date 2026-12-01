from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile

from .media import check_stop
from .settings import AppError
from .storage import key


def prepare_download(settings, value, job_id, stop):
    if isinstance(value, dict):
        value = value.get('value')
    if not value:
        return None
    check_stop(stop)
    paths = [Path(path).resolve(strict=True) for path in (value if isinstance(value, list) else [value])]
    exports = settings.exports.resolve()
    if any(not path.is_relative_to(exports) or not path.is_file() for path in paths):
        raise AppError('Файл скачивания должен находиться в папке экспорта.')
    if len(paths) == 1:
        download = paths[0]
    else:
        if not isinstance(job_id, str) or not re.fullmatch('[0-9a-f]{24}', job_id):
            raise AppError('Не удалось определить задачу для упаковки файлов.')
        identity = []
        for path in paths:
            info = path.stat()
            identity.append((str(path), info.st_size, info.st_mtime_ns))
        directory = settings.previews / job_id / 'downloads'
        if not directory.resolve().is_relative_to(settings.previews.resolve()):
            raise AppError('Папка архива должна находиться в кэше задачи.')
        directory.mkdir(parents=True, exist_ok=True)
        download = directory / f'Клипы-{key(identity)[:10]}.zip'
        if not download.is_file():
            with TemporaryDirectory(prefix='zip-', dir=directory) as scratch:
                temporary = Path(scratch) / 'bundle.zip'
                with ZipFile(temporary, 'w') as archive:
                    for index, path in enumerate(paths, 1):
                        check_stop(stop)
                        with path.open('rb') as source, archive.open(f'{index:03d}-{path.name}', 'w', force_zip64=True) as entry:
                            while chunk := source.read(1024 * 1024):
                                check_stop(stop)
                                entry.write(chunk)
                check_stop(stop)
                temporary.replace(download)
    return {'url': '/gradio_api/file=' + quote(download.as_posix(), safe='/'), 'name': download.name}
