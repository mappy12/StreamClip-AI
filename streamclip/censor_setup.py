import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from .censor_auto import MODEL_PATH, MODEL_SHA256
from .settings import AppError, load_settings
from .storage import file_lock


WHEEL_URL = ('https://files.pythonhosted.org/packages/1c/ee/1aa02d44ba958cc77e16ff1e41a0aac5e721037db7bf62b9c9d124917f87/'
             'nudenet-3.4.2-py3-none-any.whl')
WHEEL_SHA256 = '5937dbd84e5d8e5de038f08ffea5a1bb50a08475776bf2b4795914ce0eaf0331'
WHEEL_LIMIT = 15 * 1024 * 1024


def install_model(root, wheel=None):
    target = root / MODEL_PATH
    with file_lock(target.with_suffix('.lock')):
        if target.is_file():
            with target.open('rb') as file:
                if hashlib.file_digest(file, 'sha256').hexdigest() == MODEL_SHA256:
                    return target
        if wheel is None:
            print('Загружаю модель NudeNet с files.pythonhosted.org…', flush=True)
            with urlopen(WHEEL_URL, timeout=30) as response:
                package = response.read(WHEEL_LIMIT + 1)
        else:
            with wheel.open('rb') as file:
                package = file.read(WHEEL_LIMIT + 1)
        if hashlib.sha256(package).hexdigest() != WHEEL_SHA256:
            raise AppError('Контрольная сумма архива NudeNet не совпала.')
        with ZipFile(BytesIO(package)) as archive:
            model = archive.read('nudenet/320n.onnx')
        if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
            raise AppError('Контрольная сумма модели NudeNet не совпала.')
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / target.name
            staged.write_bytes(model)
            staged.replace(target)
        return target


def main():
    parser = argparse.ArgumentParser(description='Установка модели автоцензуры из PyPI.')
    parser.add_argument('--wheel', type=Path, help='Использовать уже скачанный архив NudeNet 3.4.2.')
    args = parser.parse_args()
    try:
        target = install_model(load_settings().root, args.wheel)
    except (AppError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Модель проверена и сохранена: {target}')


if __name__ == '__main__':
    main()
