import argparse
from contextlib import contextmanager
from dataclasses import replace
import logging
from logging.handlers import RotatingFileHandler
import os
import shutil
import socket
import subprocess
import sys
from threading import Event
import time

from .media import command, detect_encoder
from .pipeline import continue_job, prepare_job
from .rank import Ollama
from .settings import AnalysisOptions, AppError, MODELS, OLLAMA_MODEL, VISION_MODEL, load_settings
from .storage import load_job
from .transcribe import cuda_test, download_model, weights_info


LOG = logging.getLogger('streamclip')


def configure_logging(settings, *, series_mode=False):
    settings.work.mkdir(parents=True, exist_ok=True)
    filename = 'streamclip-shorts.log' if series_mode else 'streamclip.log'
    handler = RotatingFileHandler(settings.work / filename, maxBytes=2_000_000,
                                  backupCount=2, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger('httpx').setLevel(logging.WARNING)


def ollama_binary(settings):
    for directory in ('ollama-0.40.16', ''):
        local = settings.root / '.tools' / directory / 'ollama.exe'
        if local.is_file():
            return str(local)
    return shutil.which('ollama')


def ollama_environment(settings):
    return {
        **os.environ,
        'OLLAMA_HOST': f'127.0.0.1:{settings.ollama_port}',
        'OLLAMA_MODELS': str(settings.root / '.tools' / 'models'),
        'OLLAMA_NO_CLOUD': '1',
        'OLLAMA_NOPRUNE': '1',
        'OLLAMA_DEBUG_LOG_REQUESTS': '0',
        'OLLAMA_NOHISTORY': '1',
    }


def local_port_open(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=0.3):
            return True
    except OSError:
        return False


@contextmanager
def managed_ollama(settings, *, series_mode=False):
    executable = ollama_binary(settings)
    if local_port_open(settings.ollama_port):
        LOG.info('Используется ранее запущенный Ollama на 127.0.0.1:%s', settings.ollama_port)
        yield
        return
    if not executable:
        LOG.info('Ollama пока не установлен. Доступна локальная транскрипция.')
        yield
        return
    filename = 'ollama-shorts.log' if series_mode else 'ollama.log'
    with (settings.work / filename).open('ab') as log:
        process = subprocess.Popen([executable, 'serve'], env=ollama_environment(settings),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            for _ in range(50):
                if local_port_open(settings.ollama_port) or process.poll() is not None:
                    break
                time.sleep(0.20)
            if process.poll() is not None:
                LOG.warning('Ollama завершилась при запуске. См. work/%s.', filename)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def doctor(settings, *, low_vram=False):
    checks = [
        ('FFmpeg', lambda: command('ffmpeg', '-version').splitlines()[0]),
        ('FFprobe', lambda: command('ffprobe', '-version').splitlines()[0]),
        ('Кодирование', detect_encoder),
    ]

    def ass_filter():
        if 'Render ASS subtitles' not in command('ffmpeg', '-hide_banner', '-filters'):
            raise AppError('Сборка FFmpeg без libass.')
        return 'фильтр ass доступен'

    def torch_check():
        import torch
        gpu, arch = cuda_test(torch)
        return f'{torch.__version__}, CUDA {torch.version.cuda}, {gpu}, {arch}, матричный тест прошёл'

    def whisper_check():
        import whisper
        options = AnalysisOptions.from_settings(settings)
        if low_vram:
            options = replace(options, low_vram=True)
        _, path, _ = weights_info(whisper, options.effective_whisper_model)
        if not path.is_file():
            raise AppError(f'Нет весов модели: {path}')
        return f'{whisper.__version__}, найден {path.name}'

    def gradio_check():
        from importlib.metadata import version
        return version('gradio')

    checks.extend([
        ('libass', ass_filter),
        ('PyTorch GPU', torch_check),
        ('Whisper', whisper_check),
        ('Gradio', gradio_check),
        ('Ollama Qwen3', lambda: f'{OLLAMA_MODEL}, digest {Ollama(settings.ollama_port, 5).model_digest()[:12]}'),
    ])
    if settings.visual_analysis:
        checks.append(('Ollama Qwen3-VL',
                       lambda: f'{VISION_MODEL}, digest {Ollama(settings.ollama_port, 5).model_digest(VISION_MODEL)[:12]}'))
    print(f'Python: {sys.version.split()[0]} ({sys.executable})')
    ok = True
    for name, test in checks:
        try:
            result = test()
        except Exception as exc:
            ok = False
            print(f'{name}: {exc}')
        else:
            print(f'{name}: {result}')
    return 0 if ok else 1


def download_qwen(settings, model):
    executable = ollama_binary(settings)
    if not executable:
        raise AppError('Ollama не найдена. См. README.')
    with managed_ollama(settings):
        ollama = Ollama(settings.ollama_port, 5)
        try:
            digest = ollama.model_digest(model)
        except AppError:
            pass
        else:
            print(f'Модель {model} уже на диске. Digest {digest}.')
            return
        print(f'Загружаю {model} из registry.ollama.ai через локальный Ollama.', flush=True)
        code = subprocess.call([executable, 'pull', model], env=ollama_environment(settings))
        if code:
            raise AppError(f'Загрузка {model} не завершилась. См. work/ollama.log.')
        print(f'Локальный digest {ollama.model_digest(model)}')


def main():
    parser = argparse.ArgumentParser(prog='streamclip', description='Локальная нарезка стримов')
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve', help='Запустить Gradio и локальный Ollama')
    serve.add_argument('--browser', action='store_true')
    serve.add_argument('--series', action='store_true', help='Запустить отдельное окно «Ышортс»')
    diagnostics = commands.add_parser('doctor', help='Проверить библиотеки, CUDA, NVENC и Ollama')
    diagnostics.add_argument('--low-vram', action='store_true', help='Проверить модель профиля на 8 ГБ')
    weights = commands.add_parser('weights', help='Скачать или проверить веса OpenAI Whisper')
    weights.add_argument('model', choices=MODELS)
    qwen = commands.add_parser('qwen', help='Скачать локальную модель из каталога Ollama')
    qwen.add_argument('--vision', action='store_true', help='Скачать Qwen3-VL для анализа кадров')
    analyze = commands.add_parser('analyze', help='Анализ без браузера')
    src = analyze.add_mutually_exclusive_group(required=True)
    src.add_argument('--source')
    src.add_argument('--job')
    analyze.add_argument('--transcribe-only', action='store_true')
    analyze.add_argument('--film', action='store_true', help='Искать сюжетные сцены фильма вместо моментов стрима')
    analyze.add_argument('--low-vram', action='store_true', help='Использовать профиль на 8 ГБ видеопамяти')
    visual = analyze.add_mutually_exclusive_group()
    visual.add_argument('--visual', action='store_true', help='Подробный анализ картинки для нового исходника')
    visual.add_argument('--visual-fast', action='store_true', help='Быстрый анализ картинки для нового исходника')
    args = parser.parse_args()
    if args.command == 'analyze' and args.job and (args.film or args.visual or args.visual_fast or args.low_vram):
        analyze.error('Профиль и режим анализа задаются с --source. При --job действуют сохранённые настройки.')
    try:
        settings = load_settings()
        series_mode = args.command == 'serve' and args.series
        configure_logging(settings, series_mode=series_mode)
        if series_mode:
            ports = {settings.port, settings.ollama_port, settings.series_port, settings.series_ollama_port}
            if len(ports) != 4:
                raise AppError('Укажите для «Ышортс» отдельные series_port и series_ollama_port в config.toml.')
            settings = replace(settings, port=settings.series_port, ollama_port=settings.series_ollama_port)
        if args.command == 'doctor':
            with managed_ollama(settings):
                return doctor(settings, low_vram=args.low_vram)
        if args.command == 'weights':
            download_model(args.model)
        elif args.command == 'qwen':
            download_qwen(settings, VISION_MODEL if args.vision else OLLAMA_MODEL)
        elif args.command == 'serve':
            from .ui import launch
            with managed_ollama(settings, series_mode=series_mode):
                launch(settings, inbrowser=args.browser, series_mode=series_mode)
        elif args.command == 'analyze':
            options = AnalysisOptions.from_settings(settings)
            if args.low_vram:
                options = replace(options, low_vram=True)
            if args.film:
                options = replace(options, recording_type='film')
            if args.visual or args.visual_fast:
                options = replace(options, visual_analysis=True, fast_vision=args.visual_fast)
            job = (load_job(settings, args.job) if args.job else
                   prepare_job(settings, args.source, options))
            print(f'Задача: {job.id}\nФайлы: {job.directory}', flush=True)
            with managed_ollama(settings):
                continue_job(settings, job, Event(), lambda _, message: print(message, flush=True),
                             transcript_only=args.transcribe_only)
            print(f'Транскрипция: {job.transcript_dir / "transcript.json"}')
    except (AppError, OSError, ImportError) as exc:
        LOG.error('%s', exc, exc_info=True)
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nРабота прервана. Завершённые блоки сохранены.', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
