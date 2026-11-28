from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
import wave

from .media import check_stop, extract_audio
from .settings import AppError, MODELS
from .storage import check_source, file_lock, read_json, write_json


UNITS_VERSION = 2


def model_cache():
    default = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'whisper'
    return Path(os.environ.get('STREAMCLIP_WHISPER_CACHE', default)).expanduser().resolve()


def weights_info(whisper, name):
    url = whisper._MODELS[name]
    file = urlsplit(url).path.split('/')
    return url, model_cache() / file[-1], file[-2]


def download_model(name):
    import whisper

    if name not in MODELS:
        raise AppError('Неизвестная модель Whisper.')
    url, path, _ = weights_info(whisper, name)
    print(f'Источник: {url}\nПапка: {path.parent}', flush=True)
    with file_lock(path.with_suffix('.lock')):
        whisper._download(url, str(path.parent), False)
    print(f'Готово: {path}', flush=True)


def cuda_test(torch):
    if not torch.cuda.is_available():
        raise AppError('PyTorch не видит CUDA. Проверьте драйвер и сборку PyTorch.')
    major, minor = torch.cuda.get_device_capability()
    arch = f'sm_{major}{minor}'
    if major == 12 and arch not in torch.cuda.get_arch_list():
        raise AppError(f'В PyTorch нет поддержки {arch}. Установите сборку CUDA 13.0 из README.')
    try:
        values = torch.ones((64, 64), device='cuda')
        if (values @ values)[0, 0].item() != 64:
            raise RuntimeError('неверный результат вычисления')
    except RuntimeError as exc:
        raise AppError(f'Проверка CUDA завершилась ошибкой: {exc}') from exc
    return torch.cuda.get_device_name(), arch


@contextmanager
def load_whisper(name, device):
    import torch
    import whisper

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        cuda_test(torch)
    _, path, expected = weights_info(whisper, name)
    if not path.is_file():
        raise AppError(f'Нет модели Whisper {name}. Откройте «Setup Ollama and models.cmd» или выполните '
                       f'в папке проекта .\\.venv\\Scripts\\python.exe -m streamclip weights {name}')
    with path.open('rb') as file:
        actual = hashlib.file_digest(file, 'sha256').hexdigest()
    if actual != expected:
        raise AppError(f'Контрольная сумма модели {path.name} не совпала. Повторите загрузку через weights.')

    # Loading a verified local path keeps model initialization offline.
    try:
        model = whisper.load_model(str(path), device=device)
        model.set_alignment_heads(whisper._ALIGNMENT_HEADS[name])
        yield model, device
    except torch.cuda.OutOfMemoryError as exc:
        lighter = 'medium' if name in ('large-v3', 'turbo') else 'small'
        raise AppError(f'Не хватило видеопамяти для Whisper {name}. Закройте другие GPU-задачи, '
                       f'выберите модель {lighter} или устройство CPU.') from exc
    finally:
        if 'model' in locals():
            del model
        if device == 'cuda':
            torch.cuda.empty_cache()


def decode(model, device, audio, language='ru'):
    import numpy as np

    # The chunk is already mono PCM at 16 kHz. Read it directly to avoid decoding twice.
    with wave.open(str(audio), 'rb') as file:
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype='<i2').astype(np.float32) / 32768
    return model.transcribe(samples, language=language, task='transcribe', word_timestamps=True,
                            fp16=(device == 'cuda'), verbose=None, condition_on_previous_text=False)


def owned_words(result, offset, core_start, core_end, duration, chunk_index):
    words = []
    for segment in result['segments']:
        entries = segment.get('words') or [{'word': segment['text'], 'start': segment['start'],
                                           'end': segment['end']}]
        for word in entries:
            start, end = max(0, offset + word['start']), min(duration, offset + word['end'])
            middle = (start + end) / 2
            label = ' '.join(word['word'].split())
            if label and end > start and core_start <= middle < core_end:
                words.append({'start': round(start, 3), 'end': round(end, 3),
                              'text': label, 'chunk': chunk_index})
    return [word for word in words if word['end'] > word['start']]


def combine_words(chunks):
    words = []
    for word in sorted((word for chunk in chunks for word in chunk), key=lambda w: (w['start'], w['end'])):
        if words:
            previous = words[-1]
            if (word['chunk'] != previous['chunk'] and word['start'] < previous['end']
                    and word['text'].strip('.,!?:;…').casefold()
                    == previous['text'].strip('.,!?:;…').casefold()):
                previous['end'] = max(previous['end'], word['end'])
                continue
        words.append(dict(word))
    return [{k: word[k] for k in ('start', 'end', 'text')} for word in words]


def speech_units(words):
    units, current = [], []
    for word in words:
        if current:
            previous = current[-1]
            ending = previous['text'].rstrip('»”"')
            terminal = ending.endswith(('.', '!', '?', '…'))
            pause = word['start'] - previous['end']
            clause = previous['end'] - current[0]['start'] >= 8 and (pause >= 0.08 or ending.endswith((',', ':', ';')))
            if terminal or pause > 0.85 or clause or word['end'] - current[0]['start'] > 15:
                units.append(current)
                current = []
        current.append(word)
    if current:
        units.append(current)
    return [{'id': index, 'start': group[0]['start'], 'end': max(w['end'] for w in group),
             'text': ' '.join(w['text'] for w in group)}
            for index, group in enumerate(units)]


def transcribe(job, options, stop, notify):
    transcript_dir = job.transcript_dir
    target = transcript_dir / 'transcript.json'
    chunk_seconds = job.meta['chunk_seconds']
    total = math.ceil(job.duration / chunk_seconds)
    language = options.speech_language
    with file_lock(transcript_dir / '.lock'):
        if target.exists():
            transcript = read_json(target)
            if transcript.get('units_version') != UNITS_VERSION:
                transcript.update(units=speech_units(transcript['words']), units_version=UNITS_VERSION)
                write_json(target, transcript)
            notify('transcription', total, total, 'Транскрипция загружена из кэша.')
            return transcript

        if job.meta.get('audio') == []:
            transcript = {'language': language or 'auto', 'duration': job.duration, 'words': [], 'units': [],
                          'units_version': UNITS_VERSION}
            write_json(target, transcript)
            notify('transcription', total, total, 'В записи нет звуковой дорожки.')
            return transcript

        parts = [transcript_dir / f'chunk-{index:05}.json' for index in range(total)]
        missing = [(index, part) for index, part in enumerate(parts) if not part.exists()]
        done = total - len(missing)
        notify('transcription', done, total, f'Транскрипция: сохранено {done} из {total} блоков.')
        if missing:
            with load_whisper(options.effective_whisper_model, options.device) as (model, device):
                for index, part in missing:
                    check_stop(stop)
                    check_source(job.meta['source'])
                    begin = index * chunk_seconds
                    end = min(job.duration, begin + chunk_seconds)
                    offset = max(0, begin - 6)
                    audio_end = min(job.duration, end + 6)
                    audio = part.with_suffix('.wav')
                    if not audio.exists():
                        extract_audio(job.source, audio, offset, audio_end, options.audio_track, stop)
                    notify('transcription', done, total, f'Whisper ({device.upper()}): блок {index + 1} из {total}.')
                    result = decode(model, device, audio, language)
                    check_source(job.meta['source'])
                    write_json(part, owned_words(result, offset, begin, end, job.duration, index))
                    audio.unlink(missing_ok=True)
                    done += 1
                    notify('transcription', done, total, f'Транскрипция: {done} из {total} блоков.')
                    check_stop(stop)
                del model
        words = combine_words(read_json(part) for part in parts)
        transcript = {'language': language or 'auto', 'duration': job.duration, 'words': words,
                      'units': speech_units(words), 'units_version': UNITS_VERSION}
        write_json(target, transcript)
        return transcript
