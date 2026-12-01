import tempfile
from pathlib import Path
from statistics import median

from .media import check_stop, command, source_args
from .settings import AppError
from .storage import check_source, key, read_json, write_json


SPEECH_PAUSE_SECONDS = {'speech': 2, 'speech-3': 3, 'speech-4': 4, 'speech-5': 5}
EDIT_MODES = [('Весь отрезок', 'full'), ('Паузы с учётом звука и движения', 'tight'),
              *((f'По паузам в речи (от {seconds} с)', mode) for mode, seconds in SPEECH_PAUSE_SECONDS.items())]
VERSION = 2
SAMPLE_INTERVAL = .2


def validate_edit_mode(mode):
    if mode not in ('full', 'tight') and mode not in SPEECH_PAUSE_SECONDS:
        raise AppError('Выберите, как смонтировать клип.')


def measurements(path, name):
    if not path.is_file():
        return
    time = 0.0
    for line in path.read_text(encoding='ascii').splitlines():
        if line.startswith('frame:'):
            time = float(line.split('pts_time:', 1)[1])
        elif line.startswith(f'{name}='):
            yield time, float(line.split('=', 1)[1])


def continuous_ranges(samples, duration):
    start = end = None
    for time in samples:
        left, right = max(0, time), min(duration, time + SAMPLE_INTERVAL)
        if right <= left:
            continue
        if end is None or left - end > .002:
            if end is not None:
                yield start, end
            start = left
        end = right
    if end is not None:
        yield start, end


def scan_pauses(job, start, end, stop):
    duration = end - start
    has_audio = job.meta.get('audio') != []
    with tempfile.TemporaryDirectory(prefix='pauses-', dir=job.directory) as scratch:
        cwd = Path(scratch)
        args = ['-nostdin', '-hide_banner', '-v', 'error', '-filter_threads', '1', '-threads', '2',
                '-ss', f'{start:.3f}', '-t', f'{duration:.3f}', *source_args(job.source),
                '-map', f'0:{job.meta["video_index"]}', '-vf',
                'fps=5,scale=320:180:flags=area,format=yuv420p,signalstats,'
                'metadata=mode=print:key=lavfi.signalstats.YDIF:file=picture.txt']
        if has_audio:
            args.extend(['-map', f'0:a:{job.meta["options"]["audio_track"]}', '-af',
                         'aresample=16000,asetnsamples=n=3200:p=0,astats=metadata=1:reset=1:'
                         'measure_perchannel=none:measure_overall=RMS_level+Peak_level,'
                         'ametadata=mode=print:file=sound.txt'])
        command('ffmpeg', *args, '-f', 'null', '-', cwd=cwd, stop=stop)
        motion = measurements(cwd / 'picture.txt', 'lavfi.signalstats.YDIF')
        still = list(continuous_ranges((time - SAMPLE_INTERVAL for time, level in motion if level <= 1.6), duration))
        if not has_audio:
            return still, [(0, duration)]
        sound = cwd / 'sound.txt'
        levels = list(measurements(sound, 'lavfi.astats.Overall.RMS_level'))
        peaks = dict(measurements(sound, 'lavfi.astats.Overall.Peak_level'))
        if not levels:
            return still, []
        # Allow steady background sound while keeping loud transients and clipped audio.
        ceiling = min(-29, max(-40, median(level for _, level in levels) + 1))
        quiet = list(continuous_ranges((time for time, level in levels if level <= ceiling
                                        and peaks.get(time, 0) <= -15), duration))
    return still, quiet


def overlap(first, second):
    other = next(second, None)
    for left, right in first:
        while other is not None and other[0] < right:
            start, end = max(left, other[0]), min(right, other[1])
            if end > start:
                yield start, end
            if other[1] > right:
                break
            other = next(second, None)


def gaps_in_speech(words, start, end, *, padding=.35):
    cursor = 0
    for word in words:
        if word['end'] <= start:
            continue
        if word['start'] >= end:
            break
        next_word = word['start'] - start - padding
        if next_word > cursor:
            yield cursor, next_word
        cursor = max(cursor, word['end'] - start + padding)
    if cursor < end - start:
        yield cursor, end - start


def keep_ranges(start, end, still, quiet, words):
    gaps = overlap(overlap(still, iter(quiet)), gaps_in_speech(words, start, end))
    return ranges_after_pauses(start, end, gaps, context=(.55, .65), min_section=1.25, min_cut=1.2)


def keep_speech_ranges(start, end, words, *, minimum=2):
    gaps = ((left, right) for left, right in gaps_in_speech(words, start, end, padding=0)
            if round(right - left, 6) >= minimum)
    return ranges_after_pauses(start, end, gaps, context=(.45, .5), min_section=.6, min_cut=.75)


def ranges_after_pauses(start, end, gaps, *, context, min_section, min_cut):
    duration = end - start
    kept = []
    cursor = start
    for left, right in gaps:
        # An entirely inactive selection gives no reliable point for a cut.
        if left < .21 and right > duration - .21:
            continue
        cut_start = round(max(cursor + min_section, start + left + context[0]), 3)
        cut_end = round(min(end - min_section, start + right - context[1]), 3)
        if round(cut_end - cut_start, 6) >= min_cut:
            kept.append([cursor, cut_start])
            cursor = cut_end
    if kept:
        kept.append([cursor, end])
    return kept


def plan_cuts(job, start, end, mode, stop):
    validate_edit_mode(mode)
    speech_pause = SPEECH_PAUSE_SECONDS.get(mode)
    if mode == 'full' or end - start < (speech_pause if speech_pause is not None else 3.7):
        return []
    check_stop(stop)
    check_source(job.meta['source'])
    transcript = job.transcript_dir / 'transcript.json'
    stamp = transcript.stat().st_mtime_ns if transcript.is_file() else None
    identity = [VERSION, start, end, stamp]
    if speech_pause is not None:
        identity.append(mode)
    cache = job.directory / 'pacing' / f'{key(identity)}.json'
    if cache.is_file():
        return read_json(cache)
    words = read_json(transcript)['words'] if stamp is not None else []
    if speech_pause is not None:
        kept = keep_speech_ranges(start, end, words, minimum=speech_pause)
    else:
        still, quiet = scan_pauses(job, start, end, stop)
        kept = keep_ranges(start, end, still, quiet, words)
    check_stop(stop)
    check_source(job.meta['source'])
    write_json(cache, kept)
    return kept
