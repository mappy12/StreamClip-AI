from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .settings import AppError, Stopped
from .storage import check_source


LOG = logging.getLogger(__name__)
SUBTITLE_STYLES = {
    'outline': ('&H00FFFFFF', '&H00FFFFFF', '&H00000000', '&H80000000', 1, 3, 1),
    'yellow': ('&H0000DEFF', '&H0000DEFF', '&H00000000', '&H80000000', 1, 4, 1),
    'box': ('&H00FFFFFF', '&H00FFFFFF', '&H28000000', '&H28000000', 3, 4, 0),
}
SUBTITLE_MODES = ('words', 'phrases')


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise Stopped('Остановлено. Сохранённые этапы будут использованы при возобновлении.')


def command(tool, *args, cwd=None, stop=None):
    binary = shutil.which(tool)
    if not binary:
        raise AppError(f'{tool} не найден в PATH. См. инструкцию установки.')
    check_stop(stop)
    with subprocess.Popen(
        [binary, *map(str, args)], cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ) as process:
        try:
            while True:
                check_stop(stop)
                try:
                    stdout, stderr = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.communicate()
            raise
    if process.returncode:
        detail = stderr.decode('utf-8', errors='replace').strip()[-2200:]
        raise AppError(f'{tool} завершился с ошибкой ({process.returncode}): {detail}')
    return stdout.decode('utf-8', errors='replace')


def source_args(path):
    return ['-protocol_whitelist', 'file', '-f', 'matroska' if path.suffix.lower() == '.mkv' else 'mov',
            '-i', str(path)]


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    audio: tuple[str, ...]
    video_index: int
    dimensions: tuple[int, int]


def probe(path):
    data = json.loads(command('ffprobe', '-v', 'error', '-show_format', '-show_streams',
                              '-of', 'json', *source_args(path)))
    streams = data.get('streams', [])
    videos = [stream for stream in streams if stream['codec_type'] == 'video'
              and not stream.get('disposition', {}).get('attached_pic')]
    if not videos:
        raise AppError('В файле нет видеопотока.')
    try:
        duration = float(data['format']['duration'])
    except (KeyError, TypeError, ValueError) as exc:
        raise AppError('FFprobe не определил длительность. Проверьте, завершена ли запись.') from exc
    if not math.isfinite(duration) or duration <= 0:
        raise AppError('Длительность записи должна быть положительной.')
    audio = tuple(f"{s.get('codec_name', '?')} · {s.get('tags', {}).get('language', 'und')}"
                  for s in streams if s['codec_type'] == 'audio')
    video = videos[0]
    width, height = video.get('width', 0), video.get('height', 0)
    rotation = next((item['rotation'] for item in video.get('side_data_list', []) if 'rotation' in item), 0)
    dimensions = (height, width) if rotation % 180 == 90 else (width, height)
    return MediaInfo(duration, audio, video['index'], dimensions)


def extract_audio(path, output, start, end, track, stop=None):
    with tempfile.TemporaryDirectory(prefix='audio-', dir=output.parent) as scratch:
        temp = Path(scratch) / 'chunk.wav'
        command('ffmpeg', '-nostdin', '-hide_banner', '-v', 'error', '-y',
                '-ss', f'{start:.3f}', *source_args(path), '-map', f'0:a:{track}',
                '-t', f'{end - start:.3f}', '-af', 'aresample=16000:async=1:first_pts=0,apad',
                '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', temp, stop=stop)
        temp.replace(output)


def clock_time(value, places=2, separator='.'):
    ticks = max(0, round(value * 10 ** places))
    seconds, fraction = divmod(ticks, 10 ** places)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}{separator}{fraction:0{places}d}'


def subtitle_cues(words, start, end, width):
    group = []
    for word in words:
        if word['end'] <= start:
            continue
        if word['start'] >= end:
            break
        if group and (word['start'] - group[-1]['end'] > 0.55
                      or word['end'] - group[0]['start'] > 3.2
                      or sum(len(x['text']) + 1 for x in group) + len(word['text']) > width):
            yield max(0, group[0]['start'] - start), min(end, group[-1]['end']) - start, group
            group = []
        group.append(word)
    if group:
        yield max(0, group[0]['start'] - start), min(end, group[-1]['end']) - start, group


def word_cues(words, start, end):
    for index, word in enumerate(words):
        left = max(start, word['start'])
        right = min(end, word['end'], words[index + 1]['start'] if index + 1 < len(words) else end)
        if right <= left:
            continue
        tokens = word['text'].split()
        if tokens:
            # Whisper occasionally returns several tokens with only one shared time interval.
            step = (right - left) / len(tokens)
            for index_in_word, token in enumerate(tokens):
                first = left - start + step * index_in_word
                yield first, first + step, [{'text': token}]


def write_ass(path, words, start, end, width, height, font, *, style='outline', mode='phrases'):
    vertical = height > width
    size = round(width * (0.053 if vertical else 0.031))
    bottom = round(height * (0.17 if vertical else 0.075))
    primary, secondary, border, back, border_style, outline, shadow = SUBTITLE_STYLES[style]
    header = (
        '[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n'
        f'PlayResX: {width}\nPlayResY: {height}\n\n[V4+ Styles]\n'
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, '
        'Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, '
        'Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
        f'Style: Dialogue,{font},{size},{primary},{secondary},{border},{back},'
        f'-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,'
        f'{round(width*.07)},{round(width*.07)},{bottom},1\n\n'
        '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
    )
    events = []
    cues = word_cues(words, start, end) if mode == 'words' else subtitle_cues(words, start, end, 34 if vertical else 54)
    for left, right, group in cues:
        first, last = clock_time(left), clock_time(right)
        if last <= first:
            continue
        text = ' '.join(word['text'] for word in group)
        text = text.translate(str.maketrans({'{': '｛', '}': '｝', '\\': '＼', '\n': ' ', '\r': ' '}))
        events.append(f'Dialogue: 0,{first},{last},Dialogue,,0,0,0,,{text}\n')
    path.write_text(header + ''.join(events), encoding='utf-8-sig')


def validate_bounds(start, end, duration, *, origin=0):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in (start, end)):
        raise AppError('Укажите начало и конец в секундах.')
    earliest, latest = (-origin if origin else 0), duration - origin
    # The editor displays milliseconds, while FFprobe can return a finer duration.
    if math.isclose(start, earliest, abs_tol=0.000500001, rel_tol=0):
        start = earliest
    if math.isclose(end, latest, abs_tol=0.000500001, rel_tol=0):
        end = latest
    if not (earliest <= start < end <= latest and round(end - start, 9) >= 0.5):
        raise AppError(f'Укажите границы от {earliest:.3f} до {latest:.3f} с. Минимальная длина 0,5 с.')
    start = 0 if start == earliest else round(start + origin, 9)
    end = duration if end == latest else round(end + origin, 9)
    return float(start), float(end)


def detect_encoder(selection='auto'):
    if selection == 'auto':
        try:
            command('ffmpeg', '-nostdin', '-hide_banner', '-v', 'error', '-f', 'lavfi', '-i',
                    'color=size=320x240:rate=30', '-frames:v', '2', '-c:v', 'h264_nvenc', '-f', 'null', '-')
            return 'h264_nvenc'
        except AppError as exc:
            LOG.warning('NVENC недоступен: %s', exc)
    return 'libx264'


def render(path, output, *, start, end, video_index, audio_track, dimensions, layout,
           words, subtitles, font, encoder, signature, preview=False, stop=None,
           subtitle_style='outline', subtitle_mode='phrases'):
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = dimensions
    filters = []
    if layout == 'original':
        if width % 2 or height % 2:
            width += width % 2
            height += height % 2
            filters.append('pad=ceil(iw/2)*2:ceil(ih/2)*2')
    else:
        aspect = 'increase' if layout == 'crop' else 'decrease'
        filters.extend(["fps=30", "scale='max(2,trunc(iw*sar/2)*2)':ih", 'setsar=1',
                        f'scale={width}:{height}:force_original_aspect_ratio={aspect}:force_divisible_by=2'])
        filters.append(f'crop={width}:{height}' if layout == 'crop'
                       else f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black')
    with tempfile.TemporaryDirectory(prefix='render-', dir=output.parent) as scratch:
        cwd = Path(scratch)
        if subtitles and words:
            write_ass(cwd / 'captions.ass', words, start, end, width, height, font,
                      style=subtitle_style, mode=subtitle_mode)
            filters.append('ass=captions.ass')
        temp = cwd / 'video.mp4'
        args = ['-nostdin', '-hide_banner', '-v', 'error', '-y', '-ss', f'{start:.3f}',
                *source_args(path), '-t', f'{end - start:.3f}', '-map', f'0:{video_index}',
                '-map_metadata', '-1', '-map_chapters', '-1',
                '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-g', '60',
                '-video_track_timescale', '90000', '-movflags', '+faststart']
        if filters:
            args.extend(['-vf', ','.join(filters)])
        if layout == 'original':
            args.extend(['-fps_mode', 'passthrough', '-map', '0:a', '-c:a', 'aac', '-b:a', '192k'])
        elif audio_track is not None:
            args.extend(['-map', f'0:a:{audio_track}', '-af', 'aresample=48000:async=1:first_pts=0,apad',
                         '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '160k'])
        if encoder == 'h264_nvenc':
            try:
                command('ffmpeg', *args, '-c:v', encoder, '-preset', 'p2' if preview else 'p5',
                        '-rc', 'vbr', '-cq', '23' if preview else '20', '-b:v', '0', temp, cwd=cwd, stop=stop)
            except Stopped:
                raise
            except AppError as exc:
                LOG.warning('Повтор кодирования через libx264: %s', exc)
                encoder = 'libx264'
        if encoder == 'libx264':
            command('ffmpeg', *args, '-c:v', encoder, '-preset', 'ultrafast' if preview else 'veryfast',
                    '-crf', '25' if preview else '20', temp, cwd=cwd, stop=stop)
        probe(temp)
        check_stop(stop)
        check_source(signature)
        temp.replace(output)
    return encoder


def concatenate(clips, output, stop=None):
    with tempfile.TemporaryDirectory(prefix='join-', dir=output.parent) as scratch:
        cwd = Path(scratch)
        for index, path in enumerate(clips):
            target = cwd / f'{index:04}.mp4'
            try:
                os.link(path, target)
            except OSError:
                shutil.copyfile(path, target)
        (cwd / 'clips.txt').write_text(''.join(f"file '{i:04}.mp4'\n" for i in range(len(clips))),
                                      encoding='ascii')
        temp = cwd / 'video.mp4'
        command('ffmpeg', '-nostdin', '-hide_banner', '-v', 'error', '-y',
                '-protocol_whitelist', 'file', '-f', 'concat', '-safe', '1', '-i', 'clips.txt',
                '-map_metadata', '-1', '-map_chapters', '-1', '-c', 'copy', '-movflags', '+faststart',
                temp, cwd=cwd, stop=stop)
        probe(temp)
        check_stop(stop)
        temp.replace(output)


def safe_title(title):
    return (re.sub(r'[^\w .-]+', '_', title).strip(' ._')[:58].rstrip(' .') or 'clip')
