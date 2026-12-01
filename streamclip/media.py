from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from unicodedata import category

from .banner import DEFAULT_SCALE
from .settings import AppError, Stopped
from .storage import check_source
from .text_overlay import write_overlay


LOG = logging.getLogger(__name__)
SUBTITLE_STYLES = {
    'outline': ('&H00FFFFFF', '&H00FFFFFF', '&H00000000', '&H80000000', 1, 3, 1),
    'yellow': ('&H0000DEFF', '&H0000DEFF', '&H00000000', '&H80000000', 1, 4, 1),
    'box': ('&H00FFFFFF', '&H00FFFFFF', '&H28000000', '&H28000000', 3, 4, 0),
    'solid_box': ('&H00FFFFFF', '&H00FFFFFF', '&H00000000', '&H00000000', 3, 5, 0),
}
SUBTITLE_MODES = ('words', 'phrases')
DEFAULT_SUBTITLE_SIZE = 140
WORD_CUES_VERSION = 2


@dataclass(frozen=True)
class SubtitleAppearance:
    font: str
    style: str = 'outline'
    size: int = DEFAULT_SUBTITLE_SIZE
    mode: str = 'phrases'
    offset_ms: int = 0

    def __post_init__(self):
        if not isinstance(self.font, str) or not re.fullmatch(r'[\w .-]{1,48}', self.font):
            raise AppError('Выберите шрифт субтитров.')
        if not isinstance(self.style, str) or self.style not in SUBTITLE_STYLES:
            raise AppError('Выберите оформление субтитров.')
        if type(self.size) not in (int, float) or not 60 <= self.size <= 160 or self.size != int(self.size):
            raise AppError('Размер субтитров должен быть от 60% до 160%.')
        if self.mode not in SUBTITLE_MODES:
            raise AppError('Выберите способ показа субтитров.')
        if (type(self.offset_ms) not in (int, float) or not -1500 <= self.offset_ms <= 1500
                or self.offset_ms != int(self.offset_ms)):
            raise AppError('Сдвиг субтитров должен быть от −1500 до +1500 мс.')

    @property
    def cache_options(self):
        # The original cache format omitted 100%; keep those entries compatible.
        options = [] if self.style == 'outline' and self.size == 100 else [self.style, int(self.size)]
        return [*options, *self.timing_cache_options]

    @property
    def timing_cache_options(self):
        options = ['words', WORD_CUES_VERSION] if self.mode == 'words' else []
        if self.offset_ms:
            options.extend(('subtitle-offset', int(self.offset_ms)))
        return options


def check_stop(stop):
    if stop is not None and stop.is_set():
        raise Stopped('Остановлено. Сохранённые этапы будут использованы при возобновлении.')


def command(tool, *args, cwd=None, stop=None, on_wait=None):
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
                    if on_wait is not None:
                        on_wait()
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


def probe(path, stop=None):
    data = json.loads(command('ffprobe', '-v', 'error', '-show_format', '-show_streams',
                              '-of', 'json', *source_args(path), stop=stop))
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
        if word['start'] >= end:
            break
        left = max(start, word['start'])
        right = min(end, word['end'], words[index + 1]['start'] if index + 1 < len(words) else end)
        if right <= left:
            continue
        tokens = word['text'].split()
        if tokens:
            # Whisper occasionally returns several tokens with only one shared time interval.
            step = (right - left) / len(tokens)
            for index_in_word, token in enumerate(tokens):
                text = ''.join(char for char in token if not category(char).startswith('P'))
                if not text:
                    continue
                first = left - start + step * index_in_word
                yield first, first + step, [{'text': text}]


def write_ass(path, words, start, end, width, height, font, *, style='outline', mode='phrases', bottom=None,
              size_percent=DEFAULT_SUBTITLE_SIZE, offset_ms=0):
    vertical = height > width
    size = max(1, round(width * (0.053 if vertical else 0.031) * size_percent / 100))
    if bottom is None:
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
    line_width = round((34 if vertical else 54) * 100 / size_percent)
    cues = word_cues(words, start, end) if mode == 'words' else subtitle_cues(words, start, end, line_width)
    offset = offset_ms / 1000
    for left, right, group in cues:
        first, last = clock_time(left + offset), clock_time(min(end - start, right + offset))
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


def vertical_layout(width, height, layout, focus):
    small_w, small_h = width // 4, height // 4
    background = (f'[bg]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,'
                  f'crop={small_w}:{small_h},gblur=sigma={width / 108:.2f},'
                  f'scale={width}:{height},eq=brightness=-0.18[background]')
    if layout == 'blur':
        return (f'split=2[bg][main];{background};'
                f'[main]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2[whole];'
                '[background][whole]overlay=(W-w)/2:(H-h)/2')

    overview_height = height // 3 // 2 * 2
    overview_top = focus_overview_top(height)
    return (f'split=3[bg][main][overview];{background};'
            f'[main]scale={width}:{width}:force_original_aspect_ratio=increase:force_divisible_by=2,'
            f'crop={width}:{width}:(iw-ow)*{focus / 100:.2f}:(ih-oh)/2[close];'
            '[background][close]overlay=0:0[with_close];'
            f'[overview]scale={width}:{overview_height}:force_original_aspect_ratio=decrease:'
            'force_divisible_by=2[whole];'
            f'[with_close][whole]overlay=(W-w)/2:{overview_top}+({overview_height}-h)/2')


def focus_overview_top(height):
    return round(height * .65)


def webcam_layout(width, height, box, *, game_view=None, focus=50):
    left, top, right, bottom = (coordinate / 1000 for coordinate in box)
    camera_height = int(height * .40) // 2 * 2
    game_height = height - camera_height
    camera = (f'crop=iw*{right - left:.3f}:ih*{bottom - top:.3f}:iw*{left:.3f}:ih*{top:.3f},'
              f'scale={width}:{camera_height}:force_original_aspect_ratio=increase:force_divisible_by=2,'
              f'crop={width}:{camera_height},setsar=1')
    fill = (f'drawbox=x=iw*{left:.3f}:y=ih*{top:.3f}:w=iw*{right - left:.3f}:'
            f'h=ih*{bottom - top:.3f}:color=0x10141c:t=fill')
    if game_view == 'fit':
        game = f'{fill},{vertical_layout(width, game_height, "blur", 50)}'
    elif left <= .035 and right <= .30:
        game = f'crop=iw*{1 - right:.3f}:ih:iw*{right:.3f}:0'
    elif right >= .965 and left >= .70:
        game = f'crop=iw*{left:.3f}:ih:0:0'
    else:
        game = fill
    if game_view != 'fit':
        crop = (f'crop={width}:{game_height}:(iw-ow)*{focus / 100:.2f}:(ih-oh)/2' if game_view == 'crop'
                else f'crop={width}:{game_height}')
        game += (f',scale={width}:{game_height}:force_original_aspect_ratio=increase:force_divisible_by=2,'
                 f'{crop},setsar=1')
    return (f'split=2[camera_src][game_src];[camera_src]{camera}[camera];'
            f'[game_src]{game}[game];[camera][game]vstack')


def tracked_coordinate(points, axis, origin):
    if len(points) == 1:
        return f'{points[0][axis]:.6f}'

    def interval(first, last):
        if last - first == 1:
            t0, t1 = points[first][0] - origin, points[last][0] - origin
            value, target = points[first][axis], points[last][axis]
            if value == target:
                return f'{value:.6f}'
            return f'({value:.6f}+({target - value:.6f})*clip((t-({t0:.6f}))/{t1 - t0:.6f},0,1))'
        middle = (first + last) // 2
        boundary = points[middle][0] - origin
        return f'if(lt(t,{boundary:.6f}),{interval(first, middle)},{interval(middle, last)})'

    return interval(0, len(points) - 1)


def censor_sections(masks, start, end):
    for mask in masks:
        sections = mask['sections']
        for index, section in enumerate(sections):
            until = sections[index + 1]['start'] if index + 1 < len(sections) else mask['end']
            left, right = max(start, section['start']), min(end, until)
            if left < right:
                yield mask['effect'], left, right, section, mask.get('origin') == 'auto'


def padded_mask_size(section):
    w, h = section['size']
    pad_x, pad_y = w * .12, h * .12
    return min(1, w + 2 * pad_x), min(1, h + 2 * pad_y), pad_x, pad_y


def censor_effect(effect):
    return 'gblur=sigma=35:steps=3' if effect == 'blur' else 'pixelize=w=24:h=24'


def censor_filters(sections, start):
    filters = []
    for effect, left, right, section, _ in sections:
        points = section['positions']
        first = max(0, bisect_right(points, left, key=lambda p: p[0]) - 1)
        last = bisect_left(points, right, lo=first, key=lambda p: p[0]) + 1
        points = points[first:last]
        x, y = (tracked_coordinate(points, axis, start) for axis in (1, 2))
        w, h, pad_x, pad_y = padded_mask_size(section)

        def coord(dim, value, pad, size):
            return f'trunc({dim}*clip(({value})-{pad:.6f},0,{1 - size:.6f})/2)*2'

        name = f'censor{len(filters)}'
        active = f'gte(t,{left - start:.6f})*lt(t,{right - start:.6f})'
        filters.append(f'split=2[{name}base][{name}area];[{name}area]'
                       f'crop=w=trunc(iw*{w:.6f}/2)*2:h=trunc(ih*{h:.6f}/2)*2:'
                       f"x='{coord('iw', x, pad_x, w)}':y='{coord('ih', y, pad_y, h)}',"
                       f"{censor_effect(effect)}:enable='{active}'[{name}patch];[{name}base][{name}patch]"
                       f"overlay=x='{coord('main_w', x, pad_x, w)}':y='{coord('main_h', y, pad_y, h)}':"
                       f"enable='{active}'")
    return filters


def mask_frame_bounds(section, time, width, height):
    points = section['positions']
    following = bisect_right(points, time, key=lambda p: p[0])
    t0, x, y = points[max(0, following - 1)]
    if 0 < following < len(points):
        t1, x1, y1 = points[following]
        weight = (time - t0) / (t1 - t0)
        x, y = x + (x1 - x) * weight, y + (y1 - y) * weight
    w, h, pad_x, pad_y = padded_mask_size(section)
    x, y = min(1 - w, max(0, x - pad_x)), min(1 - h, max(0, y - pad_y))
    return raster_bounds((x, y, x + w, y + h), width, height)


def raster_bounds(rectangle, width, height):
    left, top, right, bottom = rectangle
    # Round outward so scaling the mask cannot uncover its edges.
    return (math.floor(left * width), math.floor(top * height),
            math.ceil(right * width) - 1, math.ceil(bottom * height) - 1)


def write_mask_track(path, sections, start, end, fps, stop, protected_webcam):
    from PIL import Image, ImageDraw

    width, height = 192, 108
    blank = Image.new('L', (width, height))
    encoded_blank = BytesIO()
    blank.save(encoded_blank, format='PNG', compress_level=1)
    pending = iter(sorted(sections, key=lambda entry: entry[1]))
    following = next(pending, None)
    active = []
    camera = None
    if protected_webcam:
        camera = raster_bounds([value / 1000 for value in protected_webcam], width, height)
    with path.open('wb') as stream:
        for frame in range(math.ceil(round((end - start) * fps, 6))):
            if frame % fps == 0:
                check_stop(stop)
            time = round(start + frame / fps, 6)
            while following is not None and following[1] <= time:
                active.append(following)
                following = next(pending, None)
            active = [entry for entry in active if time < entry[2]]
            if not active:
                stream.write(encoded_blank.getbuffer())
                continue
            image = blank.copy()
            draw = ImageDraw.Draw(image)
            for _, _, _, section, automatic in active:
                if not camera or automatic:
                    draw.rectangle(mask_frame_bounds(section, time, width, height), fill=255)
            if camera:
                draw.rectangle(camera, fill=0)
                for _, _, _, section, automatic in active:
                    if not automatic:
                        draw.rectangle(mask_frame_bounds(section, time, width, height), fill=255)
            image.save(stream, format='PNG', compress_level=1)


def read_encode_progress(path, duration):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
            statuses = re.findall(rb'(?:^|\n)out_time_us=(\d+)\r?\n', stream.read())
    except (FileNotFoundError, PermissionError):
        return 0.0
    return min(1.0, int(statuses[-1]) / 1_000_000 / duration) if statuses else 0.0


def render(path, output, *, start, end, video_index, audio_track, dimensions, layout,
           words, subtitles, font, encoder, signature, preview=False, stop=None,
           subtitle_style='outline', subtitle_mode='phrases', subtitle_size=DEFAULT_SUBTITLE_SIZE,
           focus=50, webcam_box=None,
           masks=(), subtitle_offset_ms=0, banner=None, banner_scale=DEFAULT_SCALE, on_render=None, protected_webcam=None,
           game_view=None, text_overlays=(), pad_video=False, silent_audio=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = dimensions
    filters = []
    fps = 20 if preview else 30
    sections = list(censor_sections(masks, start, end)) if layout != 'original' else []
    grouped_masks = len(sections) > 6 or (protected_webcam and any(entry[4] for entry in sections))
    masking = [] if grouped_masks else censor_filters(sections, start)
    if layout == 'original':
        if width % 2 or height % 2:
            width += width % 2
            height += height % 2
            filters.append('pad=ceil(iw/2)*2:ceil(ih/2)*2')
    else:
        normalization = [f'fps={fps}', "scale='max(2,trunc(iw*sar/2)*2)':ih", 'setsar=1']
        if not grouped_masks:
            filters.extend(normalization)
            filters.extend(masking)
        if layout == 'webcam':
            filters.append(webcam_layout(width, height, webcam_box, game_view=game_view, focus=focus))
        elif layout in ('blur', 'focus'):
            filters.append(vertical_layout(width, height, layout, focus))
        else:
            aspect = 'increase' if layout == 'crop' else 'decrease'
            filters.append(f'scale={width}:{height}:force_original_aspect_ratio={aspect}:force_divisible_by=2')
            filters.append(f'crop={width}:{height}' if layout == 'crop'
                           else f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black')
    if pad_video:
        filters.append('tpad=stop_mode=clone:stop=-1')
    with tempfile.TemporaryDirectory(prefix='render-', dir=output.parent) as scratch:
        cwd = Path(scratch)
        if subtitles and words:
            caption_bottom = height - focus_overview_top(height) + round(height * .015) if layout == 'focus' else None
            if layout == 'webcam':
                caption_bottom = round(height * .12)
            write_ass(cwd / 'captions.ass', words, start, end, width, height, font,
                      style=subtitle_style, mode=subtitle_mode, bottom=caption_bottom, size_percent=subtitle_size,
                      offset_ms=subtitle_offset_ms)
            filters.append('ass=captions.ass')
        temp = cwd / 'video.mp4'
        args = ['-nostdin', '-hide_banner', '-v', 'error', '-y', '-ss', f'{start:.3f}',
                *source_args(path)]
        video_stream = f'0:{video_index}'
        graph = []
        input_index = 1
        if grouped_masks:
            # Keep the size of the filter graph independent of the number of moving masks.
            graph.append(f'[{video_stream}]{",".join(normalization)}[normalized]')
            video_stream = 'normalized'
            args.extend(['-filter_complex_threads', '2'])
            for effect in ('pixel', 'blur'):
                group = [entry for entry in sections if entry[0] == effect]
                if not group:
                    continue
                track = cwd / f'mask-{effect}.png'
                write_mask_track(track, group, start, end, fps, stop, protected_webcam)
                args.extend(['-protocol_whitelist', 'file', '-f', 'image2pipe', '-framerate', fps,
                             '-c:v', 'png', '-i', track])
                graph.extend([
                    f'[{video_stream}]split=3[{effect}base][{effect}source][{effect}ref]',
                    f'[{input_index}:v][{effect}ref]scale=w=rw:h=rh:flags=neighbor,format=gray[{effect}alpha]',
                    f'[{effect}source]{censor_effect(effect)}[{effect}ed]',
                    f'[{effect}ed][{effect}alpha]alphamerge[{effect}patch]',
                    f'[{effect}base][{effect}patch]overlay=0:0[{effect}masked]',
                ])
                video_stream = f'{effect}masked'
                input_index += 1
        if grouped_masks or banner is not None or text_overlays:
            graph.append(f'[{video_stream}]{",".join(filters) or "null"}[framed]')
            video_stream = 'framed'
        if banner is not None:
            vertical = height > width
            scale = banner_scale / 100
            banner_width = max(2, round(width * (.64 if vertical else .33) * scale))
            banner_height = max(2, round(height * (.12 if vertical else .14) * scale))
            graph.extend([
                f'[{input_index}:v]scale={banner_width}:{banner_height}:force_original_aspect_ratio=decrease,format=rgba[badge]',
                f'[{video_stream}][badge]overlay=x=(main_w-overlay_w)/2:y=(main_h-overlay_h)/2:repeatlast=1[branded]',
            ])
            args.extend(['-protocol_whitelist', 'file', '-f', 'image2', '-pattern_type', 'none', '-i', banner])
            video_stream = 'branded'
            input_index += 1
        if text_overlays:
            overlay = cwd / 'custom-text.png'
            write_overlay(overlay, width, height, text_overlays)
            args.extend(['-protocol_whitelist', 'file', '-f', 'image2', '-pattern_type', 'none', '-i', overlay])
            graph.append(f'[{video_stream}][{input_index}:v]overlay=0:0:repeatlast=1[withtext]')
            video_stream = 'withtext'
            input_index += 1
        if silent_audio:
            args.extend(['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo'])
        if graph:
            video_stream = f'[{video_stream}]'
            (cwd / 'video-filter.txt').write_text(';'.join(graph), encoding='ascii')
            args.extend(['-/filter_complex', 'video-filter.txt'])
        args.extend(['-t', f'{end - start:.3f}', '-map', video_stream, '-map_metadata', '-1', '-map_chapters', '-1',
                     '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-g', '60',
                     '-video_track_timescale', '90000', '-movflags', '+faststart'])
        if not graph and masking:
            (cwd / 'video-filter.txt').write_text(','.join(filters), encoding='ascii')
            args.extend(['-/filter:v', 'video-filter.txt'])
        elif not graph and filters:
            args.extend(['-vf', ','.join(filters)])
        if layout == 'original':
            args.extend(['-fps_mode', 'passthrough', '-map', '0:a', '-c:a', 'aac', '-b:a', '192k'])
        elif audio_track is not None or silent_audio:
            audio_stream = f'{input_index}:a:0' if silent_audio else f'0:a:{audio_track}'
            args.extend(['-map', audio_stream, '-af', 'aresample=48000:async=1:first_pts=0,apad',
                         '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '160k'])
        progress_file = cwd / 'encode-progress.txt'
        last_progress = 0.0

        def update_progress():
            nonlocal last_progress
            fraction = read_encode_progress(progress_file, end - start)
            if last_progress < fraction < 1:
                last_progress = fraction
                on_render(fraction)

        if on_render is not None:
            args.extend(['-stats_period', '0.5', '-progress', progress_file.name])
        on_wait = update_progress if on_render is not None else None
        if encoder == 'h264_nvenc':
            try:
                command('ffmpeg', *args, '-c:v', encoder, '-preset', 'p2' if preview else 'p5',
                        '-rc', 'vbr', '-cq', '23' if preview else '20', '-b:v', '0', temp, cwd=cwd, stop=stop,
                        on_wait=on_wait)
            except Stopped:
                raise
            except AppError as exc:
                LOG.warning('Повтор кодирования через libx264: %s', exc)
                encoder = 'libx264'
        if encoder == 'libx264':
            command('ffmpeg', *args, '-c:v', encoder, '-preset', 'ultrafast' if preview else 'veryfast',
                    '-crf', '25' if preview else '20', temp, cwd=cwd, stop=stop, on_wait=on_wait)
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
