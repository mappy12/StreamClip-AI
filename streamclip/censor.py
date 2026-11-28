from pathlib import Path
import tempfile
from uuid import uuid4

from .media import check_stop, command, source_args
from .settings import AppError
from .storage import check_source, file_lock, key, read_json, write_json


EFFECTS = {'blur': 'Размытие', 'pixel': 'Пикселизация'}
MOVEMENT = [('Отслеживать объект', 'track'), ('Закрепить область', 'fixed')]
TRACK_RATE = 8
TRACK_SCALE = "scale='min(iw*sar,480)':-2,setsar=1"


def mask_file(job, candidate_id):
    return job.directory / 'censor' / f'{key(candidate_id)}.json'


def load_masks(job, candidate_id):
    path = mask_file(job, candidate_id)
    return read_json(path) if path.is_file() else []


def replace_automatic_masks(existing, detected):
    return [mask for mask in existing if mask.get('origin') != 'auto'] + detected


def save_automatic_masks(job, candidate_id, detected):
    with file_lock(job.directory / '.lock'):
        check_source(job.meta['source'])
        masks = replace_automatic_masks(load_masks(job, candidate_id), detected)
        write_json(mask_file(job, candidate_id), masks)
        return masks


def find_mask(masks, identifier):
    mask = next((item for item in masks if item['id'] == identifier), None)
    if mask is None:
        raise AppError('Выберите сохранённую маску.')
    return mask


def frame_at(job, time, stop=None):
    from PIL import Image

    if not 0 <= time < job.duration:
        raise AppError('Укажите время кадра внутри записи.')
    check_source(job.meta['source'])
    with tempfile.TemporaryDirectory(prefix='censor-frame-', dir=job.directory) as scratch:
        path = Path(scratch) / 'frame.png'
        command('ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{time:.3f}', *source_args(job.source),
                '-map', f'0:{job.meta["video_index"]}', '-vf', TRACK_SCALE, '-frames:v', '1', path, stop=stop)
        if not path.is_file():
            raise AppError('Кадр недоступен. Попробуйте указать время чуть раньше.')
        with Image.open(path) as image:
            return image.convert('RGB')


def match_box(image, template, offsets, previous, size):
    import numpy as np

    x, y = previous
    width, height = size
    max_x, max_y = image.shape[1] - width, image.shape[0] - height
    rows, columns = offsets

    def best(left, top, rx, ry, step):
        xs = np.arange(max(0, left - rx), min(max_x, left + rx) + 1, step)
        ys = np.arange(max(0, top - ry), min(max_y, top + ry) + 1, step)
        xs, ys = np.meshgrid(xs, ys)
        xs, ys = xs.ravel(), ys.ravel()
        patches = image[ys[:, None] + rows, xs[:, None] + columns]
        errors = np.abs(patches - template).mean(axis=1)
        scores = errors + .045 * (np.abs(xs - x) + np.abs(ys - y))
        winner = int(scores.argmin())
        return int(xs[winner]), int(ys[winner]), float(errors[winner])

    coarse = best(x, y, max(28, min(72, width)), max(24, min(64, height)), 4)
    return best(coarse[0], coarse[1], 4, 4, 1)


def tracking_frames(job, start, end, directory, stop):
    command('ffmpeg', '-nostdin', '-v', 'error', '-filter_threads', '1', '-threads', '2',
            '-ss', f'{start:.3f}', '-t', f'{end - start:.3f}', *source_args(job.source),
            '-map', f'0:{job.meta["video_index"]}', '-vf', f'fps={TRACK_RATE}:start_time=0,{TRACK_SCALE}',
            '-q:v', '2', '-start_number', '0', directory / '%08d.jpg', stop=stop)
    frames = sorted(directory.glob('*.jpg'))
    if not frames:
        raise AppError('В этом интервале не удалось получить кадры.')
    return frames


def fixed_section(start, rectangle):
    left, top, right, bottom = rectangle
    return {'start': start, 'size': [round(right - left, 6), round(bottom - top, 6)],
            'positions': [[start, round(left, 6), round(top, 6)]], 'uncertain': None}


def follow(job, start, end, rectangle, stop, report):
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix='censor-track-', dir=job.directory) as scratch:
        frames = tracking_frames(job, start, end, Path(scratch), stop)

        def pixels(path):
            with Image.open(path) as image:
                return np.array(image.convert('L'), dtype=np.int16)

        frame = pixels(frames[0])
        height, width = frame.shape
        left, top, right, bottom = rectangle
        x, y = round(left * width), round(top * height)
        w, h = round(right * width) - x, round(bottom * height) - y
        if min(w, h) < 8:
            raise AppError('Выделите область крупнее, захватив немного пространства вокруг объекта.')
        rows, columns = np.meshgrid(np.linspace(0, h - 1, min(h, 20), dtype=int),
                                    np.linspace(0, w - 1, min(w, 20), dtype=int), indexing='ij')
        rows, columns = rows.ravel(), columns.ravel()
        template = frame[y + rows, x + columns]
        positions = [[start, round(x / width, 6), round(y / height, 6)]]
        if template.std() < 6:
            return {**fixed_section(start, rectangle), 'uncertain': start}
        uncertain = None
        report(.15, 'Отслеживаю область по кадрам…')
        for index, path in enumerate(frames[1:], 1):
            check_stop(stop)
            if index % (2 * TRACK_RATE) == 0:
                report(.15 + .8 * index / len(frames), 'Отслеживаю область по кадрам…')
            frame = pixels(path)
            time = round(start + index / TRACK_RATE, 6)
            if time >= end:
                break
            next_x, next_y, error = match_box(frame, template, (rows, columns), (x, y), (w, h))
            if error <= 29:
                x, y = next_x, next_y
                current = frame[y + rows, x + columns]
                if error <= 15:
                    template = (7 * template + current) // 8
            elif uncertain is None:
                uncertain = time
            positions.append([time, round(x / width, 6), round(y / height, 6)])
        if end - positions[-1][0] > 2 / TRACK_RATE and uncertain is None:
            uncertain = positions[-1][0]
        return {'start': start, 'size': [round(w / width, 6), round(h / height, 6)],
                'positions': positions, 'uncertain': uncertain}


def save_mask(job, candidate_id, identifier, start, end, rectangle, effect, stop, report, *, movement='track'):
    if effect not in EFFECTS:
        raise AppError('Выберите размытие или пикселизацию.')
    if movement not in ('track', 'fixed'):
        raise AppError('Выберите, должна ли маска двигаться.')
    if abs(end - job.duration) <= .000501:
        end = job.duration
    if not (0 <= start < end <= job.duration and end - start >= .125):
        raise AppError('Укажите конец после выбранного кадра, внутри записи.')
    left, top, right, bottom = rectangle
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise AppError('Отметьте два противоположных угла области на кадре.')
    with file_lock(job.directory / '.lock'):
        check_source(job.meta['source'])
        masks = load_masks(job, candidate_id)
        if identifier is None:
            mask = {'id': uuid4().hex[:12], 'start': start, 'sections': []}
            masks.append(mask)
        else:
            mask = find_mask(masks, identifier)
            if not mask['start'] <= start <= mask['end']:
                raise AppError('Для поправки выберите кадр внутри времени этой маски.')
        section = (fixed_section(start, rectangle) if movement == 'fixed'
                   else follow(job, start, end, rectangle, stop, report))
        check_stop(stop)
        check_source(job.meta['source'])
        earlier = [item for item in mask['sections'] if item['start'] < start]
        mask.pop('origin', None)
        mask.update(end=end, effect=effect, movement=movement, sections=[*earlier, section])
        write_json(mask_file(job, candidate_id), masks)
        return mask, masks


def remove_mask(job, candidate_id, identifier):
    with file_lock(job.directory / '.lock'):
        masks = load_masks(job, candidate_id)
        masks.remove(find_mask(masks, identifier))
        write_json(mask_file(job, candidate_id), masks)
        return masks


def mask_warnings(mask):
    sections = mask['sections']
    for index, section in enumerate(sections):
        end = sections[index + 1]['start'] if index + 1 < len(sections) else mask['end']
        if section['uncertain'] is not None and section['uncertain'] < end:
            yield section['uncertain']
