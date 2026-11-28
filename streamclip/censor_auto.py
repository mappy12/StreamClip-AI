from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from statistics import median
import tempfile
from uuid import uuid4

from .censor import EFFECTS, TRACK_RATE, tracking_frames
from .media import check_stop
from .settings import AppError
from .storage import check_source, file_lock
from .webcam import cached_webcam


MODEL_PATH = Path('.tools/censor/320n.onnx')
MODEL_SHA256 = 'c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f'
MODEL_SIZE = 320
# The remaining model classes include faces, covered areas and ordinary exposed skin.
EXPOSED_CLASSES = frozenset({2, 3, 4, 6, 14})
SCAN_THRESHOLD = .26
SINGLE_FRAME_THRESHOLD = .60
CONFIRMED_THRESHOLD = .50
SENSITIVITIES = [('Меньше ложных срабатываний', 'confirmed'), ('Больше находок', 'sensitive')]
MAX_GAP = 3 / TRACK_RATE
SETUP_MESSAGE = 'Для автоцензуры один раз запустите «Setup automatic censorship.cmd».'


@dataclass(frozen=True)
class Detection:
    label: int
    score: float
    box: tuple[float, float, float, float]


def box_overlap(first, second):
    ax, ay, ar, ab = first
    bx, by, br, bb = second
    intersection = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    return intersection / ((ar - ax) * (ab - ay) + (br - bx) * (bb - by) - intersection)


def decode_boxes(output, width, height):
    import numpy as np

    if output.ndim != 3 or output.shape[0:2] != (1, 22):
        raise AppError('Неожиданный формат результата модели автоцензуры.')
    predictions = output[0].T
    classes = predictions[:, 4:].argmax(axis=1)
    scores = predictions[np.arange(len(predictions)), classes + 4]
    ordered = np.argsort(-scores)
    kept = []
    for index in ordered:
        score = float(scores[index])
        if score < SCAN_THRESHOLD:
            break
        if not math.isfinite(score) or classes[index] not in EXPOSED_CLASSES:
            continue
        x, y, w, h = map(float, predictions[index, :4])
        if not all(map(math.isfinite, (x, y, w, h))):
            continue
        box = (max(0, (x - w / 2) / width), max(0, (y - h / 2) / height),
               min(1, (x + w / 2) / width), min(1, (y + h / 2) / height))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if all(box_overlap(box, item.box) < .5 for item in kept):
            kept.append(Detection(int(classes[index]), score, box))
    return kept


class NudeDetector:
    def __init__(self, root):
        model = root / MODEL_PATH
        if not model.is_file():
            raise AppError(SETUP_MESSAGE)
        with model.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        if digest != MODEL_SHA256:
            raise AppError(f'Повреждён файл модели автоцензуры. {SETUP_MESSAGE}')
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise AppError(SETUP_MESSAGE) from exc
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, path):
        import numpy as np
        from PIL import Image

        with Image.open(path) as source:
            scale = MODEL_SIZE / max(source.size)
            width, height = (max(1, round(side * scale)) for side in source.size)
            canvas = Image.new('RGB', (MODEL_SIZE, MODEL_SIZE))
            canvas.paste(source.convert('RGB').resize((width, height), Image.Resampling.BILINEAR))
        frame = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        output, = self.session.run(None, {self.input_name: frame})
        return decode_boxes(output, width, height)


def match_score(first, second):
    overlap = box_overlap(first, second)
    if overlap >= .15:
        return overlap
    ax, ay, ar, ab = first
    bx, by, br, bb = second
    move_x, move_y = abs(ax + ar - bx - br) / 2, abs(ay + ab - by - bb) / 2
    if move_x <= .55 * max(ar - ax, br - bx) and move_y <= .55 * max(ab - ay, bb - by):
        return .1
    return 0


def associate_frames(frames):
    active = []
    for time, detections in frames:
        expired = [track for track in active if time - track[-1][0] > MAX_GAP + 1e-6]
        yield from expired
        active = [track for track in active if time - track[-1][0] <= MAX_GAP + 1e-6]
        scores = sorted(((match_score(track[-1][1].box, detection.box), i, j)
                         for i, track in enumerate(active) for j, detection in enumerate(detections)
                         if track[-1][1].label == detection.label), reverse=True)
        matched_tracks, matched_boxes = set(), set()
        for score, i, j in scores:
            if score and i not in matched_tracks and j not in matched_boxes:
                active[i].append((time, detections[j]))
                matched_tracks.add(i)
                matched_boxes.add(j)
        active.extend([(time, detection)] for j, detection in enumerate(detections) if j not in matched_boxes)
    yield from active


def track_mask(track, start, end, effect):
    width = max(item.box[2] - item.box[0] for _, item in track)
    height = max(item.box[3] - item.box[1] for _, item in track)
    positions = []
    for time, item in track:
        x, y, right, bottom = item.box
        left = min(1 - width, max(0, (x + right - width) / 2))
        top = min(1 - height, max(0, (y + bottom - height) / 2))
        positions.append([time, round(left, 6), round(top, 6)])
    first = max(start, track[0][0] - 1 / TRACK_RATE)
    last = min(end, track[-1][0] + 2 / TRACK_RATE)
    return {'id': uuid4().hex[:12], 'origin': 'auto', 'start': first, 'end': last, 'effect': effect,
            'confidence': round(median(item.score for _, item in track), 2),
            'sections': [{'start': first, 'size': [round(width, 6), round(height, 6)], 'positions': positions,
                          'uncertain': None}]}


def detect_masks(settings, job, start, end, effect, stop, report, *, sensitivity='confirmed', detector=None):
    if effect not in EFFECTS:
        raise AppError('Выберите размытие или пикселизацию.')
    if sensitivity not in dict(SENSITIVITIES).values():
        raise AppError('Выберите чувствительность автоцензуры.')
    confirmed = sensitivity == 'confirmed'
    check_stop(stop)
    if detector is None:
        detector = NudeDetector(settings.root)
    with file_lock(job.directory / '.lock'):
        check_source(job.meta['source'])
        camera = cached_webcam(job, start, end)
        if camera:
            x0, y0, x1, y1 = (value / 1000 for value in camera)
        with tempfile.TemporaryDirectory(prefix='censor-auto-', dir=job.directory) as scratch:
            report(.05, 'Читаю кадры клипа…')
            paths = tracking_frames(job, start, end, Path(scratch), stop)

            def scan():
                for index, path in enumerate(paths):
                    check_stop(stop)
                    time = round(start + index / TRACK_RATE, 6)
                    if time >= end:
                        break
                    if index % TRACK_RATE == 0:
                        report(.15 + .8 * index / len(paths), 'Ищу области для цензуры…')
                    detections = detector.detect(path)
                    if camera:
                        detections = [item for item in detections
                                      if not (x0 <= item.box[0] and y0 <= item.box[1]
                                              and item.box[2] <= x1 and item.box[3] <= y1)]
                    if confirmed:
                        detections = [item for item in detections if item.score >= CONFIRMED_THRESHOLD]
                    yield time, detections

            masks = [track_mask(track, start, end, effect) for track in associate_frames(scan())
                     if len(track) >= 2 or (not confirmed and track[0][1].score >= SINGLE_FRAME_THRESHOLD)]
        check_stop(stop)
        check_source(job.meta['source'])
    return sorted(masks, key=lambda mask: (mask['start'], mask['end']))
