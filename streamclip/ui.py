from contextlib import contextmanager
from dataclasses import replace
import logging
import os
import re
from threading import Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace

from . import banner, censor, censor_auto, pipeline, series
from .media import SubtitleAppearance, validate_bounds
from .pacing import EDIT_MODES
from .settings import AnalysisOptions, AppError, MODELS, RECORDING_TYPES, Stopped
from .storage import list_jobs, load_job


LOG = logging.getLogger(__name__)
LABELS = {'pending': 'На проверке', 'approved': 'Одобрен', 'rejected': 'Отклонён'}
NEW = '+'
EXPORT_ALL = '*'
TAB_CLOSE_DELAY = 8
ANALYSIS_MODES = [('Только речь', 'speech'), ('Речь и картинка · быстро', 'fast'),
                  ('Речь и картинка · подробно', 'detail')]
FRAME_LAYOUTS = [('Целиком с полями', 'fit'), ('Обрезка по центру', 'crop'),
                 ('Весь кадр на размытом фоне · Shorts', 'blur'),
                 ('Крупный план + весь кадр · Shorts', 'focus'), ('Веб-камера сверху · Shorts', 'webcam')]
ENCODERS = [('Авто (NVENC)', 'auto'), ('CPU', 'cpu')]
SERIES_PROFILES = [('Стандартный', 'default'), ('RTX 3070 · 8 ГБ', '3070')]


def format_edit_time(value):
    ticks = round(abs(value) * 1000)
    seconds, fraction = divmod(ticks, 1000)
    minutes, seconds = divmod(seconds, 60)
    sign = '-' if value < 0 and ticks else ''
    suffix = f',{fraction:03d}'.rstrip('0') if fraction else ''
    return f'{sign}{minutes:02d}:{seconds:02d}{suffix}'


def parse_edit_time(value):
    match = re.fullmatch(r'([-−]?)([0-9]{1,9}):([0-9]{1,2})([,.][0-9]{1,3})?', (value or '').strip())
    if not match or int(match[3]) >= 60:
        raise AppError('Укажи время в формате ММ:СС, например 01:25 или 00:12,5.')
    sign, minutes, seconds, fraction = match.groups()
    whole = 60 * int(minutes) + int(seconds)
    total = whole + (float(fraction.replace(',', '.')) if fraction else 0)
    return -total if sign else total


def next_pending(rows, current):
    index = next((i for i, row in enumerate(rows) if row['id'] == current), -1)
    return next((row['id'] for row in rows[index + 1:] + rows[:index + 1]
                 if row['status'] == 'pending'), None)


def offline_environment(settings, *, series_mode=False):
    os.environ.update({
        'GRADIO_ANALYTICS_ENABLED': 'False',
        'GRADIO_SHARE': 'False',
        'GRADIO_SERVER_NAME': '127.0.0.1',
        'GRADIO_TEMP_DIR': str(settings.work / ('http-shorts' if series_mode else 'http')),
        'HF_HUB_DISABLE_TELEMETRY': '1',
        'HF_HUB_OFFLINE': '1',
        'DO_NOT_TRACK': '1',
        'OTEL_SDK_DISABLED': 'true',
    })
    for name in ('GRADIO_ALLOWED_PATHS', 'GRADIO_BLOCKED_PATHS', 'GRADIO_SSR_MODE', 'GRADIO_NODE_SERVER_NAME',
                 'GRADIO_WATCH_DIRS', 'GRADIO_ROOT_PATH'):
        os.environ.pop(name, None)
    for name in ('NO_PROXY', 'no_proxy'):
        entries = [x for x in os.environ.get(name, '').split(',') if x]
        os.environ[name] = ','.join(dict.fromkeys(['127.0.0.1', 'localhost', *entries]))


class ActiveWork:
    def __init__(self):
        self.lock = Lock()
        self.stop = None
        self.finished = Event()
        self.finished.set()
        self.closing = False

    @contextmanager
    def begin(self):
        with self.lock:
            if self.closing:
                raise AppError('Приложение закрывается.')
            if self.stop is not None:
                raise AppError('Уже идёт другая операция.')
            stop = self.stop = Event()
            self.finished.clear()
        try:
            yield stop
        finally:
            with self.lock:
                self.stop = None
                self.finished.set()

    def cancel(self):
        with self.lock:
            if self.stop is None:
                return 'Нет активной операции.'
            self.stop.set()
        return 'Останавливаю. Если идёт анализ, текущий блок будет сохранён.'

    def shutdown(self):
        with self.lock:
            self.closing = True
            if self.stop is not None:
                self.stop.set()
        self.finished.wait()


class BrowserSessions:
    def __init__(self):
        self.lock = Lock()
        self.tabs = set()
        self.last_closed = None

    def opened(self, session):
        if session:
            with self.lock:
                self.tabs.add(session)
                self.last_closed = None

    def closed(self, session):
        with self.lock:
            if session in self.tabs:
                self.tabs.remove(session)
                if not self.tabs:
                    self.last_closed = monotonic()

    def should_exit(self):
        with self.lock:
            return self.last_closed is not None and monotonic() - self.last_closed >= TAB_CLOSE_DELAY


CSS = """
.gradio-container {
    width: 100%;
    max-width: 1300px !important;
    margin-inline: auto !important;
}
#hero { padding: 10px 0 2px; overflow: visible !important; }
#hero h1 {
    margin: 0;
    color: var(--body-text-color);
    font-size: clamp(1.75rem, 4vw, 2.5rem);
    font-weight: var(--prose-header-text-weight, 600);
    letter-spacing: -.045em;
    line-height: 1.1;
}
#viewer { min-height: 250px; }
footer { display: none !important; }
"""


def build_ui(settings, *, active=None, sessions=None, series_mode=False):
    offline_environment(settings, series_mode=series_mode)
    import gradio as gr

    if active is None:
        active = ActiveWork()

    def subtitle_appearance_controls(default_mode):
        fonts = list(dict.fromkeys([settings.font, 'Arial', 'Segoe UI', 'Verdana', 'Tahoma', 'Trebuchet MS']))
        mode = gr.Radio([('По одному слову', 'words'), ('Короткими фразами', 'phrases')],
                        label='Показ', value=default_mode)
        with gr.Row():
            style = gr.Dropdown([('Белый с обводкой', 'outline'), ('Жёлтый с обводкой', 'yellow'),
                                 ('Белый на полупрозрачной подложке', 'box'),
                                 ('Белый на чёрной подложке', 'solid_box')], label='Стиль', value='outline')
            font = gr.Dropdown(fonts, label='Шрифт', value=settings.font, allow_custom_value=True)
        size = gr.Slider(60, 160, step=5, value=100, label='Размер шрифта, %')
        offset = gr.Slider(-1500, 1500, step=10, value=0, label='Сдвиг субтитров, мс',
                           info='Отрицательное значение показывает текст раньше, положительное — позже.')
        return mode, style, font, size, offset

    def report_to(status, progress):
        def report(value, message):
            status[:] = [message]
            progress(value, desc=message)
        return report

    def mask_interval(mask, origin):
        return f'{format_edit_time(mask["start"] - origin)}–{format_edit_time(mask["end"] - origin)}'

    def mask_choices(masks, origin=0, selected=NEW):
        choices = [('Новая маска', NEW)]
        choices.extend((f'{index}. {mask_interval(mask, origin)} · {censor.EFFECTS[mask["effect"]]}', mask['id'])
                       for index, mask in enumerate(masks, 1))
        return gr.update(choices=choices, value=selected)

    def saved_mask_summary(masks):
        summary = f'Сохранено масок для этого клипа: **{len(masks)}**.'
        if any(next(censor.mask_warnings(mask), None) is not None for mask in masks):
            summary += ' Проверьте маски с неуверенным отслеживанием в предпросмотре.'
        return summary

    def mask_fields(job, row, selected=NEW):
        if row is None:
            return mask_choices([]), '00:00', '', 'blur', 'track', None, None, '', 'Сначала сохраните клип.'
        first, _ = pipeline.original_bounds(row)
        masks = censor.load_masks(job, row['id'])
        summary = saved_mask_summary(masks)
        if selected == NEW:
            return (mask_choices(masks, first), format_edit_time(row['start'] - first), format_edit_time(row['end'] - first),
                    'blur', 'track', None, None, '', summary)
        mask = censor.find_mask(masks, selected)
        warning = next(censor.mask_warnings(mask), None)
        time = mask['start'] if warning is None else warning
        message = ('Укажите кадр, с которого хотите поправить маску.' if warning is None else
                   f'Проверьте отслеживание с {format_edit_time(warning - first)}.')
        return (mask_choices(masks, first, selected), format_edit_time(time - first), format_edit_time(mask['end'] - first),
                mask['effect'], mask.get('movement', 'track'), None, None, message, summary)

    def mask_candidate(job_id, selected):
        if not selected or selected == NEW:
            raise AppError('Сначала сохраните клип.')
        job = load_job(settings, job_id)
        return job, pipeline.find_candidate(job.candidates(), selected)

    def select_mask(job_id, selected, identifier):
        try:
            return mask_fields(*mask_candidate(job_id, selected), identifier)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def load_mask_frame(job_id, selected, position, progress=gr.Progress()):
        try:
            job, row = mask_candidate(job_id, selected)
            origin = pipeline.original_bounds(row)[0]
            time = round(origin + parse_edit_time(position), 6)
            with active.begin() as stop:
                progress(0, desc='Открываю кадр…')
                image = censor.frame_at(job, time, stop)
            frame = {'job': job_id, 'clip': selected, 'time': time, 'image': image, 'points': []}
            return frame, image, 'Нажмите на первый угол области, которую нужно скрыть.'
        except (AppError, OSError) as exc:
            return None, None, str(exc)

    def mark_mask_corner(frame, event: gr.SelectData):
        from PIL import ImageDraw

        if frame is None:
            return gr.skip(), gr.skip(), 'Сначала откройте кадр.'
        image = frame['image'].copy()
        x, y = event.index
        corner = (max(0, min(image.width, x)), max(0, min(image.height, y)))
        points = [*frame['points'], corner] if len(frame['points']) == 1 else [corner]
        painter = ImageDraw.Draw(image)
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            painter.rectangle((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), outline='#33e4da', width=2)
            message = 'Область выбрана. Нажмите «Сохранить маску».'
        else:
            painter.ellipse((x - 4, y - 4, x + 4, y + 4), fill='#33e4da')
            message = 'Нажмите на противоположный угол области.'
        return {**frame, 'points': points}, image, message

    def track_mask(job_id, selected, identifier, frame, position, finish, effect, movement, progress=gr.Progress()):
        try:
            job, row = mask_candidate(job_id, selected)
            origin = pipeline.original_bounds(row)[0]
            start = round(origin + parse_edit_time(position), 6)
            end = round(origin + parse_edit_time(finish), 6)
            if (frame is None or frame['job'] != job_id or frame['clip'] != selected or frame['time'] != start
                    or len(frame['points']) != 2):
                raise AppError('Откройте кадр на выбранном времени и отметьте два угла области.')
            image = frame['image']
            (x1, y1), (x2, y2) = frame['points']
            if min(abs(x2 - x1), abs(y2 - y1)) < 8:
                raise AppError('Выделите область крупнее, захватив немного пространства вокруг объекта.')
            rectangle = (min(x1, x2) / image.width, min(y1, y2) / image.height,
                         max(x1, x2) / image.width, max(y1, y2) / image.height)
            with active.begin() as stop:
                if movement == 'track':
                    progress(0, desc='Читаю кадры выбранного интервала…')
                mask, masks = censor.save_mask(job, selected, None if identifier == NEW else identifier,
                                              start, end, rectangle, effect, stop,
                                              lambda value, text: progress(value, desc=text), movement=movement)
            message = 'Маска сохранена. Обновите предпросмотр клипа.'
            warning = next(censor.mask_warnings(mask), None)
            last = mask['sections'][-1]
            if last['uncertain'] == last['start'] and len(last['positions']) == 1:
                message += ' На первом кадре мало деталей для отслеживания. Маска закреплена в выбранной области.'
            elif warning is not None:
                message += f' Проверьте маску с {format_edit_time(warning - origin)}.'
            return mask_choices(masks, origin, mask['id']), message, saved_mask_summary(masks), None, None
        except (AppError, OSError) as exc:
            return gr.skip(), str(exc), gr.skip(), gr.skip(), gr.skip()

    def delete_mask(job_id, selected, identifier):
        try:
            job, row = mask_candidate(job_id, selected)
            censor.remove_mask(job, row['id'], identifier)
            return (*mask_fields(job, row), None, None)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def clear_detection(message=''):
        return None, gr.update(choices=[], value=[], visible=False), gr.update(interactive=False), message

    def scan_masks(job_id, selected, start, end, effect, sensitivity, progress=gr.Progress()):
        try:
            job, row = mask_candidate(job_id, selected)
            origin = pipeline.original_bounds(row)[0]
            left, right = validate_bounds(parse_edit_time(start), parse_edit_time(end), job.duration, origin=origin)
            with active.begin() as stop:
                found = censor_auto.detect_masks(settings, job, left, right, effect, stop,
                                                 lambda value, message: progress(value, desc=message),
                                                 sensitivity=sensitivity)
            if not found:
                return clear_detection('Автопоиск не нашёл областей в выбранных границах. Можно добавить ручную маску.')
            choices = [(f'{index}. {mask_interval(mask, origin)} · уверенность модели {mask["confidence"]:.0%}', mask['id'])
                       for index, mask in enumerate(found, 1)]
            draft = {'job': job_id, 'clip': selected, 'masks': found}
            return (draft, gr.update(choices=choices, value=[identifier for _, identifier in choices], visible=True),
                    gr.update(interactive=True), f'Найдено областей: {len(found)}. Сохраните нужные маски для экспорта.')
        except (AppError, OSError) as exc:
            return gr.skip(), gr.skip(), gr.skip(), str(exc)
        except Exception:
            LOG.exception('Ошибка автоцензуры')
            log_name = 'streamclip-shorts.log' if series_mode else 'streamclip.log'
            return gr.skip(), gr.skip(), gr.skip(), f'Ошибка автоцензуры. Подробности в work/{log_name}.'

    def chosen_masks(job_id, selected, draft, checked, effect):
        if draft is None or (draft['job'], draft['clip']) != (job_id, selected):
            return None
        return [{**mask, 'effect': effect} for mask in draft['masks'] if mask['id'] in (checked or ())]

    def accept_masks(job_id, selected, draft, checked, effect):
        try:
            job, row = mask_candidate(job_id, selected)
            approved = chosen_masks(job_id, selected, draft, checked, effect)
            if not approved:
                raise AppError('Отметьте хотя бы одну найденную область.')
            masks = censor.save_automatic_masks(job, selected, approved)
            return (*clear_detection('Маски готовы к экспорту. Обновите предпросмотр.'),
                    mask_choices(masks, pipeline.original_bounds(row)[0]), saved_mask_summary(masks), None, None)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def banner_fields(job):
        saved_banner = banner.load_banner(job)
        can_edit = saved_banner is not None
        fields = (gr.update(visible=banner.supports_banner(job)), saved_banner.name if can_edit else '',
                  gr.update(interactive=can_edit))
        if job.is_series:
            fields += (gr.update(value=saved_banner.scale if can_edit else banner.DEFAULT_SCALE, interactive=can_edit),
                       gr.update(interactive=can_edit))
        return fields

    def upload_banner(job_id, upload):
        try:
            job = load_series(job_id) if series_mode else load_recording(job_id)
            banner.save_banner(job, upload)
            return (*banner_fields(job), 'Баннер сохранён. Обновите предпросмотр.', None, None, None)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def clear_banner(job_id):
        try:
            job = load_series(job_id) if series_mode else load_recording(job_id)
            banner.remove_banner(job)
            return (*banner_fields(job), 'Баннер убран. Обновите предпросмотр.', None, None)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def save_banner_size(job_id, scale):
        try:
            job = load_series(job_id)
            banner.resize_banner(job, scale)
            return (*banner_fields(job), 'Размер баннера сохранён. Обновите предпросмотр.', None, None)
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def review_list_fields(rows, selected):
        choices = [('Добавить отрезок вручную', NEW)]
        choices.extend((f'{LABELS[row["status"]]} · {row["score"]} · {row["title"]}', row['id']) for row in rows)
        table = [[row['title'], format_edit_time(row['start']), format_edit_time(row['end']), row['score'],
                  LABELS[row['status']]] for row in rows]
        return table, gr.update(choices=choices, value=selected)

    def approval_fields(rows, target):
        approved = sorted((row for row in rows if row['status'] == 'approved'),
                          key=lambda row: (row['start'], row['end'], row['id']))
        edit_labels = {value: label for label, value in EDIT_MODES}
        export_list = [[row['title'], format_edit_time(row['end'] - row['start']),
                        edit_labels[row.get('edit_mode', 'full')]] for row in approved]
        export_choices = [('Все одобренные', EXPORT_ALL)]
        export_choices.extend((f'{row["title"]} · {format_edit_time(row["start"])}', row['id']) for row in approved)
        return (f'## Одобренные клипы · {len(approved)}', export_list,
                gr.update(choices=export_choices, value=target), gr.update(interactive=can_remove_approval(target)))

    def can_remove_approval(target):
        return bool(target and target != EXPORT_ALL)

    def unapprove_clip(job_id, target, selected):
        try:
            if not can_remove_approval(target):
                raise AppError('Выберите один одобренный клип.')
            job = load_recording(job_id)
            row = pipeline.remove_approval(job, target)
            rows = job.candidates()
            review_status = row['status'] if target == selected else gr.skip()
            return (f'«{row["title"]}» убран из одобренных.', *review_list_fields(rows, selected),
                    review_status, *approval_fields(rows, None))
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def project_view(job, message=None, selected=None, *, show_clips=False):
        rows = job.candidates()
        selected = selected or next_pending(rows, None) or (rows[0]['id'] if rows else NEW)
        state = job.state()
        message = message or state.get('message', 'Задача создана.')
        recording = RECORDING_TYPES[job.meta['options'].get('recording_type', 'stream')]
        return (job.id, gr.update(choices=list_jobs(settings), value=job.id), message,
                f'{recording} · {job.source.name} · {format_edit_time(job.duration)}', *review_list_fields(rows, selected),
                *candidate_fields(job, selected), *clear_detection(), '', None, None, *approval_fields(rows, EXPORT_ALL),
                *banner_fields(job),
                gr.update(selected='clips') if show_clips else gr.skip())

    def candidate_fields(job, selected):
        row = next((item for item in job.candidates() if item['id'] == selected), None)
        enabled, appearance = pipeline.candidate_subtitles(row, SubtitleAppearance(settings.font, mode='words'))
        captions = (enabled, appearance.mode, appearance.style, appearance.font, appearance.size, appearance.offset_ms)
        if row:
            reason = row['reason']
            if row.get('origin') == 'video':
                reason = f'По кадрам. {reason}'
            first, last = pipeline.original_bounds(row)
            duration = format_edit_time(last - first)
            help_text = (f'Время внутри клипа · **00:00–{duration}**. '
                         'Чтобы захватить ещё три секунды перед клипом, укажи `-00:03`.')
            return (row['title'], format_edit_time(row['start'] - first), format_edit_time(row['end'] - first),
                    reason, row['status'], help_text, row.get('focus', 50), row.get('edit_mode', 'full'), *captions,
                    *mask_fields(job, row))
        if job.is_series:
            return ('', '', '', '', 'pending', '', 50, 'full', *captions, *mask_fields(job, None))
        return ('', '00:00', format_edit_time(min(job.duration, 30)), '', 'pending',
                'Для нового отрезка укажи время от начала записи. Например, `95:30` — 95 минут 30 секунд.',
                50, 'full', *captions, *mask_fields(job, None))

    def select_candidate(job_id, selected):
        try:
            return (*candidate_fields(load_job(settings, job_id), selected), *clear_detection(), '', None)
        except AppError as exc:
            raise gr.Error(str(exc)) from exc

    def load_recording(job_id):
        job = load_job(settings, job_id)
        if job.is_series:
            raise AppError('Откройте эту серию в режиме «Ышортс».')
        return job

    def task(source, upload, model, device, track, minimum, maximum, score, limit, recording_type, analysis_mode, low_vram,
             saved_job_id=None, progress=gr.Progress()):
        job = None
        status = []
        try:
            with active.begin() as stop:
                if saved_job_id:
                    job = load_recording(saved_job_id)
                else:
                    if analysis_mode not in ('speech', 'fast', 'detail'):
                        raise AppError('Выберите режим анализа.')
                    options = AnalysisOptions(model, device, track, minimum, maximum, score, limit,
                                              visual_analysis=analysis_mode != 'speech', fast_vision=analysis_mode == 'fast',
                                              recording_type=recording_type, low_vram=low_vram)
                    job = pipeline.prepare_job(settings, source or upload, options)
                pipeline.continue_job(settings, job, stop, report_to(status, progress))
            return project_view(job, status[-1], show_clips=True)
        except Stopped as exc:
            if job is not None:
                return project_view(job, str(exc))
            raise gr.Error(str(exc)) from exc
        except (AppError, OSError) as exc:
            if job:
                return project_view(job, str(exc))
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            LOG.exception('Ошибка интерфейса при анализе')
            message = 'Ошибка анализа. См. work/streamclip.log.'
            if job:
                return project_view(job, message)
            raise gr.Error(message) from exc

    def resume(saved_job_id, progress=gr.Progress()):
        if not saved_job_id:
            raise gr.Error('Выберите сохранённую задачу.')
        return task(None, None, None, None, None, None, None, None, None, None, None, None,
                    saved_job_id=saved_job_id, progress=progress)

    def open_job(saved_job_id):
        try:
            job = load_recording(saved_job_id)
            options = AnalysisOptions(**job.meta['options'])
            mode = 'fast' if options.fast_vision else 'detail' if options.visual_analysis else 'speech'
            return (*project_view(job, show_clips=True), str(job.source), None, options.recording_type, mode, options.audio_track,
                    options.low_vram, options.whisper_model)
        except AppError as exc:
            raise gr.Error(str(exc)) from exc

    def save(job_id, selected, title, start, end, focus, edit_mode, subtitles, mode, style, font, size, offset, decision,
             *, advance=False, series_mode=False):
        try:
            start, end = parse_edit_time(start), parse_edit_time(end)
            job = load_series(job_id) if series_mode else load_recording(job_id)
            if series_mode:
                pipeline.find_candidate(job.candidates(), selected)
            row = pipeline.review(job, None if selected == NEW else selected, start, end, title, decision,
                                  relative=True, focus=focus, edit_mode=edit_mode,
                                  subtitle_settings=(subtitles, SubtitleAppearance(font, style, size, mode, offset)))
            message = f'{LABELS[decision]} · {row["title"]}'
            if series_mode:
                return series_edit_view(job, message, selected=row['id'])
            following = next_pending(job.candidates(), row['id']) if advance else None
            if advance and following is None:
                message += '. Все кандидаты проверены.'
            return project_view(job, message, selected=following or row['id'])
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def make_preview(job_id, selected, start, end, format_name, layout, encoder, focus, edit_mode,
                     subtitles, mode, style, font, size, offset, draft, checked, effect, progress=gr.Progress()):
        try:
            start, end = parse_edit_time(start), parse_edit_time(end)
            webcam_status = []
            edit_summary = []

            def report_edit(count, before, after):
                edit_summary[:] = [count, before, after]
                if format_name == 'shorts' and layout == 'webcam':
                    progress(.25, desc='Ищу веб-камеру…')
                else:
                    progress(.25, desc='Готовлю предпросмотр…')

            def report_webcam(found):
                webcam_status.append(found)
                progress(.28, desc='Готовлю предпросмотр…')

            with active.begin() as stop:
                if edit_mode != 'full':
                    progress(0, desc='Ищу затяжные паузы…')
                path = pipeline.preview(settings, load_job(settings, job_id), start, end,
                                        format_name, layout, subtitles, encoder, stop,
                                        candidate_id=None if selected == NEW else selected, focus=focus,
                                        on_webcam=report_webcam, edit_mode=edit_mode, on_edit=report_edit,
                                        appearance=SubtitleAppearance(font, style, size, mode, offset) if subtitles else None,
                                        draft_masks=chosen_masks(job_id, selected, draft, checked, effect),
                                        on_render=lambda fraction, message: progress(.30 + .70 * fraction, desc=message))
            message = 'Предпросмотр готов.'
            edit_note = ''
            if edit_mode != 'full':
                count, before, after = edit_summary
                if count:
                    edit_note = (f'**{format_edit_time(before)} → {format_edit_time(after)}**. '
                                 f'Вырезано пауз: {count}.')
                elif edit_mode == 'tight':
                    edit_note = ('Подходящих пауз не найдено. Чтобы учесть паузы при фоновом звуке или движении, '
                                 'выберите «По паузам в речи».')
                else:
                    edit_note = 'Подходящих пауз по таймкодам речи нет. Показан весь отрезок.'
            if webcam_status == [False]:
                message += ' Веб-камера не найдена. Показан весь кадр.'
            return str(path), message, edit_note
        except (AppError, OSError) as exc:
            return None, str(exc), ''

    def make_export(job_id, target, mode, layout, encoder, use_current, subtitles, display, style, font, size, offset, progress):
        try:
            if not target:
                raise AppError('Выберите, какие клипы экспортировать.')
            appearance = SubtitleAppearance(font, style, size, display, offset) if use_current and subtitles else None
            return render_export(load_recording(job_id), mode, layout, subtitles if use_current else True,
                                 encoder, progress, appearance=appearance,
                                 candidate_id=None if target == EXPORT_ALL else target)
        except (AppError, OSError) as exc:
            return None, str(exc)

    def render_export(job, mode, layout, subtitles, encoder, progress, *, appearance=None, candidate_id=None):
        status = []
        with active.begin() as stop:
            paths = pipeline.export(settings, job, mode, layout, subtitles, encoder, stop, report_to(status, progress),
                                    appearance=appearance, candidate_id=candidate_id)
        return [str(path) for path in paths], f'{status[-1]} {paths[0].parent}'

    def load_series(job_id):
        job = load_job(settings, job_id)
        if not job.is_series:
            raise AppError('Выберите сохранённую серию в режиме «Ышортс».')
        return job

    def series_edit_view(job, message, selected=None):
        rows = sorted(job.candidates(), key=lambda row: (row['start'], row['end'], row['id']))
        table = [[row['title'], format_edit_time(row['start']), format_edit_time(row['end']),
                  format_edit_time(row['end'] - row['start']), LABELS[row['status']]] for row in rows]
        choices = [(row['title'], row['id']) for row in rows]
        approved = [(row['title'], row['id']) for row in rows if row['status'] == 'approved']
        if selected is None and choices:
            selected = choices[0][1]
        targets = [('Все одобренные части', EXPORT_ALL), *approved] if approved else []
        return (table, gr.update(choices=choices, value=selected), *candidate_fields(job, selected),
                *clear_detection(), '', None, gr.update(choices=targets, value=EXPORT_ALL if targets else None),
                None, message)

    def series_view(job, message, *, show_parts=False):
        profile = '3070' if job.meta['options'].get('low_vram') else 'default'
        return (job.id, str(job.source), job.meta['series_target'], profile,
                gr.update(choices=list_jobs(settings, series_only=True), value=job.id),
                f'{job.source.name} · {format_edit_time(job.duration)}', *series_edit_view(job, message),
                *banner_fields(job),
                gr.update(selected='series-parts') if show_parts else gr.skip())

    def prepare_series(source, upload, target, profile, progress=gr.Progress(), *, saved_id=None):
        job = None
        messages = []
        try:
            with active.begin() as stop:
                if saved_id:
                    job = load_series(saved_id)
                else:
                    if profile not in ('default', '3070'):
                        raise AppError('Выберите профиль обработки.')
                    options = replace(AnalysisOptions.from_settings(settings), visual_analysis=False,
                                      device='auto' if profile == '3070' else settings.device, low_vram=profile == '3070')
                    job = pipeline.prepare_job(settings, source or upload, options, series_target=target)
                pipeline.continue_job(settings, job, stop, report_to(messages, progress))
            return series_view(job, messages[-1], show_parts=True)
        except (AppError, OSError) as exc:
            if job is not None:
                return series_view(job, str(exc))
            raise gr.Error(str(exc)) from exc
        except Exception:
            LOG.exception('Ошибка при подготовке серии')
            message = 'Не удалось подготовить серию. Подробности в work/streamclip-shorts.log.'
            if job is not None:
                return series_view(job, message)
            raise gr.Error(message)

    def resume_series(saved_id, progress=gr.Progress()):
        if not saved_id:
            raise gr.Error('Выберите сохранённую серию.')
        return prepare_series(None, None, None, None, progress, saved_id=saved_id)

    def export_series(job_id, target, layout, encoder, subtitles, progress=gr.Progress()):
        try:
            if not target:
                raise AppError('Одобрите хотя бы одну часть в разделе «Части».')
            return render_export(load_series(job_id), 'shorts', layout, subtitles, encoder, progress,
                                 candidate_id=None if target == EXPORT_ALL else target)
        except (AppError, OSError) as exc:
            return None, str(exc)

    def add_subtitles(source, upload, model, track, low_vram, mode, style, font, size, offset, progress=gr.Progress()):
        status = []
        try:
            options = replace(AnalysisOptions.from_settings(settings), whisper_model=model, audio_track=track,
                              low_vram=low_vram)
            with active.begin() as stop:
                path = pipeline.subtitle_video(settings, source or upload, options, style, mode, stop,
                                               report_to(status, progress), font=font, size=size, offset_ms=offset)
            return str(path), status[-1]
        except (AppError, OSError) as exc:
            return None, str(exc)
        except Exception:
            LOG.exception('Ошибка при создании субтитров')
            return None, 'Ошибка при создании субтитров. Подробности в work/streamclip.log.'

    def clip_editor(job_id, *, series_mode=False):
        with gr.Row():
            with gr.Column(scale=3, min_width=310):
                selected = gr.Dropdown([], label='Часть для монтажа' if series_mode else 'Клип для монтажа',
                                       interactive=True)
                with gr.Accordion('Части серии' if series_mode else 'Все кандидаты', open=series_mode):
                    columns = ['Часть', 'Начало в записи', 'Конец в записи', 'Длина', 'Решение'] if series_mode else [
                        'Клип', 'Начало в записи', 'Конец в записи', 'Оценка', 'Решение']
                    types = ['str'] * 5 if series_mode else ['str', 'str', 'str', 'number', 'str']
                    table = gr.Dataframe(headers=columns, datatype=types, interactive=False,
                                         max_height=270, show_label=False)
                with gr.Tabs(selected='edit'):
                    with gr.Tab('Монтаж', id='edit'):
                        title = gr.Textbox(label='Название клипа')
                        with gr.Row():
                            start = gr.Textbox(label='Начало (ММ:СС)', placeholder='00:00')
                            end = gr.Textbox(label='Конец (ММ:СС)', placeholder='01:25')
                        time_hint = gr.Markdown()
                        edit_mode = gr.Radio(EDIT_MODES, label='Монтаж клипа', value='full',
                                             info='Монтаж по речи может убрать действие без реплик. Проверьте склейки в предпросмотре.')
                        edit_feedback = gr.Markdown()
                    with gr.Tab('Кадр', id='frame'):
                        with gr.Row():
                            format_name = gr.Dropdown([('16:9', 'wide'), ('9:16', 'shorts')],
                                                      label='Формат предпросмотра', value='shorts' if series_mode else 'wide',
                                                      visible=not series_mode)
                            layout = gr.Dropdown(FRAME_LAYOUTS, label='Кадрирование', value=settings.layout)
                            encoder = gr.Dropdown(ENCODERS, label='Кодирование', value=settings.encoder)
                        focus = gr.Slider(0, 100, value=50, step=1, visible=settings.layout == 'focus',
                                          label='Положение крупного плана',
                                          info='0 — левый край, 50 — центр, 100 — правый край. Сохраните клип перед экспортом.')
                        with gr.Accordion('Баннер по центру' if series_mode else 'Баннер Twitch',
                                          open=False, visible=False) as banner_panel:
                            banner_info = ('Показывается по центру каждой части на всей её длине.' if series_mode else
                                           'Показывается в центре кадра на всей длине клипов этой записи.')
                            banner_name = gr.Textbox(label='Изображение', interactive=False, placeholder='PNG, JPG или WebP',
                                                     info=banner_info)
                            with gr.Row():
                                banner_upload = gr.UploadButton('Загрузить баннер', file_types=['.png', '.jpg', '.jpeg', '.webp'],
                                                                type='filepath', variant='secondary')
                                banner_remove = gr.Button('Убрать баннер', interactive=False)
                            if series_mode:
                                banner_scale = gr.Slider(banner.MIN_SCALE, banner.MAX_SCALE, step=5,
                                                         value=banner.DEFAULT_SCALE, label='Размер баннера, %',
                                                         info='100% — стандартный размер. Пропорции сохраняются.',
                                                         interactive=False)
                                banner_resize = gr.Button('Сохранить размер', interactive=False)
                    with gr.Tab('Субтитры', id='clip-captions'):
                        subtitles = gr.Checkbox(label='Встроить субтитры', value=True)
                        clip_subtitles = [subtitles, *subtitle_appearance_controls('words')]
                    with gr.Tab('Цензура', id='censor'):
                        effects = [(label, value) for value, label in censor.EFFECTS.items()]
                        mask_summary = gr.Markdown('Выберите клип для цензуры.')
                        with gr.Row():
                            auto_effect = gr.Radio(effects, label='Эффект автоцензуры', value='blur')
                            auto_sensitivity = gr.Dropdown(censor_auto.SENSITIVITIES, label='Чувствительность',
                                                           value='confirmed', interactive=True)
                        auto_draft = gr.State()
                        auto_regions = gr.CheckboxGroup([], label='Найденные области', visible=False)
                        with gr.Row():
                            auto_scan = gr.Button('Найти области автоматически', variant='primary')
                            auto_save = gr.Button('Сохранить найденные маски', interactive=False)
                        auto_status = gr.Markdown()
                        with gr.Accordion('Ручная настройка и сохранённые маски', open=False):
                            mask_selected = gr.Dropdown([('Новая маска', NEW)], value=NEW, label='Маска', interactive=True)
                            with gr.Row():
                                mask_time = gr.Textbox(value='00:00', label='Время кадра (ММ:СС)')
                                mask_end = gr.Textbox(label='Скрывать до (ММ:СС)')
                            with gr.Row():
                                mask_effect = gr.Radio(effects, label='Эффект', value='blur')
                                mask_open = gr.Button('Открыть кадр')
                            mask_movement = gr.Radio(censor.MOVEMENT, label='Положение маски', value='track')
                            mask_frame = gr.State()
                            mask_image = gr.Image(type='pil', format='png', label='Кадр для выделения области',
                                                  interactive=False, height=290, buttons=[])
                            with gr.Row():
                                mask_track = gr.Button('Сохранить маску', variant='primary')
                                mask_delete = gr.Button('Удалить маску')
                            mask_status = gr.Markdown()
            with gr.Column(scale=5, min_width=300):
                with gr.Row():
                    preview_button = gr.Button('Обновить предпросмотр', variant='primary')
                    save_button = gr.Button('Сохранить часть' if series_mode else 'Сохранить клип')
                video = gr.Video(label='Предпросмотр', format='mp4', interactive=False,
                                 elem_id='series-viewer' if series_mode else 'viewer', height=340)
                if not series_mode:
                    with gr.Row():
                        approve_next = gr.Button('Одобрить и дальше', variant='primary', min_width=140)
                        reject_next = gr.Button('Отклонить и дальше', min_width=140)
                with gr.Row():
                    decision = gr.Dropdown([(name, value) for value, name in LABELS.items()],
                                           label='Решение', value='pending', interactive=True, min_width=135)
                    reason = gr.Textbox(label='Почему выбран', interactive=False, lines=1, max_lines=5, scale=3)

        mask_outputs = [mask_selected, mask_time, mask_end, mask_effect, mask_movement, mask_frame, mask_image,
                        mask_status, mask_summary]
        detection_outputs = [auto_draft, auto_regions, auto_save, auto_status]
        candidate_outputs = [title, start, end, reason, decision, time_hint, focus, edit_mode,
                             *clip_subtitles, *mask_outputs, *detection_outputs, edit_feedback, video]
        review_inputs = [job_id, selected, title, start, end, focus, edit_mode, *clip_subtitles]
        banner_outputs = [banner_panel, banner_name, banner_remove]
        if series_mode:
            banner_outputs.extend([banner_scale, banner_resize])

        def bind(files, save_outputs):
            detection_inputs = [job_id, selected, auto_draft, auto_regions, auto_effect]
            selected.input(select_candidate, [job_id, selected], candidate_outputs, **instant_feedback)
            banner_upload.upload(upload_banner, [job_id, banner_upload],
                                 [*banner_outputs, status, video, files, banner_upload], **instant_feedback)
            banner_remove.click(clear_banner, job_id, [*banner_outputs, status, video, files], **instant_feedback)
            if series_mode:
                banner_resize.click(save_banner_size, [job_id, banner_scale],
                                    [*banner_outputs, status, video, files], **instant_feedback)
            auto_scan.click(scan_masks, [job_id, selected, start, end, auto_effect, auto_sensitivity], detection_outputs,
                            show_progress_on=auto_status, **work)
            auto_save.click(accept_masks, detection_inputs, [*detection_outputs, mask_selected, mask_summary, video, files],
                            **instant_feedback)
            mask_inputs = [job_id, selected, mask_selected]
            mask_selected.input(select_mask, mask_inputs, mask_outputs, **instant_feedback)
            mask_open.click(load_mask_frame, [job_id, selected, mask_time], [mask_frame, mask_image, mask_status],
                            show_progress_on=mask_status, **work)
            mask_image.select(mark_mask_corner, mask_frame, [mask_frame, mask_image, mask_status], **instant_feedback)
            mask_track.click(track_mask, [*mask_inputs, mask_frame, mask_time, mask_end, mask_effect, mask_movement],
                             [mask_selected, mask_status, mask_summary, video, files], show_progress_on=mask_status, **work)
            mask_delete.click(delete_mask, mask_inputs, [*mask_outputs, video, files], **instant_feedback)

            def save_selected(*values):
                return save(*values, series_mode=series_mode)

            save_button.click(save_selected, [*review_inputs, decision], save_outputs, **instant_feedback)
            if not series_mode:
                def bind_review(button, status_value):
                    def save_and_advance(*values):
                        return save(*values, decision=status_value, advance=True)

                    button.click(save_and_advance, review_inputs, save_outputs, **instant_feedback)

                bind_review(approve_next, 'approved')
                bind_review(reject_next, 'rejected')
            edit_mode.input(lambda: 'Нажмите «Обновить предпросмотр», чтобы применить монтаж.', outputs=edit_feedback,
                            queue=False, api_visibility='private')
            preview_button.click(make_preview, [job_id, selected, start, end, format_name, layout, encoder, focus,
                                                edit_mode, *clip_subtitles, auto_draft, auto_regions, auto_effect],
                                 [video, status, edit_feedback], **clip_progress)

        return SimpleNamespace(table=table, selected=selected, decision=decision, fields=candidate_outputs,
                               banner=banner_outputs, layout=layout, encoder=encoder, format_name=format_name,
                               focus=focus, captions=clip_subtitles, bind=bind)

    title = 'Ышортс' if series_mode else 'StreamClip AI'
    with gr.Blocks(title=title, analytics_enabled=False) as demo:
        gr.HTML(f'<h1>{title}</h1>', elem_id='hero', apply_default_css=False, js_on_load=None)
        with gr.Row():
            status = gr.Textbox(label='Прогресс и сообщения', placeholder='Готово к работе', interactive=False,
                                show_label=False, lines=1, max_lines=3, scale=3, min_width=220)
            stop_button = gr.Button('Остановить', scale=0, min_width=112)

        work = {'concurrency_id': 'media-work', 'concurrency_limit': 1, 'api_visibility': 'private'}
        clip_progress = {**work, 'show_progress_on': status}
        instant_feedback = {**work, 'show_progress': 'hidden'}
        stop_button.click(active.cancel, outputs=status, queue=False, api_visibility='private', show_progress='hidden')

        def bind_encoding(editor, export_layout, export_encoder):
            def sync_layout(value):
                return (value, 'shorts' if value in pipeline.VERTICAL_LAYOUTS else gr.skip(),
                        gr.update(visible=value == 'focus'))

            for changed, other in ((editor.layout, export_layout), (export_layout, editor.layout)):
                changed.input(sync_layout, changed, [other, editor.format_name, editor.focus],
                              queue=False, api_visibility='private')
            for changed, other in ((editor.encoder, export_encoder), (export_encoder, editor.encoder)):
                changed.input(lambda value: value, changed, other, queue=False, api_visibility='private')

        if series_mode:
            series_job_id = gr.State()
            series_active_source = gr.Textbox(label='Текущая серия', placeholder='Серия не выбрана',
                                              interactive=False, show_label=False)
            with gr.Tabs(selected='series-source') as series_pages:
                with gr.Tab('Подготовка', id='series-source'), gr.Row():
                    with gr.Column(scale=2, min_width=270):
                        gr.Markdown('## Сохранённые серии')
                        series_saved = gr.Dropdown(list_jobs(settings, series_only=True), label='Серия', interactive=True)
                        series_resume = gr.Button('Открыть или возобновить')
                    with gr.Column(scale=3, min_width=330):
                        gr.Markdown('## Новая серия')
                        series_source = gr.Textbox(label='Путь к MP4, MOV или MKV',
                                                   placeholder=r'C:\Видео\ролик.mp4')
                        series_upload = gr.File(label='Или загрузите видео', file_types=['.mp4', '.mov', '.mkv'],
                                                type='filepath', height=115)
                        series_target = gr.Number(value=series.DEFAULT_TARGET, minimum=15, maximum=150, precision=0,
                                                  label='Желаемая длина части, с',
                                                  info='Количество частей рассчитывается из длительности видео.')
                        series_profile = gr.Radio(SERIES_PROFILES, label='Профиль обработки',
                                                  value='3070' if settings.low_vram else 'default',
                                                  info='Для 8 ГБ выбирается Whisper medium или легче.')
                        series_start = gr.Button('Разделить видео', variant='primary')

                with gr.Tab('Части', id='series-parts'):
                    series_editor = clip_editor(series_job_id, series_mode=True)

                with gr.Tab('Экспорт', id='series-export'):
                    series_export_target = gr.Dropdown([], label='Что экспортировать', interactive=True)
                    with gr.Accordion('Кадрирование и субтитры', open=False):
                        series_layout = gr.Dropdown(FRAME_LAYOUTS, label='Кадрирование', value=settings.layout)
                        series_encoder = gr.Dropdown(ENCODERS, label='Кодирование', value=settings.encoder)
                        series_subtitles = gr.Checkbox(label='Встроить субтитры', value=True)
                    series_export = gr.Button('Экспортировать Shorts 1080×1920', variant='primary')
                    series_files = gr.File(label='Готовые части', file_count='multiple', interactive=False)

            series_editor_outputs = [series_editor.table, series_editor.selected, *series_editor.fields,
                                     series_export_target, series_files, status]
            series_outputs = [series_job_id, series_source, series_target, series_profile, series_saved,
                              series_active_source, *series_editor_outputs, *series_editor.banner, series_pages]
            series_editor.bind(series_files, series_editor_outputs)
            bind_encoding(series_editor, series_layout, series_encoder)
            series_upload.upload(lambda: '', outputs=series_source, queue=False, api_visibility='private')
            series_start.click(prepare_series, [series_source, series_upload, series_target, series_profile],
                               series_outputs, **clip_progress)
            series_resume.click(resume_series, series_saved, series_outputs, **clip_progress)
            series_export.click(export_series, [series_job_id, series_export_target, series_layout, series_encoder, series_subtitles],
                                [series_files, status], **clip_progress)

        else:
            job_id = gr.State()
            active_source = gr.Textbox(label='Текущая запись', placeholder='Запись не выбрана',
                                       interactive=False, show_label=False)
            with gr.Tabs(selected='recording') as pages:
                with gr.Tab('Запись', id='recording'), gr.Row():
                    with gr.Column(scale=2, min_width=270):
                        gr.Markdown('## Сохранённые задачи')
                        saved = gr.Dropdown(list_jobs(settings), label='Выберите задачу', interactive=True)
                        with gr.Row():
                            open_button = gr.Button('Открыть', variant='primary')
                            resume_button = gr.Button('Возобновить')
                    with gr.Column(scale=3, min_width=330):
                        gr.Markdown('## Новая запись')
                        recording_type = gr.Radio([(label, value) for value, label in RECORDING_TYPES.items()],
                                                  label='Тип записи', value='stream')
                        source = gr.Textbox(label='Путь к локальному MP4/MKV', placeholder=r'C:\Видео\стрим.mkv',
                                            info='Для больших файлов удобнее указать путь.')
                        upload = gr.File(label='Или загрузите файл', file_types=['.mp4', '.mkv'], type='filepath')
                        analysis_mode = gr.Dropdown(ANALYSIS_MODES, label='Режим анализа',
                                                    value='detail' if settings.visual_analysis else 'speech',
                                                    info='Подробный режим дополнительно проверяет движение и стыки.')
                        with gr.Accordion('Настройки анализа', open=False):
                            low_vram = gr.Checkbox(label='8 ГБ видеопамяти · RTX 3070', value=settings.low_vram,
                                                   info='Заменяет тяжёлый Whisper на medium и уменьшает кадры для анализа.')
                            with gr.Row():
                                model = gr.Dropdown(MODELS, label='Модель Whisper', value=settings.whisper_model)
                                device = gr.Dropdown([('Авто', 'auto'), ('NVIDIA CUDA', 'cuda'), ('CPU', 'cpu')],
                                                     label='Устройство', value=settings.device)
                            track = gr.Number(label='Номер аудиодорожки (с нуля)', value=settings.audio_track, precision=0)
                            with gr.Row():
                                minimum = gr.Number(label='Мин. секунд', value=settings.minimum, precision=0)
                                maximum = gr.Number(label='Макс. секунд', value=settings.maximum, precision=0,
                                                    minimum=3, maximum=180)
                            with gr.Row():
                                score = gr.Number(label='Мин. оценка', value=settings.score, precision=0)
                                limit = gr.Number(label='Лимит клипов', value=settings.limit, precision=0)
                        analyze = gr.Button('Анализировать запись', variant='primary')

                with gr.Tab('Клипы', id='clips'):
                    stream_editor = clip_editor(job_id)

                with gr.Tab('Экспорт', id='export'):
                    approved_count = gr.Markdown('## Одобренные клипы · 0')
                    approved_list = gr.Dataframe(headers=['Клип', 'Длительность отрезка', 'Монтаж'], datatype=['str'] * 3,
                                                 value=[], interactive=False, max_height=280, show_label=False)
                    with gr.Row():
                        export_target = gr.Dropdown([('Все одобренные', EXPORT_ALL)], value=EXPORT_ALL,
                                                    label='Что экспортировать', interactive=True, scale=3)
                        unapprove_button = gr.Button('Убрать из одобренных', interactive=False, scale=1)
                    with gr.Accordion('Настройки экспорта', open=False):
                        with gr.Row():
                            export_layout = gr.Dropdown(FRAME_LAYOUTS, label='Кадрирование', value=settings.layout)
                            export_encoder = gr.Dropdown(ENCODERS, label='Кодирование', value=settings.encoder)
                        export_same_subtitles = gr.Checkbox(label='Применить субтитры выбранного клипа ко всем',
                                                            value=False, info='Берёт текущие настройки из вкладки «Клипы».')
                    with gr.Row():
                        shorts = gr.Button('Shorts 1080×1920', variant='primary')
                        wide = gr.Button('Клипы 1920×1080')
                        compilation = gr.Button('Подборка 16:9')
                    files = gr.File(label='Готовые файлы', file_count='multiple', interactive=False)
                with gr.Tab('Субтитры к видео', id='video-captions'), gr.Row():
                    with gr.Column(scale=2, min_width=300):
                        subtitle_source = gr.Textbox(label='Путь к смонтированному MP4, MOV или MKV',
                                                     placeholder=r'C:\Видео\ролик после монтажа.mov')
                        subtitle_upload = gr.File(label='Или загрузите видео', file_types=['.mp4', '.mov', '.mkv'],
                                                  type='filepath')
                        with gr.Accordion('Настройки распознавания', open=False):
                            subtitle_low_vram = gr.Checkbox(label='8 ГБ видеопамяти · RTX 3070', value=settings.low_vram,
                                                           info='Заменяет Whisper large-v3 или turbo на medium.')
                            subtitle_model = gr.Dropdown(MODELS, label='Модель Whisper', value=settings.whisper_model)
                            subtitle_track = gr.Number(label='Звуковая дорожка (с нуля)', value=settings.audio_track,
                                                       precision=0, minimum=0, maximum=99)
                    with gr.Column(scale=3, min_width=330):
                        video_subtitles = subtitle_appearance_controls('words')
                        create_subtitles = gr.Button('Добавить субтитры', variant='primary')
                        subtitle_output = gr.File(label='Видео с субтитрами', interactive=False)

            approval_outputs = [approved_count, approved_list, export_target, unapprove_button]
            recording_outputs = [job_id, saved, status, active_source, stream_editor.table, stream_editor.selected,
                                 *stream_editor.fields, files, *approval_outputs, *stream_editor.banner, pages]
            stream_editor.bind(files, recording_outputs)
            bind_encoding(stream_editor, export_layout, export_encoder)
            analyze.click(task, [source, upload, model, device, track, minimum, maximum, score, limit, recording_type,
                                 analysis_mode, low_vram],
                          recording_outputs, **clip_progress)
            resume_button.click(resume, saved, recording_outputs, **clip_progress)
            open_button.click(open_job, saved, [*recording_outputs, source, upload, recording_type,
                                               analysis_mode, track, low_vram, model], **instant_feedback)
            recording_type.input(lambda kind, mode: 'detail' if kind == 'film' and mode == 'speech' else mode,
                                 [recording_type, analysis_mode], analysis_mode, queue=False, api_visibility='private')
            upload.upload(lambda: '', outputs=source, queue=False, api_visibility='private')
            create_subtitles.click(add_subtitles, [subtitle_source, subtitle_upload, subtitle_model, subtitle_track, subtitle_low_vram,
                                                   *video_subtitles], [subtitle_output, status], **clip_progress)

            export_target.input(lambda target: gr.update(interactive=can_remove_approval(target)),
                                export_target, unapprove_button, **instant_feedback)
            unapprove_button.click(unapprove_clip, [job_id, export_target, stream_editor.selected],
                                   [status, stream_editor.table, stream_editor.selected, stream_editor.decision, *approval_outputs],
                                   **instant_feedback)

            def bind_export(button, mode):
                def handler(active_job, target, layout, encoder, use_current, subtitles, display, style, font, size, offset,
                            progress=gr.Progress()):
                    return make_export(active_job, target, mode, layout, encoder, use_current, subtitles, display, style,
                                       font, size, offset, progress)
                button.click(handler, [job_id, export_target, export_layout, export_encoder,
                                       export_same_subtitles, *stream_editor.captions],
                             [files, status], **clip_progress)

            for button, mode in ((shorts, 'shorts'), (wide, 'wide'), (compilation, 'compilation')):
                bind_export(button, mode)

        if sessions is not None:
            async def browser_opened(request: gr.Request):
                sessions.opened(request.session_hash)

            async def browser_closed(request: gr.Request):
                sessions.closed(request.session_hash)

            demo.load(browser_opened, queue=False, api_visibility='private', show_progress='hidden')
            demo.unload(browser_closed)
    return demo


def launch(settings, inbrowser=False, *, series_mode=False):
    active = ActiveWork()
    sessions = BrowserSessions() if inbrowser else None
    demo = build_ui(settings, active=active, sessions=sessions, series_mode=series_mode)
    import gradio as gr

    settings.exports.mkdir(parents=True, exist_ok=True)
    settings.previews.mkdir(parents=True, exist_ok=True)
    theme = gr.themes.Base(primary_hue='teal', neutral_hue='slate',
                           font=('Segoe UI', 'sans-serif'), font_mono=('Consolas', 'monospace'))
    demo.queue(default_concurrency_limit=1, max_size=12).launch(
        server_name='127.0.0.1', server_port=settings.port, share=False, inbrowser=inbrowser,
        prevent_thread_lock=inbrowser,
        ssr_mode=False, strict_cors=True, theme=theme, css=CSS,
        allowed_paths=[str(settings.exports), str(settings.previews)],
        blocked_paths=[str(settings.work / name) for name in ('jobs', 'subtitle-jobs', 'transcripts',
                                                              'streamclip.log', 'streamclip-shorts.log')],
        footer_links=[],
    )
    if sessions is not None:
        try:
            while demo.is_running and not sessions.should_exit():
                sleep(0.25)
            if demo.is_running:
                LOG.info('Последняя вкладка закрыта. Завершаю %s.', 'Ышортс' if series_mode else 'StreamClip AI')
        finally:
            active.shutdown()
            demo.close()
