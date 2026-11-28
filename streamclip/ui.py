from contextlib import contextmanager
from dataclasses import replace
import logging
import os
import re
from threading import Event, Lock
from time import monotonic, sleep

from . import pipeline
from .media import SubtitleAppearance
from .settings import AnalysisOptions, AppError, MODELS, RECORDING_TYPES, Stopped
from .storage import list_jobs, load_job


LOG = logging.getLogger(__name__)
LABELS = {'pending': 'На проверке', 'approved': 'Одобрен', 'rejected': 'Отклонён'}
NEW = '+'
TAB_CLOSE_DELAY = 8
ANALYSIS_MODES = [('Только речь', 'speech'), ('Речь и картинка · быстро', 'fast'),
                  ('Речь и картинка · подробно', 'detail')]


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


def offline_environment(settings):
    os.environ.update({
        'GRADIO_ANALYTICS_ENABLED': 'False',
        'GRADIO_SHARE': 'False',
        'GRADIO_SERVER_NAME': '127.0.0.1',
        'GRADIO_TEMP_DIR': str(settings.work / 'http'),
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
        return 'Останавливаю. Whisper и Qwen3 сохранят текущий блок, когда закончат его.'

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
#hero { padding: 22px 0 7px; }
#hero h1 { font-size: clamp(2.2rem, 6vw, 3.65rem); letter-spacing: -.065em; line-height: 1; }
#hero p { font-size: 1rem; margin-top: .8em; }
#viewer { min-height: 250px; }
footer { display: none !important; }
"""


def build_ui(settings, *, active=None, sessions=None):
    offline_environment(settings)
    import gradio as gr

    if active is None:
        active = ActiveWork()

    def subtitle_appearance_controls():
        fonts = list(dict.fromkeys([settings.font, 'Arial', 'Segoe UI', 'Verdana', 'Tahoma', 'Trebuchet MS']))
        with gr.Row():
            style = gr.Dropdown([('Белый с обводкой', 'outline'), ('Жёлтый с обводкой', 'yellow'),
                                 ('Белый на полупрозрачной подложке', 'box'),
                                 ('Белый на чёрной подложке', 'solid_box')], label='Стиль', value='outline')
            font = gr.Dropdown(fonts, label='Шрифт', value=settings.font)
        size = gr.Slider(60, 160, step=5, value=100, label='Размер шрифта, %')
        return style, font, size

    def report_to(status, progress):
        def report(value, message):
            status[:] = [message]
            progress(value, desc=message)
        return report

    def project_view(job, message=None, selected=None):
        rows = job.candidates()
        choices = [('Добавить отрезок вручную', NEW)]
        choices.extend((f'{LABELS[row["status"]]} · {row["score"]} · {row["title"]}', row['id']) for row in rows)
        selected = selected or next_pending(rows, None) or (rows[0]['id'] if rows else NEW)
        table = [[row['title'], format_edit_time(row['start']), format_edit_time(row['end']), row['score'],
                  LABELS[row['status']]] for row in rows]
        approved = sorted((row for row in rows if row['status'] == 'approved'),
                          key=lambda row: (row['start'], row['end'], row['id']))
        export_list = [[row['title'], format_edit_time(row['end'] - row['start'])] for row in approved]
        state = job.state()
        message = message or state.get('message', 'Задача создана.')
        recording = RECORDING_TYPES[job.meta['options'].get('recording_type', 'stream')]
        return (job.id, gr.update(choices=list_jobs(settings), value=job.id), message,
                f'{recording} · {job.source.name} · {format_edit_time(job.duration)}', table,
                gr.update(choices=choices, value=selected), *candidate_fields(job, selected), None, None,
                f'## Одобренные клипы · {len(approved)}', export_list)

    def candidate_fields(job, selected):
        row = next((item for item in job.candidates() if item['id'] == selected), None)
        if row:
            reason = row['reason']
            if row.get('origin') == 'video':
                reason = f'По кадрам. {reason}'
            first, last = pipeline.original_bounds(row)
            duration = format_edit_time(last - first)
            help_text = (f'Время внутри клипа · **00:00–{duration}**. '
                         'Чтобы захватить ещё три секунды перед клипом, укажи `-00:03`.')
            return (row['title'], format_edit_time(row['start'] - first), format_edit_time(row['end'] - first),
                    reason, row['status'], help_text, row.get('focus', 50))
        return ('', '00:00', format_edit_time(min(job.duration, 30)), '', 'pending',
                'Для нового отрезка укажи время от начала записи. Например, `95:30` — 95 минут 30 секунд.', 50)

    def select_candidate(job_id, selected):
        try:
            return (*candidate_fields(load_job(settings, job_id), selected), None)
        except AppError as exc:
            raise gr.Error(str(exc)) from exc

    def task(source, upload, model, device, track, minimum, maximum, score, limit, recording_type, analysis_mode, low_vram,
             saved_job_id=None, progress=gr.Progress()):
        job = None
        status = []
        try:
            with active.begin() as stop:
                if saved_job_id:
                    job = load_job(settings, saved_job_id)
                else:
                    if analysis_mode not in ('speech', 'fast', 'detail'):
                        raise AppError('Выберите режим анализа.')
                    options = AnalysisOptions(model, device, track, minimum, maximum, score, limit,
                                              visual_analysis=analysis_mode != 'speech', fast_vision=analysis_mode == 'fast',
                                              recording_type=recording_type, low_vram=low_vram)
                    job = pipeline.prepare_job(settings, source or upload, options)
                pipeline.continue_job(settings, job, stop, report_to(status, progress))
            return project_view(job, status[-1])
        except Stopped as exc:
            return project_view(job, str(exc))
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
            job = load_job(settings, saved_job_id)
            options = AnalysisOptions(**job.meta['options'])
            mode = 'fast' if options.fast_vision else 'detail' if options.visual_analysis else 'speech'
            return (*project_view(job), str(job.source), None, options.recording_type, mode, options.audio_track,
                    options.low_vram, options.whisper_model)
        except AppError as exc:
            raise gr.Error(str(exc)) from exc

    def save(job_id, selected, title, start, end, decision, focus, *, advance=False):
        try:
            start, end = parse_edit_time(start), parse_edit_time(end)
            job = load_job(settings, job_id)
            row = pipeline.review(job, None if selected == NEW else selected, start, end, title, decision,
                                  relative=True, focus=focus)
            message = f'{LABELS[decision]} · {row["title"]}'
            following = next_pending(job.candidates(), row['id']) if advance else None
            if advance and following is None:
                message += '. Все кандидаты проверены.'
            return project_view(job, message, selected=following or row['id'])
        except (AppError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def make_preview(job_id, selected, start, end, format_name, layout, subtitles, encoder, focus, style, font, size,
                     progress=gr.Progress()):
        try:
            start, end = parse_edit_time(start), parse_edit_time(end)
            webcam_status = []
            with active.begin() as stop:
                searching = format_name == 'shorts' and layout == 'webcam'
                progress(0, desc='Ищу веб-камеру…' if searching else 'Готовлю предпросмотр…')
                path = pipeline.preview(settings, load_job(settings, job_id), start, end,
                                        format_name, layout, subtitles, encoder, stop,
                                        candidate_id=None if selected == NEW else selected, focus=focus,
                                        on_webcam=webcam_status.append,
                                        appearance=SubtitleAppearance(font, style, size) if subtitles else None)
            message = 'Предпросмотр готов. В плеере выбранный отрезок начинается с 0:00.'
            if webcam_status == [False]:
                message += ' Веб-камера не найдена. Показан весь кадр.'
            return str(path), message
        except (AppError, OSError) as exc:
            return None, str(exc)

    def make_export(job_id, mode, layout, subtitles, encoder, style, font, size, progress=gr.Progress()):
        try:
            status = []
            with active.begin() as stop:
                paths = pipeline.export(settings, load_job(settings, job_id), mode, layout,
                                        subtitles, encoder, stop, report_to(status, progress),
                                        appearance=SubtitleAppearance(font, style, size) if subtitles else None)
            return [str(path) for path in paths], f'{status[-1]} {paths[0].parent}'
        except (AppError, OSError) as exc:
            return None, str(exc)

    def add_subtitles(source, upload, model, track, low_vram, mode, style, font, size, progress=gr.Progress()):
        status = []
        try:
            options = replace(AnalysisOptions.from_settings(settings), whisper_model=model, audio_track=track,
                              low_vram=low_vram)
            with active.begin() as stop:
                path = pipeline.subtitle_video(settings, source or upload, options, style, mode, stop,
                                               report_to(status, progress), font=font, size=size)
            return str(path), status[-1]
        except (AppError, OSError) as exc:
            return None, str(exc)
        except Exception:
            LOG.exception('Ошибка при создании субтитров')
            return None, 'Ошибка при создании субтитров. Подробности в work/streamclip.log.'

    with gr.Blocks(title='StreamClip AI', analytics_enabled=False) as demo:
        job_id = gr.State()
        gr.Markdown('# StreamClip AI\nЛокальная нарезка стримов', elem_id='hero')
        with gr.Tab('Нарезка'), gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown('## Запись')
                recording_type = gr.Radio([(label, value) for value, label in RECORDING_TYPES.items()],
                                          label='Тип записи', value='stream')
                source = gr.Textbox(label='Путь к локальному MP4/MKV',
                                    placeholder=r'C:\Видео\стрим.mkv',
                                    info='Подходит для больших файлов, открывается напрямую.')
                upload = gr.File(label='Или загрузите файл', file_types=['.mp4', '.mkv'], type='filepath')
                with gr.Accordion('Настройки анализа', open=False):
                    low_vram = gr.Checkbox(label='8 ГБ видеопамяти · RTX 3070', value=settings.low_vram,
                                           info='Заменяет тяжёлый Whisper на medium и уменьшает кадры для анализа.')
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
                analysis_mode = gr.Dropdown(ANALYSIS_MODES, label='Режим анализа',
                                            value='detail' if settings.visual_analysis else 'speech',
                                            info='Быстрый просматривает по одному кадру в секунду. Подробный также проверяет движение и стыки.')
                analyze = gr.Button('Анализировать запись', variant='primary')
                saved = gr.Dropdown(list_jobs(settings), label='Сохранённая задача', interactive=True)
                with gr.Row():
                    open_button = gr.Button('Открыть')
                    resume_button = gr.Button('Возобновить')
                stop_button = gr.Button('Остановить операцию')
                status = gr.Textbox(label='Прогресс и сообщения', interactive=False, lines=2)
                active_source = gr.Textbox(label='Текущая запись', interactive=False)
            with gr.Column(scale=2, min_width=360):
                gr.Markdown('## Кандидаты')
                table = gr.Dataframe(headers=['Клип', 'Начало в записи', 'Конец в записи', 'Оценка', 'Решение'],
                                     datatype=['str', 'str', 'str', 'number', 'str'],
                                     interactive=False, max_height=270, show_label=False)
                selected = gr.Dropdown([], label='Клип для монтажа', interactive=True)
                title = gr.Textbox(label='Название клипа')
                reason = gr.Textbox(label='Почему выбран', interactive=False)
                time_hint = gr.Markdown()
                with gr.Row():
                    start = gr.Textbox(label='Начало (ММ:СС)', placeholder='00:00')
                    end = gr.Textbox(label='Конец (ММ:СС)', placeholder='01:25')
                with gr.Row():
                    decision = gr.Dropdown([(name, value) for value, name in LABELS.items()],
                                           label='Решение', value='pending', interactive=True)
                    save_button = gr.Button('Сохранить клип', variant='primary')
                with gr.Row():
                    approve_next = gr.Button('Одобрить и дальше')
                    reject_next = gr.Button('Отклонить и дальше')
                with gr.Row():
                    format_name = gr.Dropdown([('16:9', 'wide'), ('9:16', 'shorts')],
                                              label='Формат предпросмотра', value='wide')
                    layout = gr.Dropdown([('Целиком с полями', 'fit'), ('Обрезка по центру', 'crop'),
                                          ('Весь кадр на размытом фоне · Shorts', 'blur'),
                                          ('Крупный план + весь кадр · Shorts', 'focus'),
                                          ('Веб-камера сверху · Shorts', 'webcam')],
                                         label='Кадрирование', value=settings.layout)
                    encoder = gr.Dropdown([('Авто (NVENC)', 'auto'), ('CPU', 'cpu')],
                                          label='Кодирование', value=settings.encoder)
                focus = gr.Slider(0, 100, value=50, step=1, visible=False, label='Положение крупного плана',
                                  info='0 — левый край, 50 — центр, 100 — правый край. Сохрани клип, чтобы применить положение при экспорте.')
                subtitles = gr.Checkbox(label='Встроить субтитры', value=True)
                with gr.Accordion('Оформление субтитров', open=False):
                    clip_appearance = subtitle_appearance_controls()
                preview_button = gr.Button('Предпросмотр границ')
                video = gr.Video(label='Предпросмотр', format='mp4', interactive=False,
                                 elem_id='viewer', height=340)
                approved_count = gr.Markdown('## Одобренные клипы · 0')
                approved_list = gr.Dataframe(headers=['Клип', 'Длительность'], datatype=['str', 'str'],
                                             value=[], interactive=False, max_height=220, show_label=False)
                with gr.Row():
                    shorts = gr.Button('Shorts 1080×1920')
                    wide = gr.Button('Клипы 1920×1080')
                    compilation = gr.Button('Подборка 16:9')
                files = gr.File(label='Готовые файлы', file_count='multiple', interactive=False)

        with gr.Tab('Субтитры'):
            subtitle_source = gr.Textbox(label='Путь к смонтированному MP4, MOV или MKV',
                                         placeholder=r'C:\Видео\ролик после монтажа.mov')
            subtitle_upload = gr.File(label='Или загрузите видео', file_types=['.mp4', '.mov', '.mkv'],
                                      type='filepath')
            with gr.Accordion('Оформление субтитров', open=True):
                video_appearance = subtitle_appearance_controls()
                subtitle_mode = gr.Radio([('По одному слову', 'words'), ('Короткими фразами', 'phrases')],
                                         label='Показ', value='words')
            with gr.Accordion('Настройки распознавания', open=False):
                subtitle_low_vram = gr.Checkbox(label='8 ГБ видеопамяти · RTX 3070', value=settings.low_vram,
                                                info='Заменяет Whisper large-v3 или turbo на medium.')
                subtitle_model = gr.Dropdown(MODELS, label='Модель Whisper', value=settings.whisper_model)
                subtitle_track = gr.Number(label='Звуковая дорожка (с нуля)', value=settings.audio_track,
                                           precision=0, minimum=0, maximum=99)
            with gr.Row():
                create_subtitles = gr.Button('Добавить субтитры', variant='primary')
                stop_subtitles = gr.Button('Остановить')
            subtitle_status = gr.Textbox(label='Прогресс и сообщения', interactive=False)
            subtitle_output = gr.File(label='Видео с субтитрами', interactive=False)

        candidate_outputs = [title, start, end, reason, decision, time_hint, focus, video]
        outputs = [job_id, saved, status, active_source, table, selected, *candidate_outputs, files,
                   approved_count, approved_list]
        work = {'concurrency_id': 'media-work', 'concurrency_limit': 1, 'api_visibility': 'private'}
        clip_progress = {**work, 'show_progress_on': status}
        instant_feedback = {**work, 'show_progress': 'hidden'}
        analyze.click(task, [source, upload, model, device, track, minimum, maximum, score, limit, recording_type,
                             analysis_mode, low_vram],
                      outputs, **clip_progress)
        resume_button.click(resume, saved, outputs, **clip_progress)
        open_button.click(open_job, saved, [*outputs, source, upload, recording_type, analysis_mode, track, low_vram, model],
                          **instant_feedback)
        recording_type.input(lambda kind, mode: 'detail' if kind == 'film' and mode == 'speech' else mode,
                             [recording_type, analysis_mode], analysis_mode, queue=False, api_visibility='private')
        upload.upload(lambda: '', outputs=source, queue=False, api_visibility='private')
        stop_button.click(active.cancel, outputs=status, queue=False, api_visibility='private', show_progress='hidden')
        create_subtitles.click(add_subtitles, [subtitle_source, subtitle_upload, subtitle_model, subtitle_track, subtitle_low_vram,
                                               subtitle_mode, *video_appearance], [subtitle_output, subtitle_status],
                               show_progress_on=subtitle_status, **work)
        stop_subtitles.click(active.cancel, outputs=subtitle_status, queue=False, api_visibility='private',
                             show_progress='hidden')
        selected.input(select_candidate, [job_id, selected], candidate_outputs, **instant_feedback)
        save_button.click(save, [job_id, selected, title, start, end, decision, focus], outputs, **instant_feedback)

        layout.input(lambda value: ('shorts' if value in pipeline.VERTICAL_LAYOUTS else gr.skip(),
                                    gr.update(visible=value == 'focus')),
                     layout, [format_name, focus], queue=False, api_visibility='private')

        def bind_review(button, status_value):
            def save_and_advance(job_id, selected, title, start, end, focus):
                return save(job_id, selected, title, start, end, status_value, focus, advance=True)

            button.click(save_and_advance, [job_id, selected, title, start, end, focus], outputs, **instant_feedback)

        bind_review(approve_next, 'approved')
        bind_review(reject_next, 'rejected')
        preview_button.click(make_preview, [job_id, selected, start, end, format_name, layout, subtitles, encoder, focus,
                                            *clip_appearance],
                             [video, status], **clip_progress)

        def bind_export(button, mode):
            def handler(active_job, layout, subtitles, encoder, style, font, size, progress=gr.Progress()):
                return make_export(active_job, mode, layout, subtitles, encoder, style, font, size, progress)
            button.click(handler, [job_id, layout, subtitles, encoder, *clip_appearance], [files, status], **clip_progress)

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


def launch(settings, inbrowser=False):
    active = ActiveWork()
    sessions = BrowserSessions() if inbrowser else None
    demo = build_ui(settings, active=active, sessions=sessions)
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
        blocked_paths=[str(settings.work / name) for name in ('jobs', 'subtitle-jobs', 'transcripts', 'streamclip.log')],
        footer_links=[],
    )
    if sessions is not None:
        try:
            while demo.is_running and not sessions.should_exit():
                sleep(0.25)
            if demo.is_running:
                LOG.info('Последняя вкладка закрыта. Завершаю StreamClip AI.')
        finally:
            active.shutdown()
            demo.close()
