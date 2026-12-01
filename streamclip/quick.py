from dataclasses import dataclass
import logging

from .media import check_stop, detect_encoder, safe_title, validate_bounds
from .pacing import plan_cuts, validate_edit_mode
from .pipeline import (PREVIEW_VERSION, RENDER_VERSION, edited_duration, layout_for_format, prepare_job, render_clip,
                       validate_focus)
from .settings import AppError, Stopped
from .storage import check_source, file_lock, key
from .transcribe import transcribe
from .webcam import VERSION as WEBCAM_VERSION, locate_webcam, rectangle_from_points


LOG = logging.getLogger(__name__)
QUICK_RENDER_VERSION = 1


@dataclass(frozen=True)
class ShortOptions:
    layout: str
    game_view: str
    focus: int
    edit_mode: str
    subtitles: bool
    encoder: str


def camera_rectangle(frame, job):
    if not frame or len(frame['points']) != 2:
        return None
    if frame['source'] != job.meta['source']:
        raise AppError('Откройте кадр текущего отрезка и выделите веб-камеру заново.')
    return rectangle_from_points(frame['image'].size, frame['points'])


def render_short(settings, source, analysis, options, appearance, stop, report, *, thumbnail=False, camera_frame=None):
    layout = layout_for_format('shorts', options.layout)
    validate_edit_mode(options.edit_mode)
    if options.game_view not in ('fit', 'crop'):
        raise AppError('Выберите, как показать игру.')
    focus = validate_focus(options.focus)
    check_stop(stop)
    report(0., 'Открываю отрезок…')
    job = prepare_job(settings, source, analysis, quick_short=True)
    start, end = validate_bounds(0., job.duration, job.duration)
    if options.edit_mode == 'full' and end > 180.001:
        raise AppError('Для Shorts выберите отрезок до 3 минут или сократите паузы.')

    with file_lock(job.directory / '.lock'):
        check_source(job.meta['source'])
        words = []
        messages = []
        if options.subtitles or options.edit_mode != 'full':
            def report_asr(_stage, done, total, message):
                report(.48 * done / max(total, 1), message)

            words = transcribe(job, analysis, stop, report_asr)['words']
        if options.subtitles and not words:
            messages.append('Разборчивая речь для субтитров не найдена.')
        if options.edit_mode != 'full':
            report(.50, 'Проверяю паузы…')
        ranges = plan_cuts(job, start, end, options.edit_mode, stop)
        duration = edited_duration(start, end, ranges)
        if duration > 180.001:
            raise AppError('После монтажа отрезок длиннее 3 минут. Выберите более короткий исходник.')
        if options.edit_mode != 'full':
            messages.append(f'Вырезано пауз: {max(0, len(ranges) - 1)}.')

        box = camera_rectangle(camera_frame, job) if layout == 'webcam' else None
        if layout == 'webcam' and box is None:
            report(.55, 'Ищу веб-камеру…')
            try:
                box = locate_webcam(settings, job, start, end, stop)
            except Stopped:
                raise
            except AppError as exc:
                check_source(job.meta['source'])
                LOG.warning('Автопоиск веб-камеры для %s: %s', job.id, exc)
            if box is None:
                messages.append('Веб-камера не найдена. Показан весь кадр. Камеру можно указать вручную.')
                layout = 'blur'
        game_view = options.game_view if layout == 'webcam' else None
        subtitles = options.subtitles and bool(words)
        identity = [RENDER_VERSION, QUICK_RENDER_VERSION, job.id, layout, ranges, options.encoder,
                    *([WEBCAM_VERSION, box, game_view] if box else []),
                    *([focus] if layout == 'focus' or game_view == 'crop' else []),
                    *(['subtitles', appearance.font, appearance.cache_options] if subtitles else []),
                    *(['preview', PREVIEW_VERSION] if thumbnail else [])]
        suffix = key(identity)[:10]
        directory = (settings.previews / job.id if thumbnail else
                     settings.exports / f'{safe_title(job.source.stem)[:32]}-{job.id[:8]}')
        output = directory / f'{safe_title(job.source.stem)}-shorts-{suffix}.mp4'
        report(.60, 'Собираю вертикальное видео…')
        path = render_clip(settings, job, output, start, end, 'shorts', layout, words, subtitles,
                           detect_encoder(options.encoder), thumbnail=thumbnail, stop=stop, focus=focus,
                           webcam_box=box, appearance=appearance, ranges=ranges, game_view=game_view,
                           on_render=lambda part, status: report(.60 + .39 * part, status))
        message = 'Предпросмотр готов.' if thumbnail else f'Short готов. {path.parent}'
        report(1., ' '.join((message, *messages)))
        return path
