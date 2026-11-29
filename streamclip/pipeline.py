from dataclasses import asdict
import logging
from pathlib import Path
import tempfile
from uuid import uuid4

from . import series
from .banner import DEFAULT_SCALE, load_banner
from .censor import load_masks, mask_warnings, replace_automatic_masks
from .media import (SubtitleAppearance, check_stop, concatenate, detect_encoder, probe,
                    render, safe_title, validate_bounds)
from .pacing import plan_cuts, validate_edit_mode
from .rank import Ollama, PROMPT_VERSION, distinct_clips, rank
from .settings import AnalysisOptions, AppError, OLLAMA_MODEL, Stopped, VISION_MODEL
from .storage import (Job, check_source, file_lock, key, local_source, read_json,
                      source_signature, write_json)
from .transcribe import transcribe
from .vision import VISION_VERSION, rank_visual
from .webcam import VERSION as WEBCAM_VERSION, cached_webcam, locate_webcam


LOG = logging.getLogger(__name__)
ASR_VERSION = 1
RENDER_VERSION = 1
PREVIEW_VERSION = 2
CENSOR_RENDER_VERSION = 2
FORMATS = {'shorts': (1080, 1920), 'wide': (1920, 1080)}
VERTICAL_LAYOUTS = ('blur', 'focus', 'webcam')
LAYOUTS = ('fit', 'crop', *VERTICAL_LAYOUTS)
STATUSES = ('pending', 'approved', 'rejected')


def transcript_id(settings, signature, options):
    identity = [ASR_VERSION, signature, options.effective_whisper_model, options.device, options.audio_track,
                settings.chunk_seconds]
    if options.speech_language is None:
        identity.append('auto-language')
    return key(identity)


def prepare_job(settings, source, options, *, series_target=None):
    path = local_source(source, settings, for_subtitles=series_target is not None)
    signature = source_signature(path)
    metadata = probe(path)
    check_source(signature)
    if series_target is not None:
        series.target_part_count(metadata.duration, series_target)
    if options.audio_track >= len(metadata.audio):
        if metadata.audio:
            audio = ', '.join(f'{i}: {desc}' for i, desc in enumerate(metadata.audio))
            raise AppError(f'Аудиодорожка {options.audio_track} недоступна. Дорожки: {audio}.')
        if not options.visual_analysis and series_target is None:
            raise AppError('В записи нет звуковой дорожки. Выберите режим «Речь и картинка».')
    asr = transcript_id(settings, signature, options)
    params = asdict(options)
    use_vision = params.pop('visual_analysis')
    fast_vision = params.pop('fast_vision')
    recording_type = params.pop('recording_type')
    low_vram = params.pop('low_vram')
    params['whisper_model'] = options.effective_whisper_model
    identity = [asr, PROMPT_VERSION, params, OLLAMA_MODEL]
    if recording_type != 'stream':
        identity.append(recording_type)
    if low_vram:
        identity.append('low-vram')
    if use_vision:
        identity.extend((VISION_MODEL, VISION_VERSION))
        if fast_vision:
            identity.append('fast')
    if series_target is not None:
        identity.extend(('series', series.VERSION, series_target))
    identifier = key(identity)
    directory = settings.work / 'jobs' / identifier
    with file_lock(directory / '.lock'):
        meta_path = directory / 'job.json'
        if not meta_path.exists():
            meta = {'source': signature, 'duration': metadata.duration, 'audio': metadata.audio,
                    'video_index': metadata.video_index, 'options': asdict(options),
                    'chunk_seconds': settings.chunk_seconds, 'transcript_id': asr}
            if series_target is not None:
                meta['series_target'] = series_target
            write_json(meta_path, meta)
        return Job(directory, read_json(meta_path))


def subtitle_video(settings, source, options, style, mode, stop, report, *, font=None, size=100, offset_ms=0):
    appearance = SubtitleAppearance(settings.font if font is None else font, style, size, mode, offset_ms)
    check_stop(stop)
    path = local_source(source, settings, for_subtitles=True)
    signature = source_signature(path)
    metadata = probe(path)
    check_source(signature)
    if not metadata.audio:
        raise AppError('В видео нет звуковой дорожки для распознавания.')
    if options.audio_track >= len(metadata.audio):
        raise AppError(f'Выберите звуковую дорожку от 0 до {len(metadata.audio) - 1}.')
    if min(metadata.dimensions) <= 0:
        raise AppError('Не удалось определить размер видео.')

    asr = transcript_id(settings, signature, options)
    job = Job(settings.work / 'subtitle-jobs' / asr, {
        'source': signature, 'duration': metadata.duration, 'transcript_id': asr,
        'chunk_seconds': settings.chunk_seconds,
    })
    size_params = [int(appearance.size)] if appearance.size != 100 else []
    timing = ['subtitle-offset', int(appearance.offset_ms)] if appearance.offset_ms else []
    suffix = key([RENDER_VERSION, asr, appearance.style, mode, appearance.font, settings.encoder,
                  *size_params, *timing])[:12]
    output = settings.exports / 'subtitles' / f'{safe_title(path.stem)}-subtitles-{suffix}.mp4'

    def notify(_phase, done, total, message):
        report(0.8 * done / total, message)

    with file_lock(job.directory / '.lock'):
        if not output.is_file():
            transcript = transcribe(job, options, stop, notify)
            check_stop(stop)
            if not transcript['words']:
                raise AppError('Whisper не распознал речь на выбранной дорожке.')
            report(0.85, 'Встраиваю субтитры в видео…')
            encoder = render(path, output, start=0, end=metadata.duration, video_index=metadata.video_index,
                             audio_track=options.audio_track, dimensions=metadata.dimensions, layout='original',
                             words=transcript['words'], subtitles=True, font=appearance.font,
                             encoder=detect_encoder(settings.encoder), signature=signature, stop=stop,
                             subtitle_style=appearance.style, subtitle_mode=mode, subtitle_size=appearance.size,
                             subtitle_offset_ms=appearance.offset_ms)
            LOG.info('Готово видео с субтитрами %s (%s)', output.name, encoder)
        check_source(signature)
    report(1.0, 'Видео с субтитрами готово.')
    return output


def continue_job(settings, job, stop, report, *, transcript_only=False, ollama=None):
    with file_lock(job.directory / '.lock'):
        state = job.state()
        path = job.transcript_dir / 'transcript.json'
        if state['phase'] == 'complete' and job.candidates_path.exists() and path.exists():
            report(1.0, state['message'])
            return job.candidates()
        options = AnalysisOptions(**job.meta['options'])
        series_target = job.meta.get('series_target')
        use_vision = options.visual_analysis and not transcript_only and series_target is None
        stages = ({'transcription': (0, 0.50), 'ranking': (0.50, 0.20), 'vision': (0.70, 0.20),
                   'vision_review': (0.90, 0.09)}
                  if use_vision else {'transcription': (0, 0.70), 'ranking': (0.70, 0.29)})
        if series_target is not None:
            stages['series'] = (.70, .29)

        def notify(phase, done, total, message):
            job.progress(phase, done, total, message)
            offset, weight = stages[phase]
            report(offset + weight * done / max(total, 1), message)

        try:
            check_source(job.meta['source'])
            check_stop(stop)
            engine = ollama or Ollama(settings.ollama_port, settings.ollama_timeout)
            if use_vision:
                notify('transcription', 0, 1, 'Проверяю локальную модель для анализа картинки.')
                vision_digest = engine.model_digest(VISION_MODEL)
            transcript = transcribe(job, options, stop, notify)
            check_stop(stop)
            if transcript_only:
                message = f'Транскрипция готова. Реплик: {len(transcript["units"])}.'
                job.progress('transcript_ready', 1, 1, message)
                report(1.0, message)
                return job.candidates()
            if series_target is not None:
                rows, message = series.build_series(job, transcript, series_target, engine, stop, notify)
            else:
                rows = rank(job, transcript, options, engine, stop, notify)
                if use_vision:
                    visual = rank_visual(job, options, engine, vision_digest, stop, notify)
                    rows = distinct_clips([*rows, *visual], options.limit)
                message = f'Анализ завершён. Кандидатов: {len(rows)}.'
                if use_vision:
                    message += f' По кадрам: {sum(row.get("origin") == "video" for row in rows)}.'
                if not rows:
                    message += ' Можно добавить отрезок вручную.'
            check_stop(stop)
            check_source(job.meta['source'])
            previous = job.candidates()
            by_id = {row['id']: row for row in previous}
            rows = [by_id.get(row['id'], row) for row in rows]
            rows.extend(row for row in previous if row['id'].startswith('manual-'))
            write_json(job.candidates_path, rows)
            job.progress('complete', 1, 1, message)
            LOG.info('Задача %s завершена, кандидатов: %s', job.id, len(rows))
            report(1.0, message)
            return rows
        except Exception as exc:
            state = job.state()
            phase = 'stopped' if isinstance(exc, Stopped) else 'error'
            message = str(exc) if isinstance(exc, AppError) else 'Ошибка. Подробности в work/streamclip.log.'
            job.progress(phase, state['done'], state['total'], message)
            if phase == 'error':
                LOG.exception('Задача %s завершилась ошибкой', job.id)
            raise


def original_bounds(row):
    return row.get('original_bounds', [row['start'], row['end']])


def find_candidate(rows, identifier):
    row = next((item for item in rows if item['id'] == identifier), None)
    if row is None:
        raise AppError('Этот клип отсутствует в задаче. Откройте её заново.')
    return row


def candidate_subtitles(row, default):
    saved = row.get('subtitle_settings') if row is not None else None
    if saved is None:
        return True, default
    return saved['enabled'], SubtitleAppearance(saved['font'], saved['style'], saved['size'], saved['mode'],
                                               saved.get('offset_ms', 0))


def review(job, identifier, start, end, title, status, *, relative=False, focus=None, subtitle_settings=None,
           edit_mode=None):
    title = ' '.join((title or '').split())
    if not 1 <= len(title) <= 100:
        raise AppError('Название должно содержать от 1 до 100 символов.')
    if status not in STATUSES:
        raise AppError('Неизвестный статус клипа.')
    if focus is not None:
        focus = validate_focus(focus)
    if edit_mode is not None:
        validate_edit_mode(edit_mode)
    with file_lock(job.directory / '.lock'):
        rows = job.candidates()
        row = find_candidate(rows, identifier) if identifier else None
        origin = original_bounds(row)[0] if relative and row else 0
        start, end = validate_bounds(start, end, job.duration, origin=origin)
        if identifier:
            row.setdefault('original_bounds', [row['start'], row['end']])
        else:
            row = {'id': f'manual-{uuid4().hex[:12]}', 'reason': 'Добавлен вручную.', 'score': 0}
            rows.append(row)
        row.update(start=start, end=end, title=title, status=status)
        if focus is not None:
            row['focus'] = focus
        if subtitle_settings is not None:
            enabled, appearance = subtitle_settings
            row['subtitle_settings'] = {'enabled': enabled, **asdict(appearance)}
        if edit_mode is not None:
            row['edit_mode'] = edit_mode
        write_json(job.candidates_path, rows)
        return row


def remove_approval(job, identifier):
    with file_lock(job.directory / '.lock'):
        rows = job.candidates()
        row = find_candidate(rows, identifier)
        if row['status'] != 'approved':
            raise AppError('Этого клипа уже нет в списке одобренных.')
        row['status'] = 'rejected'
        write_json(job.candidates_path, rows)
        return row


def transcript_words(job, subtitles):
    path = job.transcript_dir / 'transcript.json'
    if subtitles and path.is_file():
        return read_json(path)['words']
    if subtitles:
        raise AppError('Сначала завершите распознавание для субтитров или снимите галочку «Субтитры».')
    return []


def validate_focus(focus):
    if type(focus) not in (int, float) or not 0 <= focus <= 100:
        raise AppError('Положение крупного плана должно быть от 0 до 100.')
    return round(focus)


def layout_for_format(format_name, layout):
    if format_name not in FORMATS or layout not in LAYOUTS:
        raise AppError('Выберите формат и кадрирование из списка.')
    return 'fit' if format_name == 'wide' and layout in VERTICAL_LAYOUTS else layout


def edited_duration(start, end, ranges):
    return sum(right - left for left, right in ranges) if ranges else end - start


def protected_camera(job, masks, start, end, webcam_box):
    if any(mask.get('origin') == 'auto' and mask['start'] < end and mask['end'] > start for mask in masks):
        return webcam_box or cached_webcam(job, start, end)
    return None


def render_clip(settings, job, output, start, end, format_name, layout, words, subtitles, encoder,
                *, thumbnail=False, stop=None, focus=50, webcam_box=None, appearance=None, ranges=(), masks=(),
                banner=None, on_render=None, protected_webcam=None):
    duration = edited_duration(start, end, ranges)
    if format_name == 'shorts' and duration > 180.001:
        raise AppError('Для Shorts укажите длительность до 180 секунд.')
    check_source(job.meta['source'])
    w, h = FORMATS[format_name]
    dimensions = (w // 3, h // 3) if thumbnail else (w, h)
    if not output.exists():
        appearance = appearance or SubtitleAppearance(settings.font)
        track = None if job.meta.get('audio') == [] else job.meta['options']['audio_track']
        done = 0.
        message = 'Собираю видео с цензурой…' if masks else 'Собираю видео…'
        if on_render is not None:
            on_render(0., message)

        def render_range(target, left, right, codec, *, track_progress=True):
            def report_part(fraction):
                on_render(.98 * (done + (right - left) * fraction) / duration, message)

            return render(job.source, target, start=left, end=right, video_index=job.meta['video_index'],
                          audio_track=track, dimensions=dimensions, layout=layout,
                          words=words, subtitles=subtitles, font=appearance.font, encoder=codec,
                          subtitle_style=appearance.style, subtitle_size=appearance.size, subtitle_mode=appearance.mode,
                          signature=job.meta['source'], preview=thumbnail, stop=stop, focus=focus, webcam_box=webcam_box,
                          masks=masks, subtitle_offset_ms=appearance.offset_ms, banner=banner.path if banner else None,
                          banner_scale=banner.scale if banner else DEFAULT_SCALE,
                          on_render=report_part if on_render is not None and track_progress else None,
                          protected_webcam=protected_webcam)

        codec = encoder
        if ranges:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='parts-', dir=output.parent) as scratch:
                directory = Path(scratch)
                parts = []
                for index, (left, right) in enumerate(ranges):
                    part = directory / f'part-{index:03}.mp4'
                    result = render_range(part, left, right, codec)
                    if result != codec:
                        # Keep all parts on the same encoder for stream-copy concatenation.
                        codec = result
                        for previous, (first, last) in zip(parts, ranges[:index]):
                            render_range(previous, first, last, codec, track_progress=False)
                    parts.append(part)
                    done += right - left
                    if on_render is not None:
                        on_render(.98 * done / duration, message)
                joined = directory / 'joined.mp4'
                if on_render is not None:
                    on_render(.98, 'Соединяю отрезки…')
                concatenate(parts, joined, stop)
                check_source(job.meta['source'])
                joined.replace(output)
        else:
            codec = render_range(output, start, end, codec)
        LOG.info('Готов клип %s (%s)', output.name, codec)
    check_source(job.meta['source'])
    if on_render is not None:
        on_render(1., 'Видео готово.')
    return output


def preview(settings, job, start, end, format_name, layout, subtitles, encoder, stop, *, candidate_id=None, focus=None,
            on_webcam=None, appearance=None, edit_mode=None, on_edit=None, draft_masks=None, on_render=None):
    appearance = appearance if subtitles and appearance is not None else SubtitleAppearance(settings.font)
    with file_lock(job.directory / '.lock'):
        check_stop(stop)
        layout = layout_for_format(format_name, layout)
        row = find_candidate(job.candidates(), candidate_id) if candidate_id else None
        origin = original_bounds(row)[0] if row else 0
        start, end = validate_bounds(start, end, job.duration, origin=origin)
        masks = load_masks(job, candidate_id) if row else []
        if draft_masks is not None:
            masks = replace_automatic_masks(masks, draft_masks)
        banner = load_banner(job)
        if edit_mode is None:
            edit_mode = row.get('edit_mode', 'full') if row else 'full'
        ranges = plan_cuts(job, start, end, edit_mode, stop)
        if on_edit is not None:
            on_edit(max(0, len(ranges) - 1), end - start, edited_duration(start, end, ranges))
        if focus is None:
            focus = row.get('focus', 50) if row else 50
        focus = validate_focus(focus) if layout == 'focus' else 50
        webcam_box, webcam_params = None, []
        if layout == 'webcam':
            webcam_box = locate_webcam(settings, job, start, end, stop)
            webcam_params = [WEBCAM_VERSION, webcam_box]
            if on_webcam:
                on_webcam(webcam_box is not None)
            if webcam_box is None:
                layout = 'blur'
        protected_webcam = protected_camera(job, masks, start, end, webcam_box)
        name = key([PREVIEW_VERSION, RENDER_VERSION, job.id, start, end, format_name, layout,
                    subtitles, appearance.font, encoder, *([focus] if layout == 'focus' else []), *webcam_params,
                    *appearance.cache_options, *(['cuts', ranges] if ranges else []),
                    *(['masks', CENSOR_RENDER_VERSION, key(masks)] if masks else []),
                    *(['protected-webcam', protected_webcam] if protected_webcam else []),
                    *(banner.cache_options if banner else [])])
        output = settings.previews / f'{name}.mp4'
        if output.is_file():
            check_source(job.meta['source'])
            if on_render is not None:
                on_render(1., 'Видео готово.')
            return output
        words = transcript_words(job, subtitles)
        return render_clip(settings, job, output, start, end, format_name,
                           layout, words, subtitles, detect_encoder(encoder), thumbnail=True, stop=stop, focus=focus,
                           webcam_box=webcam_box, appearance=appearance, ranges=ranges, masks=masks, banner=banner,
                           on_render=on_render, protected_webcam=protected_webcam)


def export(settings, job, mode, layout, subtitles, encoder, stop, report, *, appearance=None, candidate_id=None):
    if mode not in ('shorts', 'wide', 'compilation'):
        raise AppError('Выберите формат экспорта.')
    format_name = 'wide' if mode == 'compilation' else mode
    layout = layout_for_format(format_name, layout)
    default = SubtitleAppearance(settings.font)
    word_default = SubtitleAppearance(settings.font, mode='words')
    with file_lock(job.directory / '.lock'):
        approved = sorted((row for row in job.candidates() if row['status'] == 'approved'),
                          key=lambda row: (row['start'], row['end'], row['id']))
        if not approved:
            raise AppError('Одобрите хотя бы один клип.')
        if candidate_id is not None:
            approved = [row for row in approved if row['id'] == candidate_id]
            if not approved:
                raise AppError('Выберите одобренный клип для экспорта.')
        plans = []
        planning_weight = .15 if any(row.get('edit_mode', 'full') != 'full' for row in approved) else 0
        for index, row in enumerate(approved):
            start, end = validate_bounds(row['start'], row['end'], job.duration)
            edit_mode = row.get('edit_mode', 'full')
            if edit_mode != 'full':
                report(planning_weight * index / len(approved), f'Ищу паузы в клипе «{row["title"]}».')
            ranges = plan_cuts(job, start, end, edit_mode, stop)
            if mode == 'shorts' and edited_duration(start, end, ranges) > 180.001:
                raise AppError(f'Сократите клип «{row["title"]}» до 180 секунд для Shorts.')
            plans.append(ranges)
        captions = ([candidate_subtitles(row, word_default) for row in approved]
                    if subtitles and appearance is None else [(subtitles, appearance or default)] * len(approved))
        words = transcript_words(job, any(enabled for enabled, _ in captions))
        banner = load_banner(job)
        chosen_encoder = detect_encoder(encoder)
        directory = settings.exports / f'{safe_title(job.source.stem)[:32]}-{job.id[:8]}'
        outputs = []
        without_webcam = 0
        with_uncertain_masks = 0
        total = len(approved) + (mode == 'compilation')
        for index, (row, ranges, (enabled, clip_appearance)) in enumerate(zip(approved, plans, captions)):
            check_stop(stop)
            progress = planning_weight + (1 - planning_weight) * index / total
            report(progress, f'Экспорт {index + 1} из {len(approved)}: {row["title"]}')
            start, end = row['start'], row['end']
            masks = load_masks(job, row['id'])
            if any(start < mask['end'] and end > mask['start'] and list(mask_warnings(mask)) for mask in masks):
                with_uncertain_masks += 1
            focus = validate_focus(row.get('focus', 50)) if layout == 'focus' else 50
            webcam_box, webcam_params = None, []
            clip_layout = layout
            if layout == 'webcam':
                report(progress, f'Ищу веб-камеру в клипе {index + 1} из {len(approved)}.')
                webcam_box = locate_webcam(settings, job, start, end, stop)
                webcam_params = [WEBCAM_VERSION, webcam_box]
                if webcam_box is None:
                    clip_layout = 'blur'
                    without_webcam += 1
            if not enabled:
                clip_appearance = default
            protected_webcam = protected_camera(job, masks, start, end, webcam_box)
            suffix = key([RENDER_VERSION, row['id'], start, end, clip_layout, enabled, clip_appearance.font, encoder,
                          *([focus] if layout == 'focus' else []), *webcam_params, *clip_appearance.cache_options,
                          *(['cuts', ranges] if ranges else []),
                          *(['masks', CENSOR_RENDER_VERSION, key(masks)] if masks else []),
                          *(['protected-webcam', protected_webcam] if protected_webcam else []),
                          *(banner.cache_options if banner else [])])[:10]
            output = directory / f'{safe_title(row["title"])}-{format_name}-{suffix}.mp4'

            def report_clip(fraction, message):
                report(progress + (1 - planning_weight) * fraction / total,
                       f'Клип {index + 1} из {len(approved)}. {message}')

            outputs.append(render_clip(settings, job, output, start, end, format_name, clip_layout, words if enabled else [],
                                       enabled, chosen_encoder, stop=stop, focus=focus, webcam_box=webcam_box,
                                       appearance=clip_appearance, ranges=ranges, masks=masks, banner=banner,
                                       on_render=report_clip, protected_webcam=protected_webcam))
        if mode == 'compilation':
            report(planning_weight + (1 - planning_weight) * len(approved) / total, 'Собираю горизонтальную подборку.')
            name = key([RENDER_VERSION, [path.name for path in outputs]])[:10]
            result = directory / f'Подборка-{name}.mp4'
            if not result.exists():
                concatenate(outputs, result, stop)
            outputs = [result]
        message = f'Экспорт завершён. Файлов: {len(outputs)}.'
        if without_webcam:
            message += f' Для {without_webcam} клипов использован полный кадр: веб-камера не найдена.'
        if with_uncertain_masks:
            message += f' Проверьте положение масок в клипах с неуверенным отслеживанием: {with_uncertain_masks}.'
        report(1.0, message)
        return outputs
