from dataclasses import asdict
import logging
from pathlib import Path
from uuid import uuid4

from .media import (SUBTITLE_MODES, SubtitleAppearance, check_stop, concatenate, detect_encoder, probe,
                    render, safe_title, validate_bounds)
from .rank import Ollama, PROMPT_VERSION, distinct_clips, rank
from .settings import AnalysisOptions, AppError, OLLAMA_MODEL, Stopped, VISION_MODEL
from .storage import (Job, check_source, file_lock, key, local_source, read_json,
                      source_signature, write_json)
from .transcribe import transcribe
from .vision import VISION_VERSION, rank_visual
from .webcam import VERSION as WEBCAM_VERSION, locate_webcam


LOG = logging.getLogger(__name__)
ASR_VERSION = 1
RENDER_VERSION = 1
PREVIEW_VERSION = 2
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


def prepare_job(settings, source, options):
    path = local_source(source, settings)
    signature = source_signature(path)
    metadata = probe(path)
    check_source(signature)
    if options.audio_track >= len(metadata.audio):
        if metadata.audio:
            audio = ', '.join(f'{i}: {desc}' for i, desc in enumerate(metadata.audio))
            raise AppError(f'Аудиодорожка {options.audio_track} недоступна. Дорожки: {audio}.')
        if not options.visual_analysis:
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
    identifier = key(identity)
    directory = settings.work / 'jobs' / identifier
    with file_lock(directory / '.lock'):
        meta_path = directory / 'job.json'
        if not meta_path.exists():
            write_json(meta_path, {'source': signature, 'duration': metadata.duration, 'audio': metadata.audio,
                                   'video_index': metadata.video_index, 'options': asdict(options),
                                   'chunk_seconds': settings.chunk_seconds, 'transcript_id': asr})
        return Job(directory, read_json(meta_path))


def subtitle_video(settings, source, options, style, mode, stop, report, *, font=None, size=100):
    appearance = SubtitleAppearance(settings.font if font is None else font, style, size)
    if mode not in SUBTITLE_MODES:
        raise AppError('Выберите способ показа субтитров.')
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
    suffix = key([RENDER_VERSION, asr, appearance.style, mode, appearance.font, settings.encoder, *size_params])[:12]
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
                             subtitle_style=appearance.style, subtitle_mode=mode, subtitle_size=appearance.size)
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
        use_vision = options.visual_analysis and not transcript_only
        stages = ({'transcription': (0, 0.50), 'ranking': (0.50, 0.20), 'vision': (0.70, 0.20),
                   'vision_review': (0.90, 0.09)}
                  if use_vision else {'transcription': (0, 0.70), 'ranking': (0.70, 0.29)})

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
            rows = rank(job, transcript, options, engine, stop, notify)
            if use_vision:
                visual = rank_visual(job, options, engine, vision_digest, stop, notify)
                rows = distinct_clips([*rows, *visual], options.limit)
            check_stop(stop)
            previous = job.candidates()
            by_id = {row['id']: row for row in previous}
            rows = [by_id.get(row['id'], row) for row in rows]
            rows.extend(row for row in previous if row['id'].startswith('manual-'))
            write_json(job.candidates_path, rows)
            message = f'Анализ завершён. Кандидатов: {len(rows)}.'
            if use_vision:
                message += f' По кадрам: {sum(row.get("origin") == "video" for row in rows)}.'
            if not rows:
                message += ' Можно добавить отрезок вручную.'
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


def review(job, identifier, start, end, title, status, *, relative=False, focus=None):
    title = ' '.join((title or '').split())
    if not 1 <= len(title) <= 100:
        raise AppError('Название должно содержать от 1 до 100 символов.')
    if status not in STATUSES:
        raise AppError('Неизвестный статус клипа.')
    if focus is not None:
        focus = validate_focus(focus)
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


def render_clip(settings, job, output, start, end, format_name, layout, words, subtitles, encoder,
                *, thumbnail=False, stop=None, focus=50, webcam_box=None, appearance=None):
    if format_name == 'shorts' and end - start > 180.001:
        raise AppError('Для Shorts укажите длительность до 180 секунд.')
    check_source(job.meta['source'])
    w, h = FORMATS[format_name]
    dimensions = (w // 3, h // 3) if thumbnail else (w, h)
    if not output.exists():
        appearance = appearance or SubtitleAppearance(settings.font)
        track = None if job.meta.get('audio') == [] else job.meta['options']['audio_track']
        codec = render(job.source, output, start=start, end=end, video_index=job.meta['video_index'],
                       audio_track=track, dimensions=dimensions, layout=layout,
                       words=words, subtitles=subtitles, font=appearance.font, encoder=encoder,
                       subtitle_style=appearance.style, subtitle_size=appearance.size,
                       signature=job.meta['source'], preview=thumbnail, stop=stop, focus=focus, webcam_box=webcam_box)
        LOG.info('Готов клип %s (%s)', output.name, codec)
    check_source(job.meta['source'])
    return output


def preview(settings, job, start, end, format_name, layout, subtitles, encoder, stop, *, candidate_id=None, focus=None,
            on_webcam=None, appearance=None):
    appearance = appearance if subtitles and appearance is not None else SubtitleAppearance(settings.font)
    with file_lock(job.directory / '.lock'):
        check_stop(stop)
        layout = layout_for_format(format_name, layout)
        row = find_candidate(job.candidates(), candidate_id) if candidate_id else None
        origin = original_bounds(row)[0] if row else 0
        start, end = validate_bounds(start, end, job.duration, origin=origin)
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
        name = key([PREVIEW_VERSION, RENDER_VERSION, job.id, start, end, format_name, layout,
                    subtitles, appearance.font, encoder, *([focus] if layout == 'focus' else []), *webcam_params,
                    *appearance.cache_options])
        output = settings.previews / f'{name}.mp4'
        if output.is_file():
            check_source(job.meta['source'])
            return output
        words = transcript_words(job, subtitles)
        return render_clip(settings, job, output, start, end, format_name,
                           layout, words, subtitles, detect_encoder(encoder), thumbnail=True, stop=stop, focus=focus,
                           webcam_box=webcam_box, appearance=appearance)


def export(settings, job, mode, layout, subtitles, encoder, stop, report, *, appearance=None):
    if mode not in ('shorts', 'wide', 'compilation'):
        raise AppError('Выберите формат экспорта.')
    format_name = 'wide' if mode == 'compilation' else mode
    layout = layout_for_format(format_name, layout)
    appearance = appearance if subtitles and appearance is not None else SubtitleAppearance(settings.font)
    with file_lock(job.directory / '.lock'):
        approved = sorted((row for row in job.candidates() if row['status'] == 'approved'),
                          key=lambda row: (row['start'], row['end'], row['id']))
        if not approved:
            raise AppError('Одобрите хотя бы один клип.')
        for row in approved:
            validate_bounds(row['start'], row['end'], job.duration)
            if mode == 'shorts' and row['end'] - row['start'] > 180.001:
                raise AppError(f'Сократите клип «{row["title"]}» до 180 секунд для Shorts.')
        words = transcript_words(job, subtitles)
        chosen_encoder = detect_encoder(encoder)
        directory = settings.exports / f'{safe_title(job.source.stem)[:32]}-{job.id[:8]}'
        outputs = []
        without_webcam = 0
        total = len(approved) + (mode == 'compilation')
        for index, row in enumerate(approved):
            check_stop(stop)
            report(index / total, f'Экспорт {index + 1} из {len(approved)}: {row["title"]}')
            start, end = row['start'], row['end']
            focus = validate_focus(row.get('focus', 50)) if layout == 'focus' else 50
            webcam_box, webcam_params = None, []
            clip_layout = layout
            if layout == 'webcam':
                report(index / total, f'Ищу веб-камеру в клипе {index + 1} из {len(approved)}.')
                webcam_box = locate_webcam(settings, job, start, end, stop)
                webcam_params = [WEBCAM_VERSION, webcam_box]
                if webcam_box is None:
                    clip_layout = 'blur'
                    without_webcam += 1
            suffix = key([RENDER_VERSION, row['id'], start, end, clip_layout, subtitles, appearance.font, encoder,
                          *([focus] if layout == 'focus' else []), *webcam_params, *appearance.cache_options])[:10]
            output = directory / f'{safe_title(row["title"])}-{format_name}-{suffix}.mp4'
            outputs.append(render_clip(settings, job, output, start, end, format_name, clip_layout, words,
                                       subtitles, chosen_encoder, stop=stop, focus=focus, webcam_box=webcam_box,
                                       appearance=appearance))
        if mode == 'compilation':
            report(len(approved) / total, 'Собираю горизонтальную подборку.')
            name = key([RENDER_VERSION, [path.name for path in outputs]])[:10]
            result = directory / f'Подборка-{name}.mp4'
            if not result.exists():
                concatenate(outputs, result, stop)
            outputs = [result]
        message = f'Экспорт завершён. Файлов: {len(outputs)}.'
        if without_webcam:
            message += f' Для {without_webcam} клипов использован полный кадр: веб-камера не найдена.'
        report(1.0, message)
        return outputs
