from array import array
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
import shutil
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch
import wave

from streamclip import banner, censor, censor_auto, cleanup, outro, pipeline, quick, recap, series
from streamclip.media import SubtitleAppearance, command, detect_encoder, extract_audio, probe, validate_bounds, write_ass
from streamclip.pacing import keep_ranges, keep_speech_ranges, plan_cuts, scan_pauses
from streamclip.rank import FILM_SYSTEM, Ollama, analysis_windows, distinct_clips, parse_response, to_candidate
from streamclip.settings import AnalysisOptions, AppError, Stopped, VISION_MODEL, load_settings
from streamclip.storage import Job, check_source, file_lock, key, list_jobs, load_job, read_json, source_signature, write_json
from streamclip.text_overlay import TextOverlay
from streamclip.transcribe import UNITS_VERSION, combine_words, owned_words, speech_units, transcribe
from streamclip.vision import (FILM_SYSTEM as FILM_VISION_SYSTEM, FrameBatch, Observation, bridge_pairs,
                               motion_reviews, visual_candidate, windows)
from streamclip.webcam import refine_box, stable_box, webcam_cache


def options(**changes):
    return replace(AnalysisOptions('large-v3', 'cpu', 0, 4, 35, 60, 10), **changes)


def simple_units():
    return [{'id': i, 'start': i * 5 + 0.4, 'end': i * 5 + 4.4, 'text': f'Реплика {i}.'}
            for i in range(21)]


def row(first, last, score=85):
    return {'start_id': first, 'end_id': last, 'score': score, 'title': 'Поворот', 'reason': 'Коза на крыше.'}


class SelectionTests(unittest.TestCase):
    def test_recap_covers_nine_hours_in_order_without_duplicates_or_budget_overrun(self):
        duration = 9 * 3600
        candidates = []
        for chapter in range(18):
            for index in range(3):
                start = 1800 * chapter + 60 + 90 * index
                candidates.append({'id': f'{chapter}-{index}', 'start': start, 'end': start + 55,
                                   'score': 99 if chapter < 4 else 72, 'status': 'pending'})
        duplicate = {**candidates[0], 'id': 'dup', 'start': 62, 'end': 119}
        selected = recap.select_episodes([duplicate, *reversed(candidates)], duration, 30)
        self.assertEqual(set(range(18)), {row['start'] // 1800 for row in selected})
        self.assertTrue(all(first['end'] <= second['start'] for first, second in zip(selected, selected[1:])))
        self.assertLessEqual(sum(row['end'] - row['start'] for row in selected), 30 * 60)
        self.assertTrue(all(row['status'] == 'approved' and row['edit_mode'] == 'tight' for row in selected))

    def test_series_adapts_count_to_forty_minutes_and_keeps_word_boundaries(self):
        duration = 2400
        words = [{'start': i + .15, 'end': i + .8, 'text': 'Итог.' if i % 11 == 4 else 'слово'}
                 for i in range(duration)]
        job = Mock(duration=duration)
        engine = Mock()
        engine.model_digest.side_effect = AppError('Модель выключена.')
        rows, message = series.build_series(job, {'words': words}, 50, engine, Event(), Mock())
        self.assertEqual(6, series.target_part_count(300, 50))
        self.assertEqual(48, len(rows))
        self.assertTrue(all(35 <= row['end'] - row['start'] <= 65 for row in rows))
        self.assertEqual((0, duration), (rows[0]['start'], rows[-1]['end']))
        self.assertEqual([row['end'] for row in rows[:-1]], [row['start'] for row in rows[1:]])
        self.assertTrue(all(not any(word['start'] < row['end'] < word['end'] for word in words) for row in rows))
        self.assertIn('таймкоды слов и паузы', message)

    def test_series_context_prefers_a_completed_reply_to_a_question_or_conjunction(self):
        words = [{'start': i + .1, 'end': i + .8, 'text': text} for i, text in enumerate(
            ['Что', 'случилось?', 'Я', 'остался,', 'потому', 'что', 'дождался', 'помощи.', 'Новая', 'история'])]
        marks = series.speech_boundaries(words, 10, [5])
        slots = series.candidate_slots(marks, [5], 5, .8)
        alternatives, = series.context_options(words, marks, slots, [5], 5)
        self.assertEqual(['Что случилось? Я остался, потому что дождался помощи.'],
                         [option['до'] for option in alternatives])

    def test_series_can_make_parts_longer_than_three_minutes(self):
        words = [{'start': i + .15, 'end': i + .8, 'text': 'Итог.'} for i in range(0, 600, 5)]
        engine = Mock()
        engine.model_digest.side_effect = AppError('Модель выключена.')
        rows, _ = series.build_series(Mock(duration=600), {'words': words}, 300, engine, Event(), Mock())
        self.assertEqual(1, series.target_part_count(600, 600))
        self.assertEqual(2, len(rows))
        self.assertTrue(all(row['end'] - row['start'] > 180 for row in rows))
        self.assertEqual(rows[0]['end'], rows[1]['start'])

    def test_auto_censor_filters_classes_and_duplicate_boxes(self):
        import numpy as np

        predictions = np.zeros((1, 22, 4), dtype=np.float32)
        predictions[0, :4, :] = np.array([[60, 61, 120, 120], [40, 40, 60, 220],
                                          [40, 40, 30, 30], [20, 20, 40, 20]])
        for index, (label, score) in enumerate([(3, .8), (3, .6), (1, .95), (4, .9)]):
            predictions[0, 4 + label, index] = score
        detections = censor_auto.decode_boxes(predictions, 320, 180)
        self.assertEqual([3], [detection.label for detection in detections])
        self.assertEqual((.125, 1 / 6, .25, 5 / 18), detections[0].box)

    def test_pacing_protects_sound_motion_and_recognized_speech(self):
        words = [{'start': 111, 'end': 115, 'text': 'Тихая реплика'}]
        still = [(1, 6), (9, 19)]
        quiet = [(0, 2), (4, 20)]
        self.assertEqual([[100, 115.9], [118.35, 120]], keep_ranges(100, 120, still, quiet, words))
        self.assertEqual([], keep_ranges(100, 120, [(0, 20)], [(0, 20)], []))
        self.assertEqual([], keep_speech_ranges(100, 120, []))

    def test_low_vram_caps_whisper_without_replacing_lighter_models(self):
        for name in ('large-v3', 'turbo', 'medium', 'small', 'base', 'tiny'):
            with self.subTest(model=name):
                self.assertEqual(name, options(whisper_model=name).effective_whisper_model)
                effective = 'medium' if name in ('large-v3', 'turbo') else name
                self.assertEqual(effective, options(whisper_model=name, low_vram=True).effective_whisper_model)

    def test_webcam_box_requires_two_agreeing_frames(self):
        self.assertEqual([2, 202, 206, 510], stable_box([[0, 200, 200, 500], [4, 204, 212, 520], []]))
        self.assertIsNone(stable_box([[0, 200, 200, 500], [700, 200, 900, 500], [0, 0, 1000, 1000]]))

    def test_webcam_edges_exclude_background_around_approximate_box(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, color in enumerate(('blue', 'green', 'black')):
                path = Path(directory) / f'{index}.png'
                frame = Image.new('RGB', (400, 250), color)
                ImageDraw.Draw(frame).rectangle((0, 50, 79, 129), fill='white')
                frame.save(path)
                paths.append(path)
            left, top, right, bottom = refine_box([0, 180, 222, 552], paths)
            self.assertEqual(0, left)
            self.assertTrue(196 <= top <= 210, top)
            self.assertTrue(192 <= right <= 201, right)
            self.assertTrue(512 <= bottom <= 524, bottom)

    def test_relative_bounds_allow_context_within_the_recording(self):
        self.assertEqual((57.25, 92.75), validate_bounds(-3, 32.5, 110, origin=60.25))
        self.assertEqual((61.03, 110.0306), validate_bounds(1, 50.001, 110.0306, origin=60.03))
        for start, end in [(-61, 15), (0, 51), (8, 8.49), (None, 15)]:
            with self.subTest(start=start, end=end), self.assertRaises(AppError):
                validate_bounds(start, end, 110, origin=60.25)

    def test_bridge_checks_matching_attempts_after_a_longer_pause(self):
        left = Observation(4, 7, {'title': 'Падение у того же препятствия', 'score': 90})
        right = Observation(24, 27, {'title': 'Повторное падение у того же препятствия', 'score': 90})
        unrelated = Observation(24, 27, {'title': 'Резкий обгон на трассе', 'score': 90})
        self.assertEqual([(0, left, right)], list(bridge_pairs([[left], [right]], 180)))
        self.assertEqual([], list(bridge_pairs([[left], [unrelated]], 180)))

    def test_motion_review_prefers_context_near_detected_burst(self):
        hints = [(0.5, 23.741), (32, 17.767), (61.5, 28.333)]
        self.assertEqual([(0, 28.5, 35.5)], list(motion_reviews(hints, 62)))

    def test_short_visual_highlight_survives_long_speech_clip(self):
        speech = {'start': 0, 'end': 60, 'score': 95}
        visual = {'start': 15, 'end': 30, 'score': 90, 'origin': 'video'}
        self.assertEqual([speech, visual], distinct_clips([speech, visual], 5))

    def test_json_validation(self):
        self.assertEqual([row(0, 1)], parse_response(json.dumps({'clips': [row(0, 1)]})))
        for content in ('{"clips":[{"title":"A"}]}', '[1]', '{"clips":[],"x":0}',
                        json.dumps({'clips': [row(True, 1)]}),
                        json.dumps({'clips': [row(0, 1, 101)]})):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_response(content)

    def test_windows_and_boundary_padding(self):
        units = simple_units()
        windows = list(analysis_windows(units, 35))
        self.assertEqual(list(range(len(units))), [i for w in windows for i in range(w.first, w.last + 1)])
        self.assertIn(windows[1].first, [u['id'] for u in windows[0].units])
        candidate = to_candidate(row(1, 3), windows[0], units, 110, options())
        self.assertEqual((5.05, 20.0), (candidate['start'], candidate['end']))
        self.assertIsNone(to_candidate(row(0, 999), windows[0], units, 110, options()))
        self.assertIsNone(to_candidate(row(0, 12), windows[0], units, 110, options()))

    def test_allows_long_moments_within_configured_limit(self):
        units = simple_units()
        window = next(analysis_windows(units, 180))
        proposal = row(0, 20)
        clip = to_candidate(proposal, window, units, 110, options(maximum=180))
        self.assertGreater(clip['end'] - clip['start'], 100)
        self.assertIsNone(to_candidate(proposal, window, units, 110, options(maximum=60)))

    def test_visual_windows_and_clip_boundaries(self):
        self.assertEqual([(0, 28), (20, 48), (40, 53.5)], list(windows(53.5)))
        settings = options(minimum=15, maximum=20)
        clip = visual_candidate(row(1, 7), 40, 10, 53.5, settings)
        self.assertEqual((37.4, 52.4, 'video'), (clip['start'], clip['end'], clip['origin']))
        self.assertIsNone(visual_candidate(row(1, 10), 40, 10, 53.5, settings))
        self.assertIsNone(visual_candidate(row(1, 7, 59), 40, 10, 53.5, settings))

    def test_deduplicates_by_intersection_and_keeps_best(self):
        rows = [{'start': 0, 'end': 20, 'score': 87}, {'start': 2, 'end': 16, 'score': 90},
                {'start': 20, 'end': 40, 'score': 80}]
        self.assertEqual([rows[1], rows[2]], distinct_clips(rows, 5))

    def test_ollama_only_connects_to_ipv4_loopback_and_retries_invalid_schema(self):
        with patch('streamclip.rank.http.client.HTTPConnection') as connection, self.assertLogs('streamclip.rank'):
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.side_effect = [
                b'{"message":{"content":"bad"}}',
                json.dumps({'message': {'content': json.dumps({'clips': [row(0, 1)]})}}).encode(),
            ]
            ollama = Ollama(11434, 11)
            window = next(analysis_windows(simple_units(), 35))
            self.assertEqual([row(0, 1)], ollama.select(window, options()))
            connection.assert_called_with('127.0.0.1', 11434, timeout=11)
            payload = json.loads(connection.return_value.request.call_args.kwargs['body'])
            self.assertEqual('qwen3:4b', payload['model'])
            self.assertFalse(payload['think'])
            self.assertIn('format', payload)

    def test_words_cross_audio_chunk_boundary(self):
        result = {'segments': [{'words': [{'word': 'Коза', 'start': 29.6, 'end': 30.2},
                                         {'word': 'пришла.', 'start': 30.3, 'end': 30.8}]}]}
        left = owned_words(result, 0, 0, 30, 60, 0)
        right = owned_words(result, 0, 30, 60, 60, 1)
        self.assertEqual(['Коза'], [x['text'] for x in left])
        self.assertEqual(['пришла.'], [x['text'] for x in right])
        self.assertEqual('Коза пришла.', speech_units(combine_words([left, right]))[0]['text'])

    def test_film_uses_narrative_prompt(self):
        window = next(analysis_windows(simple_units(), 35))
        with patch.object(Ollama, 'clip_response') as response:
            Ollama(11434, 10).select(window, options(recording_type='film'))
        self.assertEqual(FILM_SYSTEM, response.call_args.args[1])

    def test_splits_uninterrupted_speech_at_whole_words(self):
        words = [{'start': i / 2, 'end': (i + 1) / 2, 'text': f'слово{i}'} for i in range(160)]
        words[19]['text'] += ','
        units = speech_units(words)
        self.assertEqual(10, units[0]['end'])
        self.assertTrue(all(unit['end'] - unit['start'] <= 15 for unit in units))
        self.assertEqual(' '.join(w['text'] for w in words), ' '.join(u['text'] for u in units))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings = replace(load_settings(), root=Path(directory.name))
        recording = self.settings.root / 'видео.mp4'
        recording.write_bytes(b'original')
        self.job = Job(self.settings.work / 'jobs' / ('1' * 24), {
            'source': source_signature(recording), 'duration': 110.0,
            'transcript_id': 'test', 'chunk_seconds': 60, 'options': options().__dict__,
        })
        self.report = Mock()

    def test_each_speech_pause_threshold_uses_its_own_plan(self):
        write_json(self.job.transcript_dir / 'transcript.json', {'words': [
            {'start': start, 'end': end, 'text': 'Слово'}
            for start, end in [(1, 2), (4.5, 5), (8.5, 9), (13.5, 14), (19, 20)]
        ]})
        for mode, count in (('speech', 4), ('speech-3', 3), ('speech-4', 2), ('speech-5', 1)):
            with self.subTest(mode=mode):
                self.assertEqual(count, len(plan_cuts(self.job, 0, 20, mode, Event())) - 1)

    def test_series_long_part_passes_preview_and_export_duration_checks(self):
        self.job.meta.update(duration=600, series_target=600, video_index=0, audio=[])
        part = pipeline.review(self.job, None, 0, 600, 'Часть', 'approved')
        with patch('streamclip.pipeline.render', return_value='libx264') as render:
            pipeline.preview(self.settings, self.job, 0, 600, 'shorts', 'fit', False, 'cpu', Event(),
                             candidate_id=part['id'])
            pipeline.export(self.settings, self.job, 'shorts', 'fit', False, 'cpu', Event(), self.report,
                            candidate_id=part['id'])
        self.assertEqual([600, 600], [call.kwargs['end'] for call in render.call_args_list])

    def test_series_copies_current_settings_forward_and_exports_with_individual_edits(self):
        self.job.meta.update(series_target=25)
        first = pipeline.review(self.job, None, 0, 25, 'Первая', 'approved', render_settings=('fit', 'cpu'))
        template = pipeline.review(self.job, None, 25, 50, 'Вторая', 'approved')
        third = pipeline.review(self.job, None, 50, 75, 'Третья', 'rejected', edit_mode='tight')
        fourth = pipeline.review(self.job, None, 75, 100, 'Четвёртая', 'approved')
        pipeline.review(self.job, third['id'], 48, 75, third['title'], 'rejected')
        overlays = (TextOverlay('Начало'), TextOverlay('Серия', 100, 90, 125))
        style = SubtitleAppearance('Arial', 'box', 110, 'words', 80)
        written = pipeline.review(self.job, template['id'], 27, 52, 'Монтаж', 'approved', focus=85,
                                  subtitle_settings=(True, style), edit_mode='speech-4', text_overlays=overlays,
                                  render_settings=('focus', 'cpu'), apply_next=True)
        rows = self.job.candidates()
        self.assertEqual((first, written), tuple(rows[:2]))
        self.assertEqual((48, 75, 'Третья', 'rejected'),
                         tuple(rows[2][field] for field in ('start', 'end', 'title', 'status')))
        self.assertEqual(fourth, {field: rows[3][field] for field in fourth})
        for part in rows[2:]:
            self.assertEqual(overlays, pipeline.candidate_text_overlays(part))
            self.assertEqual((True, style), pipeline.candidate_subtitles(part, style))
            self.assertEqual((85, 'speech-4', 'focus', 'cpu'),
                             tuple(part[field] for field in ('focus', 'edit_mode', 'layout', 'encoder')))
        pipeline.review(self.job, fourth['id'], 75, 100, 'Четвёртая', 'approved',
                        render_settings=('crop', 'cpu'), text_overlays=(overlays[1],))
        write_json(self.job.transcript_dir / 'transcript.json', {'words': []})
        with patch('streamclip.pipeline.render_clip') as render, patch('streamclip.pipeline.plan_cuts', return_value=()) as cuts:
            render.side_effect = lambda _, __, output, *args, **kwargs: output
            pipeline.export(self.settings, self.job, 'shorts', 'fit', True, 'cpu', Event(), self.report)
            self.assertEqual(['fit', 'focus', 'crop'], [call.args[6] for call in render.call_args_list])
            self.assertEqual(['full', 'speech-4', 'speech-4'], [call.args[3] for call in cuts.call_args_list])
            self.assertEqual([(), overlays, (overlays[1],)], [call.kwargs['text_overlays'] for call in render.call_args_list])
            self.assertEqual(85, render.call_args_list[1].kwargs['focus'])
            render.reset_mock()
            pipeline.export(self.settings, self.job, 'shorts', 'fit', False, 'cpu', Event(), self.report,
                            use_part_layout=False, candidate_id=fourth['id'])
            self.assertEqual('fit', render.call_args.args[6])

    def test_cleanup_preserves_sources_shared_transcripts_and_default_exports(self):
        self.job.meta['transcript_id'] = 'a' * 24
        write_json(self.job.directory / 'job.json', self.job.meta)
        other = Job(self.job.directory.with_name('2' * 24), {**self.job.meta, 'recap_minutes': 30})
        write_json(other.directory / 'job.json', other.meta)
        transcript = self.job.transcript_dir / 'transcript.json'
        write_json(transcript, {'words': []})
        preview = self.settings.previews / self.job.id / 'preview.mp4'
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b'preview')
        copy = self.settings.work / 'http' / ('f' * 64) / preview.name
        copy.parent.mkdir(parents=True)
        copy.write_bytes(preview.read_bytes())
        legacy = self.settings.previews / 'unassigned.mp4'
        legacy.write_bytes(b'preview for an unknown task')
        exports = self.settings.exports / f'{self.job.source.stem}-{self.job.id[:8]}'
        exports.mkdir(parents=True)
        output = exports / ('clip-shorts-' + 'a' * 10 + '.mp4')
        output.write_bytes(b'export')
        plan = cleanup.inspect(self.settings, self.job, remove_upload=True)
        self.assertEqual({cleanup.JOB, cleanup.PREVIEWS}, set(plan.totals()))
        preview.write_bytes(b'new preview')
        with self.assertRaisesRegex(AppError, 'Список файлов изменился'):
            cleanup.remove(self.settings, self.job.id, plan.fingerprint, remove_upload=True)
        self.assertTrue(self.job.directory.exists())
        copy.write_bytes(preview.read_bytes())
        plan = cleanup.inspect(self.settings, self.job, remove_upload=True)
        self.assertGreater(cleanup.remove(self.settings, self.job.id, plan.fingerprint, remove_upload=True), 0)
        self.assertFalse(self.job.directory.exists())
        self.assertFalse(preview.exists())
        self.assertFalse(copy.exists())
        self.assertTrue(all(path.exists() for path in (self.job.source, other.directory, transcript, output, legacy)))

    def test_cleanup_can_remove_an_unshared_upload_and_selected_exports(self):
        original = self.job.source
        upload = self.settings.work / 'http' / ('b' * 64) / 'copy.mp4'
        upload.parent.mkdir(parents=True)
        upload.write_bytes(b'upload')
        self.job.meta.update(source=source_signature(upload), transcript_id='c' * 24)
        write_json(self.job.directory / 'job.json', self.job.meta)
        transcript = self.job.transcript_dir / 'transcript.json'
        write_json(transcript, {'words': []})
        directory = self.settings.exports / f'copy-{self.job.id[:8]}'
        directory.mkdir(parents=True)
        output = directory / ('clip-shorts-' + 'e' * 10 + '.mp4')
        unrelated = directory / 'my-video.mp4'
        output.write_bytes(b'export')
        unrelated.write_bytes(b'personal')
        plan = cleanup.inspect(self.settings, self.job, remove_exports=True, remove_upload=True)
        self.assertEqual({cleanup.JOB, cleanup.TRANSCRIPT, cleanup.UPLOAD, cleanup.EXPORTS}, set(plan.totals()))
        cleanup.remove(self.settings, self.job.id, plan.fingerprint, remove_upload=True, remove_exports=True)
        self.assertFalse(any(path.exists() for path in (upload, output, transcript, self.job.directory)))
        self.assertTrue(original.exists() and unrelated.exists())

    def test_series_cleanup_removes_generated_files_and_releases_uploaded_copy(self):
        original = self.job.source
        upload = self.settings.work / 'http-shorts' / ('b' * 64) / 'copy.mp4'
        upload.parent.mkdir(parents=True)
        upload.write_bytes(b'upload')
        self.job.meta.update(source=source_signature(upload), transcript_id='c' * 24, series_target=30)
        write_json(self.job.directory / 'job.json', self.job.meta)
        transcript = self.job.transcript_dir / 'transcript.json'
        write_json(transcript, {'words': []})
        archive = self.settings.previews / self.job.id / 'downloads' / 'Клипы.zip'
        output = self.settings.exports / f'copy-{self.job.id[:8]}' / ('part-shorts-' + 'e' * 10 + '.mp4')
        for file in (archive, output):
            file.parent.mkdir(parents=True)
            file.write_bytes(b'render')
        flags = {'remove_exports': True, 'remove_upload': True}
        plan = cleanup.inspect(self.settings, self.job, **flags)
        cleanup.remove(self.settings, self.job.id, plan.fingerprint, **flags)
        self.assertEqual([], list_jobs(self.settings, series_only=True))
        self.assertFalse(any(file.exists() for file in (archive, output, transcript, upload)))
        self.assertTrue(original.exists())

    def test_relative_edits_reopen_with_same_origin_and_export_absolute_bounds(self):
        original = pipeline.review(self.job, None, 58.3, 98.3, 'Клип', 'pending')
        self.assertEqual([58.3, 98.3], pipeline.original_bounds(original))
        pipeline.review(self.job, original['id'], 5, 25, 'Клип', 'approved', relative=True)
        saved, = self.job.candidates()
        self.assertEqual((63.3, 83.3), (saved['start'], saved['end']))
        self.assertEqual([58.3, 98.3], pipeline.original_bounds(saved))
        self.job.meta['video_index'] = 0
        with patch('streamclip.pipeline.render_clip') as render:
            pipeline.preview(self.settings, self.job, 5, 25, 'wide', 'fit', False, 'cpu', Event(),
                             candidate_id=saved['id'])
            pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report)
        self.assertEqual([(63.3, 83.3), (63.3, 83.3)], [call.args[3:5] for call in render.call_args_list])
        self.assertEqual('approved', saved['status'])

    def test_series_prefers_valid_semantic_boundary_and_resumes_from_saved_plan(self):
        self.job.meta.update(duration=100, series_target=50)
        words = [{'start': i + .12, 'end': i + .84, 'text': 'История закончилась.' if i == 51 else 'слово'}
                 for i in range(100)]
        engine = Mock()
        engine.model_digest.return_value = 'a' * 64

        def response(endpoint, payload):
            self.assertEqual('/api/chat', endpoint)
            groups = json.loads(payload['messages'][-1]['content'])
            chosen = {slot: next((item['cut'] for item in group if item['до'].endswith('История закончилась.')), -1)
                      for slot, group in groups.items()}
            return {'message': {'content': json.dumps(chosen)}}

        engine.request.side_effect = response
        transcript = {'words': words, 'units': []}
        write_json(self.job.transcript_dir / 'transcript.json', transcript)
        with patch('streamclip.pipeline.transcribe', return_value=transcript) as recognize:
            first = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=engine)
            second = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=engine)
        self.assertEqual(first, second)
        self.assertEqual('Смысловая граница по Qwen3', first[0]['reason'])
        self.assertAlmostEqual(51.98, first[0]['end'])
        self.assertEqual(['approved', 'approved'], [row['status'] for row in first])
        engine.request.assert_called_once()
        engine.unload.assert_called_once()
        recognize.assert_called_once()

    def test_saved_recordings_and_series_are_listed_separately(self):
        jobs = self.settings.work / 'jobs'
        recording_id, film_id, series_id, recap_id = ('a' * 24, 'b' * 24, 'c' * 24, 'd' * 24)
        write_json(jobs / recording_id / 'job.json', self.job.meta)
        write_json(jobs / film_id / 'job.json',
                   {**self.job.meta, 'options': {**self.job.meta['options'], 'recording_type': 'film'}})
        write_json(jobs / series_id / 'job.json', {**self.job.meta, 'series_target': 50})
        write_json(jobs / recap_id / 'job.json', {**self.job.meta, 'recap_minutes': 30})
        self.assertEqual({recording_id, film_id}, {identifier for _, identifier in list_jobs(self.settings)})
        self.assertEqual([series_id], [identifier for _, identifier in list_jobs(self.settings, series_only=True)])
        self.assertEqual([recap_id], [identifier for _, identifier in list_jobs(self.settings, recap_only=True)])
        self.assertEqual([recording_id], [identifier for _, identifier in list_jobs(self.settings, recording_type='stream')])
        self.assertEqual([film_id], [identifier for _, identifier in list_jobs(self.settings, recording_type='film')])

    def test_recap_resumes_its_blocks_and_reuses_them_at_another_target_length(self):
        self.job.meta.update(recap_minutes=30, options=options(limit=1).__dict__)
        transcript = {'units': simple_units(), 'words': [], 'units_version': UNITS_VERSION}
        write_json(self.job.transcript_dir / 'transcript.json', transcript)
        ollama = Mock()
        ollama.model_digest.return_value = 'a' * 64
        ollama.select.side_effect = [[row(0, 2)], AppError('Временный сбой')]
        with self.assertRaises(AppError), self.assertLogs('streamclip.pipeline'):
            pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual('error', self.job.state()['phase'])
        ollama.select.reset_mock(side_effect=True)
        ollama.select.return_value = [row(18, 19)]
        rows = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual(['0-2', '18-19'], [clip['id'] for clip in rows])
        self.assertEqual(1, ollama.select.call_count)
        self.assertTrue(ollama.select.call_args.kwargs['recap'])
        pipeline.toggle_recap_episode(self.job, '0-2')
        reopened = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual('rejected', reopened[0]['status'])
        new_target = Job(self.job.directory.with_name('2' * 24), {**self.job.meta, 'recap_minutes': 20})
        ollama.select.reset_mock()
        revised = pipeline.continue_job(self.settings, new_target, Event(), self.report, ollama=ollama)
        ollama.select.assert_not_called()
        self.assertEqual(['0-2', '18-19'], [clip['id'] for clip in revised])
        self.assertEqual('approved', revised[0]['status'])

    def test_auto_censor_tracks_a_brief_gap_and_keeps_manual_masks_when_saved(self):
        clip = pipeline.review(self.job, None, 10, 12, 'Автоцензура', 'approved')
        detector = Mock()
        detector.detect.side_effect = [[], [censor_auto.Detection(4, .8, (.2, .3, .4, .5))], [],
                                       [censor_auto.Detection(4, .7, (.29, .3, .49, .5))]]
        manual = {'id': 'manual', 'start': 10, 'end': 12, 'effect': 'pixel', 'sections': []}
        previous = {**manual, 'id': 'previous', 'origin': 'auto'}
        write_json(censor.mask_file(self.job, clip['id']), [manual, previous])
        with patch('streamclip.censor_auto.tracking_frames', return_value=[Path(f'{i}.jpg') for i in range(4)]):
            detected = censor_auto.detect_masks(self.settings, self.job, 10, 12, 'blur', Event(), Mock(), detector=detector)
        self.assertEqual([manual, previous], censor.load_masks(self.job, clip['id']))
        mask, = detected
        self.assertEqual((10, 10.625), (mask['start'], mask['end']))
        self.assertEqual([[10.125, .2, .3], [10.375, .29, .3]], mask['sections'][0]['positions'])
        with patch('streamclip.pipeline.render_clip') as render:
            pipeline.preview(self.settings, self.job, 0, 2, 'wide', 'fit', False, 'cpu', Event(),
                             candidate_id=clip['id'], draft_masks=detected)
        self.assertEqual([manual, mask], render.call_args.kwargs['masks'])
        self.assertEqual([manual, previous], censor.load_masks(self.job, clip['id']))
        censor.save_automatic_masks(self.job, clip['id'], detected)
        self.assertEqual([manual, mask], censor.load_masks(self.job, clip['id']))

    def test_auto_censor_rejects_weak_repeats_and_skips_known_webcam(self):
        start, end = 10., 12.
        write_json(webcam_cache(self.job, start, end), {'box': [0, 0, 300, 400]})
        camera = censor_auto.Detection(4, .92, (.05, .06, .20, .25))
        crosses_camera = censor_auto.Detection(4, .86, (.24, .09, .42, .29))
        wallpaper = censor_auto.Detection(4, .37, (.47, .50, .71, .75))
        flash = censor_auto.Detection(4, .88, (.70, .04, .92, .24))
        frames = [[camera, crosses_camera, wallpaper, flash], [camera, crosses_camera, wallpaper]]
        detector = Mock()
        with patch('streamclip.censor_auto.tracking_frames', return_value=[Path('a.jpg'), Path('b.jpg')]):
            detector.detect.side_effect = frames
            kept, = censor_auto.detect_masks(self.settings, self.job, start, end, 'blur', Event(), self.report,
                                             detector=detector)
            detector.detect.side_effect = frames
            sensitive = censor_auto.detect_masks(self.settings, self.job, start, end, 'blur', Event(), self.report,
                                                 detector=detector, sensitivity='sensitive')
        self.assertEqual(.24, kept['sections'][0]['positions'][0][1])
        self.assertEqual([.24, .47, .70], sorted(mask['sections'][0]['positions'][0][1] for mask in sensitive))

    def test_manual_censor_holds_a_fixed_area_and_avoids_drift_on_a_plain_first_frame(self):
        from PIL import Image

        clip = pipeline.review(self.job, None, 10, 20, 'Маска', 'approved')
        rectangle = (.2, .3, .4, .5)
        with patch('streamclip.censor.follow') as track:
            manual, _ = censor.save_mask(self.job, clip['id'], None, 12, 18, rectangle, 'blur', Event(), Mock(),
                                         movement='fixed')
            track.assert_not_called()
        self.assertEqual('fixed', manual['movement'])
        self.assertEqual([[12, .2, .3]], manual['sections'][0]['positions'])
        self.assertEqual([], list(censor.mask_warnings(manual)))

        frame = self.settings.root / 'plain.png'
        Image.new('RGB', (120, 100), (128, 128, 128)).save(frame)
        with patch('streamclip.censor.tracking_frames', return_value=[frame, frame]):
            fallback, _ = censor.save_mask(self.job, clip['id'], None, 12, 18, rectangle, 'blur', Event(), Mock())
        self.assertEqual([[12, .2, .3]], fallback['sections'][0]['positions'])
        self.assertEqual([12], list(censor.mask_warnings(fallback)))

    def test_export_only_renders_the_selected_approved_clip(self):
        first = pipeline.review(self.job, None, 10, 15, 'Первый', 'approved')
        second = pipeline.review(self.job, None, 30, 40, 'Второй', 'approved')
        pending = pipeline.review(self.job, None, 50, 55, 'На проверке', 'pending')
        with patch('streamclip.pipeline.render_clip') as render:
            pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report,
                            candidate_id=second['id'])
            self.assertEqual([(30, 40)], [call.args[3:5] for call in render.call_args_list])
            with self.assertRaises(AppError):
                pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report,
                                candidate_id=pending['id'])
            render.reset_mock()
            pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report)
            self.assertEqual([(first['start'], first['end']), (second['start'], second['end'])],
                             [call.args[3:5] for call in render.call_args_list])

    def test_remove_approval_preserves_edits_and_excludes_clip_from_later_exports(self):
        unwanted = pipeline.review(self.job, None, 10, 15, 'Первый', 'approved', focus=80,
                                   subtitle_settings=(True, SubtitleAppearance('Arial', mode='words')), edit_mode='speech')
        kept = pipeline.review(self.job, None, 30, 40, 'Второй', 'approved')

        removed = pipeline.remove_approval(self.job, unwanted['id'])
        expected = {**unwanted, 'status': 'rejected'}
        self.assertEqual(expected, removed)
        self.assertEqual([expected, kept], self.job.candidates())
        with self.assertRaises(AppError):
            pipeline.remove_approval(self.job, unwanted['id'])

        with patch('streamclip.pipeline.render_clip') as render:
            pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report)
            render.assert_called_once()
            self.assertEqual((30, 40), render.call_args.args[3:5])

        restored = pipeline.review(self.job, removed['id'], removed['start'], removed['end'], removed['title'], 'approved')
        self.assertEqual('approved', restored['status'])
        self.assertEqual(unwanted['subtitle_settings'], restored['subtitle_settings'])

    def test_speech_edit_uses_transcript_for_preview_and_export_without_scanning_media(self):
        clip = pipeline.review(self.job, None, 30, 44, 'Паузы', 'approved', edit_mode='speech')
        write_json(self.job.transcript_dir / 'transcript.json', {'words': [
            {'start': begin, 'end': end, 'text': 'Реплика'}
            for begin, end in [(30.2, 32), (33.5, 34), (36, 37), (42, 43)]]})
        expected = [[30, 34.45], [35.5, 37.45], [41.5, 44]]
        with patch('streamclip.pacing.scan_pauses', return_value=([], [])) as scan, \
                patch('streamclip.pipeline.render_clip') as render:
            pipeline.preview(self.settings, self.job, 0, 14, 'wide', 'fit', False, 'cpu', Event(),
                             candidate_id=clip['id'], edit_mode='tight')
            pipeline.preview(self.settings, self.job, 0, 14, 'wide', 'fit', False, 'cpu', Event(),
                             candidate_id=clip['id'])
            pipeline.export(self.settings, self.job, 'wide', 'fit', False, 'cpu', Event(), self.report)
        scan.assert_called_once()
        self.assertEqual([[], expected, expected], [call.kwargs['ranges'] for call in render.call_args_list])

    def test_recovers_transcription_after_first_chunk(self):
        stop = Event()
        result = {'segments': [{'words': [{'word': 'Речь.', 'start': 6.5, 'end': 7}]}]}
        with patch('streamclip.transcribe.load_whisper') as engine, \
                patch('streamclip.transcribe.extract_audio') as extract, patch('streamclip.transcribe.decode') as decode:
            engine.return_value.__enter__.return_value = (object(), 'cpu')
            decode.side_effect = lambda *_: (stop.set() or result)
            with self.assertRaises(Stopped):
                transcribe(self.job, options(), stop, self.report)
            self.assertTrue((self.job.transcript_dir / 'chunk-00000.json').is_file())
            stop.clear()
            decode.side_effect = None
            decode.return_value = result
            transcript = transcribe(self.job, options(), stop, self.report)
        self.assertEqual(2, extract.call_count)
        self.assertEqual([6.5, 60.5], [word['start'] for word in transcript['words']])
        self.assertEqual(transcript, read_json(self.job.transcript_dir / 'transcript.json'))

    def test_film_distinguishes_auto_language_transcript_from_stream(self):
        stream, film = options(), options(recording_type='film')
        signature = self.job.meta['source']
        legacy_key = pipeline.key([1, signature, stream.whisper_model, stream.device, stream.audio_track,
                                   self.settings.chunk_seconds])
        self.assertEqual(legacy_key, pipeline.transcript_id(self.settings, signature, stream))
        self.assertNotEqual(legacy_key, pipeline.transcript_id(self.settings, signature, film))
        result = {'segments': []}
        with patch('streamclip.transcribe.load_whisper') as engine, \
                patch('streamclip.transcribe.extract_audio'), patch('streamclip.transcribe.decode', return_value=result) as decode:
            engine.return_value.__enter__.return_value = (object(), 'cpu')
            transcript = transcribe(self.job, film, Event(), self.report)
        self.assertTrue(all(call.args[-1] is None for call in decode.call_args_list))
        self.assertEqual('auto', transcript['language'])

    def test_recovers_ranking_after_error_and_preserves_manual_review(self):
        stop = Event()
        transcript = {'words': [], 'units': simple_units(), 'units_version': UNITS_VERSION}
        write_json(self.job.transcript_dir / 'transcript.json', transcript)
        original = pipeline.review(self.job, None, 0, 6, 'Ручной клип', 'approved')
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.select.side_effect = [[row(0, 2)], AppError('Временный сбой')]
        with self.assertRaises(AppError), self.assertLogs('streamclip.pipeline'):
            pipeline.continue_job(self.settings, self.job, stop, self.report, ollama=ollama)
        self.assertEqual('error', self.job.state()['phase'])
        ollama.select.reset_mock(side_effect=True)
        ollama.select.return_value = [row(18, 19)]
        rows = pipeline.continue_job(self.settings, self.job, stop, self.report, ollama=ollama)
        self.assertEqual(1, ollama.select.call_count)
        self.assertEqual('complete', self.job.state()['phase'])
        self.assertEqual({original['id'], '0-2', '18-19'}, {clip['id'] for clip in rows})
        pipeline.review(self.job, '0-2', 1, 9, 'Правка', 'rejected')
        rows = pipeline.continue_job(self.settings, self.job, stop, self.report, ollama=ollama)
        self.assertEqual('rejected', next(clip['status'] for clip in rows if clip['id'] == '0-2'))

    def test_updates_legacy_units_without_loading_whisper(self):
        words = [{'start': i, 'end': i + 1, 'text': 'слово'} for i in range(70)]
        path = self.job.transcript_dir / 'transcript.json'
        write_json(path, {'words': words, 'units': [{'id': 0, 'start': 0, 'end': 70}]})
        with patch('streamclip.transcribe.load_whisper') as engine:
            transcript = transcribe(self.job, options(), Event(), self.report)
        engine.assert_not_called()
        self.assertEqual(words, transcript['words'])
        self.assertEqual(5, len(transcript['units']))
        self.assertEqual(UNITS_VERSION, read_json(path)['units_version'])

    def test_resumes_visual_pass_from_saved_block_with_no_audio(self):
        self.job.meta.update(duration=45.0, audio=[], options=options(visual_analysis=True).__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.clip_response.side_effect = [[row(4, 8)], AppError('Временный сбой')]
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'] * 3, 12)) as extract, \
                patch('streamclip.transcribe.load_whisper') as whisper, self.assertLogs('streamclip.pipeline'):
            with self.assertRaises(AppError):
                pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
            ollama.clip_response.reset_mock(side_effect=True)
            ollama.clip_response.return_value = [row(6, 9)]
            rows = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual(3, extract.call_count)
        self.assertEqual(1, ollama.clip_response.call_count)
        ollama.model_digest.assert_called_with(VISION_MODEL)
        whisper.assert_not_called()
        self.assertEqual({'v-0-4-8', 'v-20-6-9'}, {clip['id'] for clip in rows})

    def test_combines_speech_and_vision_without_duplicate_clips(self):
        self.job.meta['options'] = options(visual_analysis=True).__dict__
        write_json(self.job.transcript_dir / 'transcript.json',
                   {'words': [], 'units': simple_units(), 'units_version': UNITS_VERSION})
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.select.side_effect = [[row(0, 2)], [row(18, 19)]]
        ollama.clip_response.side_effect = [[row(1, 11, 92)]] + [[]] * 5
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'] * 7, 28)):
            rows = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual(['v-0-1-11', '18-19'], [clip['id'] for clip in rows])

    def test_visual_motion_pass_can_recover_event_missed_by_coarse_pass(self):
        self.job.meta.update(duration=20.0, audio=[], options=options(visual_analysis=True).__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.clip_response.side_effect = [[], [row(8, 13)]]
        samples = [FrameBatch(['sheet'] * 5, 20, (11.0, 18.0)), FrameBatch(['sheet'] * 7, 28)]
        with patch('streamclip.vision.extract_frames', side_effect=samples) as extract:
            clip, = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual('vm-7.5-8-13', clip['id'])
        self.assertEqual(0.25, extract.call_args.kwargs['interval'])
        self.assertLessEqual(clip['start'], 9.5)
        self.assertGreaterEqual(clip['end'], 10.75)

    def test_fast_vision_keeps_base_sampling_without_detail_pass(self):
        self.job.meta.update(duration=20.0, audio=[], options=options(visual_analysis=True, fast_vision=True).__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.clip_response.return_value = [row(3, 5)]
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'] * 3, 10, (8, 20))) as extract:
            clip, = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        extract.assert_called_once()
        self.assertEqual({'interval': 1, 'scan_motion': False, 'low_vram': False}, extract.call_args.kwargs)
        self.assertEqual((1, 8), (clip['start'], clip['end']))

    def test_film_vision_uses_narrative_prompt(self):
        self.job.meta.update(duration=18.0, audio=[], options=options(visual_analysis=True, recording_type='film').__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.clip_response.return_value = [row(1, 10)]
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'], 18)):
            clip, = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual(FILM_VISION_SYSTEM, ollama.clip_response.call_args.args[1])
        self.assertEqual('video', clip['origin'])

    def test_low_vram_uses_smaller_frames_and_context(self):
        self.job.meta.update(duration=18.0, audio=[], options=options(visual_analysis=True, low_vram=True).__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        ollama.clip_response.return_value = [row(0, 10)]
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'], 18)) as extract:
            pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertTrue(extract.call_args.kwargs['low_vram'])
        self.assertEqual(12288, ollama.clip_response.call_args.kwargs['context'])

    def test_low_vram_transcription_reuses_cache_for_medium(self):
        lean = options(low_vram=True)
        medium = options(whisper_model='medium')
        signature = self.job.meta['source']
        self.assertEqual(pipeline.transcript_id(self.settings, signature, medium),
                         pipeline.transcript_id(self.settings, signature, lean))
        with patch('streamclip.transcribe.load_whisper') as engine, \
                patch('streamclip.transcribe.extract_audio'), patch('streamclip.transcribe.decode', return_value={'segments': []}):
            engine.return_value.__enter__.return_value = (object(), 'cpu')
            transcribe(self.job, lean, Event(), self.report)
        engine.assert_called_once_with('medium', 'cpu')

    def test_bridge_requires_visual_confirmation_covering_both_events(self):
        self.job.meta.update(duration=45.0, audio=[], options=options(visual_analysis=True).__dict__)
        for index, bridge_result in enumerate(([row(1, 22)], [row(9, 22)], [])):
            with self.subTest(bridge_result=bridge_result):
                job = Job(self.job.directory.with_name(str(index + 2) * 24), self.job.meta)
                ollama = Mock()
                ollama.model_digest.return_value = 'f' * 64
                ollama.clip_response.side_effect = [[row(15, 24)], [row(4, 14)], bridge_result]
                with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'] * 7, 28)):
                    rows = pipeline.continue_job(self.settings, job, Event(), self.report, ollama=ollama)
                expected = ['vb-13-1-22'] if index == 0 else ['v-0-15-24', 'v-20-4-14']
                self.assertEqual(expected, [clip['id'] for clip in rows])

    def test_bridge_preserves_original_attempts_with_coarser_sampling(self):
        self.job.meta.update(duration=45.5, audio=[], options=options(maximum=180, visual_analysis=True).__dict__)
        ollama = Mock()
        ollama.model_digest.return_value = 'f' * 64
        attempt = {**row(4, 7), 'title': 'Повторное падение у того же препятствия'}
        ollama.clip_response.side_effect = [[attempt], [attempt], [row(4, 14)]]
        with patch('streamclip.vision.extract_frames', return_value=FrameBatch(['sheet'] * 7, 28)) as extract:
            clip, = pipeline.continue_job(self.settings, self.job, Event(), self.report, ollama=ollama)
        self.assertEqual(2, extract.call_args.kwargs['interval'])
        self.assertEqual('vb-0-4-14', clip['id'])
        self.assertLessEqual(clip['start'], 4)
        self.assertGreaterEqual(clip['end'], 27)

    def test_lock_and_source_change(self):
        path = self.job.directory / '.lock'
        with file_lock(path), self.assertRaises(AppError), file_lock(path):
            pass
        self.job.source.write_bytes(b'changed original')
        with self.assertRaises(AppError):
            check_source(self.job.meta['source'])

    def test_ass_is_utf8_and_literal_braces_cannot_inject_styles(self):
        ass = self.settings.root / 'пример.ass'
        write_ass(ass, [{'start': 10.1, 'end': 11.23, 'text': r'Привет {\pos(1,1)}'}],
                  10, 12, 1080, 1920, 'Arial')
        data = ass.read_text(encoding='utf-8-sig')
        self.assertIn('00:00:00.10,00:00:01.23', data)
        self.assertIn('Привет ｛＼pos(1,1)｝', data)

    def test_word_subtitles_use_separate_nonoverlapping_intervals_and_style(self):
        ass = self.settings.root / 'words.ass'
        words = [{'start': 0.1, 'end': 0.8, 'text': 'Привет'},
                 {'start': 0.5, 'end': 1.3, 'text': 'мой друг'}]
        write_ass(ass, words, 0, 2, 720, 1280, 'Arial', style='yellow', mode='words')
        lines = ass.read_text(encoding='utf-8-sig').splitlines()
        self.assertTrue(any(line.startswith('Style:') and '&H0000DEFF' in line for line in lines))
        dialogues = [line.split(',') for line in lines if line.startswith('Dialogue:')]
        self.assertEqual(['Привет', 'мой', 'друг'], [line[-1] for line in dialogues])
        self.assertEqual(dialogues[0][2], dialogues[1][1])
        self.assertEqual(dialogues[1][2], dialogues[2][1])

    def test_word_subtitle_offset_respects_cut_boundaries(self):
        ass = self.settings.root / 'shifted.ass'
        words = [{'start': 40.1, 'end': 40.4, 'text': 'Начало'},
                 {'start': 40.6, 'end': 40.95, 'text': 'Конец'},
                 {'start': 41.0, 'end': 41.4, 'text': 'За границей'}]
        for offset, expected in ((200, [('00:00:00.30', '00:00:00.60'), ('00:00:00.80', '00:00:01.00')]),
                                 (-200, [('00:00:00.00', '00:00:00.20'), ('00:00:00.40', '00:00:00.75')])):
            with self.subTest(offset=offset):
                write_ass(ass, words, 40, 41, 720, 1280, 'Arial', mode='words', offset_ms=offset)
                lines = ass.read_text(encoding='utf-8-sig').splitlines()
                actual = [tuple(line.split(',')[1:3]) for line in lines if line.startswith('Dialogue:')]
                self.assertEqual(expected, actual)

    def test_word_subtitles_remove_unicode_punctuation_and_preserve_word_times(self):
        ass = self.settings.root / 'punctuation.ass'
        words = [{'start': .15, 'end': .35, 'text': '«Привет,»'},
                 {'start': .35, 'end': .45, 'text': '—'},
                 {'start': .5, 'end': 1.1, 'text': 'мир! … сегодня？'},
                 {'start': 1.2, 'end': 1.6, 'text': 'из-за.'}]
        write_ass(ass, words, 0, 2, 720, 1280, 'Arial', mode='words')
        lines = [line.split(',', 9) for line in ass.read_text(encoding='utf-8-sig').splitlines()
                 if line.startswith('Dialogue:')]
        self.assertEqual(['Привет', 'мир', 'сегодня', 'изза'], [line[-1] for line in lines])
        self.assertEqual([('00:00:00.15', '00:00:00.35'), ('00:00:00.50', '00:00:00.70'),
                          ('00:00:00.90', '00:00:01.10'), ('00:00:01.20', '00:00:01.60')],
                         [tuple(line[1:3]) for line in lines])
        write_ass(ass, words, 0, 2, 720, 1280, 'Arial', mode='phrases')
        phrases = [line.split(',', 9)[-1] for line in ass.read_text(encoding='utf-8-sig').splitlines()
                   if line.startswith('Dialogue:')]
        self.assertEqual('«Привет,» — мир! … сегодня？ из-за.', ' '.join(phrases))

    def test_subtitle_appearance_changes_preview_and_export_without_changing_timestamps(self):
        row = pipeline.review(self.job, None, 30, 34, 'Клип', 'approved')
        appearance = SubtitleAppearance('Verdana', 'solid_box', 150)
        write_json(self.job.transcript_dir / 'transcript.json', {'words': [
            {'start': 31, 'end': 32, 'text': 'Проверка'}]})
        self.job.meta['video_index'] = 0
        with patch('streamclip.pipeline.render_clip') as render:
            pipeline.preview(self.settings, self.job, 0, 4, 'shorts', 'fit', True, 'cpu', Event(),
                             candidate_id=row['id'], appearance=appearance)
            pipeline.export(self.settings, self.job, 'shorts', 'fit', True, 'cpu', Event(), self.report,
                            appearance=appearance)
        for call in render.call_args_list:
            self.assertEqual((30, 34), call.args[3:5])
            self.assertEqual(appearance, call.kwargs['appearance'])
        ass = self.settings.root / 'styled.ass'
        write_ass(ass, [{'start': 31, 'end': 32, 'text': 'Проверка'}], 30, 34, 1080, 1920, appearance.font,
                  style=appearance.style, size_percent=appearance.size)
        content = ass.read_text(encoding='utf-8-sig')
        self.assertIn('Style: Dialogue,Verdana,86,', content)
        self.assertIn(',3,5,0,2,', content)
        self.assertIn('Dialogue: 0,00:00:01.00,00:00:02.00', content)

    def test_saved_subtitles_are_used_per_clip_and_can_be_overridden_for_export(self):
        captions = SubtitleAppearance('Verdana', 'box', 125, 'words', 120)
        phrases = replace(captions, mode='phrases')
        first = pipeline.review(self.job, None, 30, 34, 'По словам', 'approved',
                                subtitle_settings=(True, captions))
        pipeline.review(self.job, None, 40, 44, 'Без текста', 'approved', subtitle_settings=(False, captions))
        pipeline.review(self.job, None, 50, 54, 'Старый клип', 'approved')
        saved, _, _ = self.job.candidates()
        default = SubtitleAppearance(self.settings.font)
        self.assertEqual(140, default.size)
        self.assertEqual((True, captions), pipeline.candidate_subtitles(saved, default))
        write_json(self.job.transcript_dir / 'transcript.json', {'words': [
            {'start': 31, 'end': 32, 'text': 'Проверка режима'}]})
        self.job.meta['video_index'] = 0

        with patch('streamclip.pipeline.render', return_value='libx264') as render:
            by_word = pipeline.preview(self.settings, self.job, 0, 4, 'wide', 'fit', True, 'cpu', Event(),
                                       candidate_id=first['id'], appearance=captions)
            by_phrase = pipeline.preview(self.settings, self.job, 0, 4, 'wide', 'fit', True, 'cpu', Event(),
                                         candidate_id=first['id'], appearance=phrases)
            self.assertNotEqual(by_word, by_phrase)
            self.assertEqual(['words', 'phrases'], [call.kwargs['subtitle_mode'] for call in render.call_args_list])

            render.reset_mock()
            normal = pipeline.export(self.settings, self.job, 'wide', 'fit', True, 'cpu', Event(), self.report)
            calls = [call.kwargs for call in render.call_args_list]
            self.assertEqual([True, False, True], [call['subtitles'] for call in calls])
            self.assertEqual(['words', 'phrases', 'words'], [call['subtitle_mode'] for call in calls])
            self.assertEqual([125, 140, 140], [call['subtitle_size'] for call in calls])
            self.assertEqual([120, 0, 0], [call['subtitle_offset_ms'] for call in calls])
            self.assertEqual(['Verdana', default.font, default.font], [call['font'] for call in calls])
            self.assertEqual([], calls[1]['words'])

            render.reset_mock()
            uniform = pipeline.export(self.settings, self.job, 'wide', 'fit', True, 'cpu', Event(), self.report,
                                      appearance=phrases)
            self.assertNotEqual(normal[0], uniform[0])
            self.assertTrue(all(call.kwargs['subtitles'] for call in render.call_args_list))
            self.assertTrue(all(call.kwargs['subtitle_mode'] == 'phrases' for call in render.call_args_list))
            self.assertEqual((True, captions), pipeline.candidate_subtitles(self.job.candidates()[0], default))

    def test_join_checks_the_total_shorts_duration(self):
        first = pipeline.review(self.job, None, 0, 100, 'Первый', 'pending')
        second = pipeline.review(self.job, None, 10, 110, 'Второй', 'pending')
        with self.assertRaisesRegex(AppError, 'Склейка длиннее 3 минут'):
            pipeline.export(self.settings, self.job, 'shorts', 'fit', False, 'cpu', Event(), self.report,
                            join_ids=(first['id'], second['id']))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'требуются FFmpeg и FFprobe')
class MediaIntegrationTests(unittest.TestCase):
    def test_series_outro_is_appended_to_each_part_and_uses_matching_audio(self):
        from PIL import Image

        for audio_in_outro in (False, True):
            with self.subTest(audio_in_outro=audio_in_outro), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                settings = replace(load_settings(), root=root, encoder='cpu')
                source, ending = root / 'source.mp4', root / 'Концовка.mov'
                sine = ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100']
                command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                        *([] if audio_in_outro else sine), '-t', '2', '-c:v', 'libx264', source)
                command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=lime:size=240x120:rate=25',
                        *(sine if audio_in_outro else []), '-t', '4', '-c:v', 'libx264', ending)
                job = pipeline.prepare_job(settings, source, options(), series_target=30)
                first = pipeline.review(job, None, 0, 1, 'Первая', 'approved')
                pipeline.review(job, None, 1, 2, 'Вторая', 'approved')
                stop = Event()

                def preview():
                    return pipeline.preview(settings, job, 0, 1, 'shorts', 'crop', False, 'cpu', stop,
                                            candidate_id=first['id'])

                original_preview = preview()
                saved = outro.save_outro(settings, job, ending, stop)
                self.assertEqual(4, saved.duration)
                self.assertTrue(ending.is_file())
                job = load_job(settings, job.id)
                self.assertEqual(saved, outro.load_outro(job))
                with patch('streamclip.pipeline.plan_cuts', return_value=[(0, .3), (.65, 1)]):
                    edited = preview()
                self.assertAlmostEqual(4.65, probe(edited).duration, delta=.12)
                self.assertNotEqual(original_preview, edited)
                exports = pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', stop, Mock())
                self.assertEqual(2, len(exports))
                for path in (edited, *exports):
                    info = probe(path)
                    self.assertTrue(info.audio)
                    if path in exports:
                        self.assertEqual((1080, 1920), info.dimensions)
                        self.assertAlmostEqual(5, info.duration, delta=.12)
                    frame = root / 'frame.png'
                    for time, channel in ((.12, 2), (3.8, 1)):
                        command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', path, '-frames:v', 1, frame)
                        with Image.open(frame) as image:
                            self.assertGreater(image.getpixel((image.width // 2, image.height // 2))[channel], 220)
                    for left, audible in ((.1, not audio_in_outro), (2, audio_in_outro)):
                        audio = root / 'audio.wav'
                        extract_audio(path, audio, left, left + .15, 0)
                        with wave.open(str(audio), 'rb') as track:
                            samples = array('h', track.readframes(track.getnframes()))
                        self.assertEqual(audible, max(map(abs, samples)) > 500)
                self.assertEqual(2, len(list(saved.path.parent.glob('render-*.mp4'))))
                outro.remove_outro(job)
                self.assertIsNone(outro.load_outro(job))
                self.assertEqual(original_preview, preview())

    def test_series_manual_webcam_preview_export_and_reset(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'cameras.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=640x360:rate=24',
                    '-vf', 'drawbox=0:0:120:90:red:t=fill,drawbox=520:0:120:90:lime:t=fill',
                    '-t', '2', '-c:v', 'libx264', source)
            job = pipeline.prepare_job(settings, source, options(), series_target=30)
            first = pipeline.review(job, None, 0, 1, 'Первая', 'approved')
            second = pipeline.review(job, None, 1, 2, 'Вторая', 'approved')
            left, right = [0, 0, 187, 250], [813, 0, 1000, 250]
            pipeline.review(job, first['id'], 0, 1, 'Первая', 'approved', manual_webcam=left, apply_next=True,
                            render_settings=('webcam', 'cpu'))
            job = load_job(settings, job.id)
            self.assertEqual([left, left], [row['webcam_box'] for row in job.candidates()])

            def preview(box=None):
                return pipeline.preview(settings, job, 0, 1, 'shorts', 'webcam', False, 'cpu', Event(),
                                        candidate_id=first['id'], manual_webcam=box)

            with patch('streamclip.pipeline.locate_webcam', return_value=right) as auto:
                saved = preview()
                draft = preview(right)
                exported, = pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', Event(), Mock(),
                                            candidate_id=second['id'])
                auto.assert_not_called()
                self.assertNotEqual(saved, draft)
                self.assertEqual(draft, preview([]))
                auto.assert_called_once()
            for video, channel in ((saved, 0), (draft, 1), (exported, 0)):
                frame = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as image:
                    self.assertGreater(image.getpixel((image.width // 2, image.height // 5))[channel], 220)

            pipeline.review(job, first['id'], 0, 1, 'Первая', 'approved', manual_webcam=[])
            self.assertNotIn('webcam_box', job.candidates()[0])
            self.assertEqual(left, job.candidates()[1]['webcam_box'])

    def test_series_webcam_game_crop_matches_saved_horizontal_focus(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'panorama.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=640x360:rate=24',
                    '-vf', 'drawbox=0:0:280:360:lime:t=fill,drawbox=0:0:77:101:red:t=fill',
                    '-t', '1', '-c:v', 'libx264', source)
            job = pipeline.prepare_job(settings, source, options(), series_target=300)
            part = pipeline.review(job, None, 0, 1, 'Кадр', 'approved', focus=0)
            stop = Event()
            with patch('streamclip.pipeline.locate_webcam', return_value=[0, 0, 120, 280]):
                left = pipeline.preview(settings, job, 0, 1, 'shorts', 'webcam', False, 'cpu', stop,
                                        candidate_id=part['id'])
                right = pipeline.preview(settings, job, 0, 1, 'shorts', 'webcam', False, 'cpu', stop,
                                         candidate_id=part['id'], focus=100)
                pipeline.review(job, part['id'], 0, 1, 'Кадр', 'approved', focus=100, render_settings=('webcam', 'cpu'))
                exported, = pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', stop, Mock())
            self.assertNotEqual(left, right)
            for video, channel in ((left, 1), (right, 2), (exported, 2)):
                frame = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as image:
                    width, height = image.size
                    self.assertGreater(image.getpixel((width // 2, height // 5))[0], 220)
                    self.assertGreater(image.getpixel((width // 2, height * 7 // 10))[channel], 220)

    def test_quick_short_reuses_transcript_and_keeps_game_edges_under_webcam(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'segment.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                    '-f', 'lavfi', '-i', 'sine=frequency=480:sample_rate=48000',
                    '-vf', 'drawbox=x=0:y=0:w=80:h=54:color=red:t=fill,drawbox=x=284:y=0:w=36:h=180:color=lime:t=fill',
                    '-t', '6.5', '-c:v', 'libx264', '-c:a', 'aac', source)
            analysis = options()
            job = pipeline.prepare_job(settings, source, analysis, quick_short=True)
            self.assertTrue(job.is_quick)
            self.assertEqual([], list_jobs(settings))
            write_json(job.transcript_dir / 'transcript.json', {'units_version': UNITS_VERSION, 'units': [], 'words': [
                {'start': .15, 'end': 1.2, 'text': 'Начало'}, {'start': 4.5, 'end': 6.1, 'text': 'Итог'}]})
            stop = Event()
            appearance = SubtitleAppearance('Arial', mode='words')
            edit = quick.ShortOptions('webcam', 'fit', 50, 'speech', True, 'cpu')
            image = censor.frame_at(job, .25)
            manual = {'source': job.meta['source'], 'image': image, 'points': [(0, 0), (80, 54)]}
            with patch('streamclip.quick.locate_webcam', return_value=[0, 0, 250, 300]) as webcam, \
                    patch('streamclip.transcribe.load_whisper') as whisper:
                preview = quick.render_short(settings, source, analysis, edit, appearance, stop, Mock(), thumbnail=True)
                exported = quick.render_short(settings, source, analysis, edit, appearance, stop, Mock(), camera_frame=manual)
                webcam.assert_called_once()
                whisper.assert_not_called()
            for video, dimensions in ((preview, (360, 640)), (exported, (1080, 1920))):
                info = probe(video)
                self.assertEqual(dimensions, info.dimensions)
                self.assertTrue(info.audio)
                self.assertLess(info.duration, 5.)
                frame = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', .55, '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as image:
                    pixels = image.convert('RGB')
                width, height = pixels.size
                self.assertGreater(pixels.getpixel((width // 2, height // 5))[0], 220)
                self.assertGreater(pixels.getpixel((width - 10, height * 7 // 10))[1], 220)
                self.assertTrue(any(min(pixel) > 185 for pixel in
                                    pixels.crop((0, height * 3 // 4, width, height)).get_flattened_data()))

    def test_recap_exports_in_source_order_and_shortens_quiet_pauses(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'recording.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=160x90:rate=24',
                    '-f', 'lavfi', '-i', 'sine=frequency=480:sample_rate=48000',
                    '-vf', "drawbox=color=red:t=fill:enable='gte(t,10.5)'",
                    '-af', "volume=0.05:enable='between(t,3,8)'", '-t', '14', '-c:v', 'libx264', '-c:a', 'aac', source)
            job = pipeline.prepare_job(settings, source, options(), recap_minutes=30)
            pipeline.review(job, None, 11, 13.5, 'Развязка', 'approved', edit_mode='tight')
            episode = pipeline.review(job, None, 0, 10, 'Завязка', 'approved', edit_mode='tight')
            write_json(job.transcript_dir / 'transcript.json', {'words': [
                {'start': 1., 'end': 2.7, 'text': 'Начнём'}, {'start': 8.2, 'end': 9.5, 'text': 'Готово'}]})
            video, = pipeline.export(settings, job, 'recap', 'fit', False, 'cpu', Event(), Mock())
            info = probe(video)
            self.assertEqual((1920, 1080), info.dimensions)
            self.assertTrue(info.audio)
            self.assertGreater(info.duration, 7.5)
            self.assertLess(info.duration, 11)
            self.assertEqual([video], list(video.parent.glob('*.mp4')))
            for time, channel in ((.5, 2), (info.duration - .5, 0)):
                frame = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as image:
                    self.assertGreater(image.convert('RGB').getpixel((960, 540))[channel], 220)
            pipeline.toggle_recap_episode(job, episode['id'])
            separate, = pipeline.export(settings, job, 'recap-episode', 'fit', False, 'cpu', Event(), Mock(),
                                        candidate_id=episode['id'])
            separate_info = probe(separate)
            self.assertEqual((1920, 1080), separate_info.dimensions)
            self.assertTrue(separate_info.audio)
            self.assertAlmostEqual(info.duration - 2.5, separate_info.duration, delta=.12)
            self.assertEqual('rejected', pipeline.find_candidate(job.candidates(), episode['id'])['status'])
            self.assertNotEqual(separate, video)
            self.assertTrue(video.is_file())
            with self.assertRaisesRegex(AppError, 'Выберите эпизод'):
                pipeline.export(settings, job, 'recap-episode', 'fit', False, 'cpu', Event(), Mock())

    def test_join_selected_candidates_in_user_order_with_audible_output(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'source.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                    '-f', 'lavfi', '-i', 'sine=frequency=480', '-vf', "drawbox=color=red:t=fill:enable='gte(t,2)'",
                    '-t', '4', '-c:v', 'libx264', '-c:a', 'aac', source)
            job = pipeline.prepare_job(settings, source, options())
            early = pipeline.review(job, None, .2, 1.2, 'Синий', 'pending')
            late = pipeline.review(job, None, 2.7, 3.7, 'Красный', 'pending')
            stop = Event()
            with self.assertRaisesRegex(AppError, 'два разных клипа'):
                pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', stop, Mock(),
                                join_ids=(late['id'], late['id']))

            def join(order, *, thumbnail=False):
                video, = pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', stop, Mock(),
                                         join_ids=order, thumbnail=thumbnail)
                info = probe(video)
                self.assertEqual((360, 640) if thumbnail else (1080, 1920), info.dimensions)
                self.assertAlmostEqual(2., info.duration, delta=.12)
                self.assertTrue(info.audio)
                return video

            def center_rgb(video, time):
                frame = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as image:
                    return image.convert('RGB').getpixel((image.width // 2, image.height // 2))

            chosen = (late['id'], early['id'])
            preview = join(chosen, thumbnail=True)
            exported = join(chosen)
            reversed_preview = join(chosen[::-1], thumbnail=True)
            for video in (preview, exported):
                self.assertGreater(center_rgb(video, .25)[0], 220)
                self.assertGreater(center_rgb(video, 1.25)[2], 220)
            self.assertNotEqual(preview, reversed_preview)
            self.assertGreater(center_rgb(reversed_preview, .25)[2], 220)
            self.assertEqual([exported], list(exported.parent.glob('*.mp4')))
            self.assertEqual([early, late], job.candidates())

    def test_stream_banner_stays_centered_throughout_preview_and_export_with_cuts(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            recording = root / 'stream.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                    '-t', '3', '-c:v', 'libx264', recording)
            job = pipeline.prepare_job(settings, recording, options(visual_analysis=True))
            clip = pipeline.review(job, None, 0, 3, 'С баннером', 'approved', edit_mode='tight')
            image_path = root / 'Twitch.png'
            image = Image.new('RGBA', (240, 100))
            ImageDraw.Draw(image).rectangle((20, 25, 219, 74), fill=(255, 0, 0, 255))
            image.save(image_path)
            stop = Event()
            with patch('streamclip.pipeline.plan_cuts', return_value=[[0, 1.2], [2, 3]]):
                original = pipeline.preview(settings, job, 0, 3, 'wide', 'fit', False, 'cpu', stop,
                                            candidate_id=clip['id'])
                saved = banner.save_banner(job, image_path)
                self.assertEqual(saved, banner.load_banner(load_job(settings, job.id)))
                with Image.open(saved.path) as normalized:
                    self.assertEqual((200, 50), normalized.size)
                movie = Job(job.directory, {**job.meta, 'options': {**job.meta['options'], 'recording_type': 'film'}})
                self.assertIsNone(banner.load_banner(movie))
                with self.assertRaises(AppError):
                    banner.save_banner(movie, image_path)

                preview = pipeline.preview(settings, job, 0, 3, 'wide', 'fit', False, 'cpu', stop,
                                           candidate_id=clip['id'])
                vertical, = pipeline.export(settings, job, 'shorts', 'fit', False, 'cpu', stop, Mock())
                self.assertNotEqual(original, preview)
                for video in (preview, vertical):
                    output = root / 'frame.png'
                    for time in (.05, 1.55, 2.12):
                        command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', video, '-frames:v', '1', output)
                        with Image.open(output) as pixels:
                            self.assertGreater(pixels.getpixel((pixels.width // 2, pixels.height // 2))[0], 220)
                            self.assertGreater(pixels.getpixel((10, pixels.height // 2))[2], 220)
                banner.remove_banner(job)
                self.assertFalse(saved.path.exists())
                self.assertEqual(original, pipeline.preview(settings, job, 0, 3, 'wide', 'fit', False, 'cpu', stop,
                                                            candidate_id=clip['id']))

    def test_series_multiple_text_overlays_preview_export_and_legacy_migration(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            recording = root / 'series.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                    '-t', '2', '-c:v', 'libx264', recording)
            job = pipeline.prepare_job(settings, recording, options(), series_target=30)
            top_left = TextOverlay('Текст\n50% {тест}', 0, 0, 100)
            bottom_right = TextOverlay('Вторая надпись', 100, 100, 125)
            part = pipeline.review(job, None, 0, 1, 'Часть 1', 'approved')
            next_part = pipeline.review(job, None, 1, 2, 'Часть 2', 'approved')
            write_json(job.candidates_path, [{**part, 'text_overlay': asdict(top_left)}, next_part])
            self.assertEqual(pipeline.candidate_text_overlays(job.candidates()[0]), (top_left,))
            self.assertFalse(pipeline.candidate_text_overlays(next_part))
            image_path = root / 'banner.png'
            Image.new('RGB', (200, 36), 'red').save(image_path)
            banner.save_banner(job, image_path)
            stop = Event()

            def preview(draft=None):
                return pipeline.preview(settings, job, 0, 1, 'shorts', 'crop', False, 'cpu', stop,
                                        candidate_id=part['id'], text_overlays=draft)

            def text_mask(video, timestamp):
                output = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', timestamp, '-i', video, '-frames:v', '1', output)
                with Image.open(output) as image:
                    self.assertGreater(image.getpixel((image.width // 2, image.height // 2))[0], 220)
                    return image.convert('L').point(lambda value: 255 if value > 170 else 0)

            first = preview()
            overlays = (top_left, bottom_right)
            both = preview(overlays)
            self.assertNotEqual(first, both)
            pipeline.review(job, part['id'], 0, 1, 'Часть 1', 'approved', text_overlays=overlays)
            loaded = load_job(settings, job.id)
            saved = loaded.candidates()[0]
            self.assertNotIn('text_overlay', saved)
            self.assertEqual(pipeline.candidate_text_overlays(saved), overlays)
            exported, = pipeline.export(settings, loaded, 'shorts', 'crop', False, 'cpu', stop, Mock(),
                                        candidate_id=part['id'])
            for video in (both, exported):
                mask = text_mask(video, .8)
                width, height = mask.size
                x0, y0, _, _ = mask.crop((0, 0, width, height // 2)).getbbox()
                _, _, x1, y1 = mask.crop((0, height // 2, width, height)).getbbox()
                self.assertLess(x0 / width, .06)
                self.assertLess(y0 / height, .05)
                self.assertGreater(x1 / width, .94)
                self.assertGreater(y1 / height, .45)
            self.assertIsNone(text_mask(preview(()), .8).getbbox())
            pipeline.review(job, part['id'], 0, 1, 'Часть 1', 'approved', text_overlays=())
            self.assertNotIn('text_overlays', job.candidates()[0])
            self.assertIsNone(text_mask(preview(), .8).getbbox())

    def test_series_banner_uses_saved_scale_in_preview_and_export_with_subtitles(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            recording = root / 'series.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=24',
                    '-t', '2', '-c:v', 'libx264', recording)
            job = pipeline.prepare_job(settings, recording, options(recording_type='film'), series_target=30)
            appearance = SubtitleAppearance('Arial', style='solid_box', size=120, mode='words')
            clip = pipeline.review(job, None, 0, 2, 'Часть 1', 'approved', subtitle_settings=(True, appearance))
            write_json(job.transcript_dir / 'transcript.json',
                       {'words': [{'start': .3, 'end': 1.5, 'text': 'Привет'}], 'units': []})
            image_path = root / 'banner.png'
            Image.new('RGB', (200, 36), 'red').save(image_path)
            stop = Event()

            def preview(current_job):
                return pipeline.preview(settings, current_job, 0, 2, 'shorts', 'fit', True, 'cpu', stop,
                                        candidate_id=clip['id'], appearance=appearance)

            def frame_at(video, time):
                output = root / 'frame.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', video, '-frames:v', '1', output)
                with Image.open(output) as image:
                    return image.convert('RGB')

            def banner_width(frame):
                center_y = frame.height // 2
                red = [x for x in range(frame.width) if frame.getpixel((x, center_y))[0] > 220]
                self.assertAlmostEqual((red[0] + red[-1]) / 2, frame.width / 2, delta=2)
                return len(red) / frame.width

            banner.save_banner(job, image_path)
            normal = preview(job)
            with self.assertRaises(AppError):
                banner.resize_banner(job, 0)
            banner.resize_banner(job, 50)
            reopened = load_job(settings, job.id)
            self.assertEqual(50, banner.load_banner(reopened).scale)
            small = preview(reopened)
            self.assertNotEqual(normal, small)
            exported, = pipeline.export(settings, reopened, 'shorts', 'fit', True, 'cpu', stop, Mock())
            self.assertAlmostEqual(.64, banner_width(frame_at(normal, .6)), delta=.02)
            for video in (small, exported):
                self.assertAlmostEqual(.32, banner_width(frame_at(video, .08)), delta=.02)
                frame = frame_at(video, .6)
                self.assertAlmostEqual(.32, banner_width(frame), delta=.02)
                lower = frame.crop((0, frame.height * 7 // 10, frame.width, frame.height))
                self.assertTrue(any(min(pixel) > 190 for pixel in lower.get_flattened_data()))
                self.assertAlmostEqual(.32, banner_width(frame_at(video, 1.9)), delta=.02)

    def test_censor_tracks_movement_and_renders_both_effects_only_in_the_chosen_interval(self):
        from PIL import Image, ImageDraw, ImageStat

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            frames = root / 'frames'
            frames.mkdir()
            for index in range(40):
                image = Image.new('RGB', (320, 180), (40, 35, 70))
                draw = ImageDraw.Draw(image)
                x = 21 + 3 * index
                for y in range(12):
                    for column in range(12):
                        left, top = x + column * 4, 50 + y * 4
                        draw.rectangle((left, top, left + 3, top + 3),
                                       fill='white' if (y + column) % 2 else 'black')
                image.save(frames / f'{index:03}.png')
            source = root / 'moving.mp4'
            command('ffmpeg', '-v', 'error', '-framerate', '10', '-i', frames / '%03d.png',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', source)
            job = pipeline.prepare_job(settings, source, options(visual_analysis=True))
            row = pipeline.review(job, None, 0, 4, 'Объект', 'approved')
            stop = Event()
            snapshots = root / 'snapshot.png'

            def contrast(video, time):
                command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', video, '-frames:v', '1', snapshots)
                with Image.open(snapshots) as image:
                    image = image.resize((320, 180)).convert('L')
                    x = 21 + 3 * round(time * 10)
                    return ImageStat.Stat(image.crop((x + 6, 56, x + 42, 92))).stddev[0]

            original = pipeline.preview(settings, job, 0, 4, 'wide', 'fit', False, 'cpu', stop, candidate_id=row['id'])
            rendered = []
            for effect in censor.EFFECTS:
                mask, _ = censor.save_mask(job, row['id'], None, .5, 3.5, (28/320, 48/180, 88/320, 100/180),
                                           effect, stop, Mock())
                points = mask['sections'][0]['positions']
                self.assertGreater(points[-1][1] - points[0][1], .2)
                self.assertFalse(list(censor.mask_warnings(mask)))
                masked = pipeline.preview(settings, job, 0, 4, 'wide', 'fit', False, 'cpu', stop, candidate_id=row['id'])
                rendered.append(masked)
                self.assertLess(contrast(masked, 2), contrast(original, 2) / 2)
                self.assertAlmostEqual(contrast(masked, 3.7), contrast(original, 3.7), delta=3)

                fixed, _ = censor.save_mask(job, row['id'], mask['id'], 2, 3.5, (74/320, 46/180, 133/320, 101/180),
                                            effect, stop, Mock())
                self.assertEqual([.5, 2], [section['start'] for section in fixed['sections']])
                exported, = pipeline.export(settings, job, 'wide', 'fit', False, 'cpu', stop, Mock())
                self.assertLess(contrast(exported, 2.8), contrast(original, 2.8) / 2)
                censor.remove_mask(job, row['id'], mask['id'])

            self.assertEqual(2, len(set(rendered)))
            self.assertFalse(censor.load_masks(job, row['id']))

    def test_many_censor_masks_preserve_timing_and_allow_a_banner(self):
        from PIL import Image, ImageDraw, ImageStat

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            still = root / 'checker.png'
            picture = Image.new('RGB', (320, 180), (35, 75, 165))
            draw = ImageDraw.Draw(picture)
            for x0, x1, y0, y1 in [(16, 144, 36, 72), (176, 272, 104, 148)]:
                for y in range(y0, y1, 4):
                    for x in range(x0, x1, 4):
                        draw.rectangle((x, y, x + 3, y + 3), fill='white' if (x + y) % 8 else 'black')
            picture.save(still)
            source = root / 'checker.mp4'
            command('ffmpeg', '-v', 'error', '-loop', '1', '-i', still, '-t', '3',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', source)
            job = pipeline.prepare_job(settings, source, options(visual_analysis=True))
            row = pipeline.review(job, None, 0, 3, 'Несколько масок', 'approved')
            logo = root / 'logo.png'
            Image.new('RGB', (100, 16), 'red').save(logo)
            banner.save_banner(job, logo)

            def mask(identifier, effect, rectangle):
                return {'id': identifier, 'start': .5, 'end': 2.3, 'effect': effect,
                        'sections': [censor.fixed_section(.5, rectangle)]}

            moving = mask('moving', 'blur', (.05, .18, .25, .42))
            moving['sections'][0]['positions'].append([1.5, .25, .18])
            masks = [moving, mask('pixel', 'pixel', (.59, .58, .85, .84))]
            masks.extend(mask(str(i), 'blur', (i * .06, .02, i * .06 + .05, .10)) for i in range(6))
            write_json(censor.mask_file(job, row['id']), masks)
            progress = Mock()
            preview = pipeline.preview(settings, job, 0, 3, 'wide', 'fit', False, 'cpu', Event(),
                                       candidate_id=row['id'], on_render=progress)
            self.assertEqual((0., 'Собираю видео с цензурой…'), progress.call_args_list[0].args)
            self.assertEqual((1., 'Видео готово.'), progress.call_args.args)

            def snapshot(time):
                output = root / 'snapshot.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', time, '-i', preview, '-frames:v', '1', output)
                with Image.open(output) as frame:
                    return frame.resize((320, 180)).convert('RGB')

            before, during, after = (snapshot(time) for time in (.3, 1.4, 2.6))
            for box in ((91, 43, 119, 65), (207, 113, 244, 134)):
                contrasts = [ImageStat.Stat(frame.crop(box).convert('L')).stddev[0]
                             for frame in (before, during, after)]
                self.assertLess(contrasts[1], min(contrasts[0], contrasts[2]) / 2)
            self.assertGreater(during.getpixel((160, 90))[0], 220)
            self.assertLess(sum(abs(a - b) for a, b in zip(before.getpixel((300, 90)), during.getpixel((300, 90)))), 10)

    def test_automatic_censor_stops_at_webcam_edges_and_manual_mask_can_cover_camera(self):
        from PIL import Image, ImageDraw, ImageStat

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            checker = Image.new('RGB', (320, 180), 'black')
            draw = ImageDraw.Draw(checker)
            for x in range(0, 320, 8):
                for y in range(x % 16, 180, 16):
                    draw.rectangle((x, y, x + 7, y + 7), fill='white')
            still = root / 'checker.png'
            checker.save(still)
            source = root / 'checker.mp4'
            command('ffmpeg', '-v', 'error', '-loop', '1', '-i', still, '-t', '1',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', source)
            job = pipeline.prepare_job(settings, source, options(visual_analysis=True))
            row = pipeline.review(job, None, 0, 1, 'Стрим', 'approved')
            automatic = {'id': 'auto', 'origin': 'auto', 'start': 0., 'end': 1., 'effect': 'blur',
                         'sections': [censor.fixed_section(0., (.10, .20, .75, .58))]}
            masks_path = censor.mask_file(job, row['id'])
            write_json(masks_path, [automatic])
            unprotected = pipeline.preview(settings, job, 0., 1., 'wide', 'fit', False, 'cpu', Event(),
                                           candidate_id=row['id'])

            write_json(webcam_cache(job, 0., 1.), {'box': [0, 100, 450, 650]})
            protected = pipeline.preview(settings, job, 0., 1., 'wide', 'fit', False, 'cpu', Event(),
                                         candidate_id=row['id'])
            self.assertNotEqual(protected, unprotected)
            self.assertEqual([automatic], read_json(masks_path))
            manual = {'id': 'manual', 'start': 0., 'end': 1., 'effect': 'blur',
                      'sections': [censor.fixed_section(0., (.12, .25, .24, .50))]}
            write_json(masks_path, [automatic, manual])
            exported, = pipeline.export(settings, job, 'wide', 'fit', False, 'cpu', Event(), Mock(),
                                        candidate_id=row['id'])

            def contrast(video, rectangle):
                output = root / 'snapshot.png'
                command('ffmpeg', '-v', 'error', '-y', '-ss', .25, '-i', video, '-frames:v', '1', output)
                with Image.open(output) as frame:
                    sample = frame.resize((320, 180)).convert('L').crop(rectangle)
                    return ImageStat.Stat(sample).stddev[0]

            within_camera = (90, 55, 135, 85)
            within_manual_mask = (45, 52, 71, 82)
            within_game = (157, 55, 218, 85)
            self.assertLess(contrast(unprotected, within_camera), 40)
            self.assertGreater(contrast(protected, within_camera), 80)
            self.assertGreater(contrast(exported, within_camera), 80)
            self.assertGreater(contrast(protected, within_manual_mask), 80)
            self.assertLess(contrast(exported, within_manual_mask), 40)
            self.assertLess(contrast(protected, within_game), 40)
            self.assertLess(contrast(exported, within_game), 40)

    def test_tight_edit_uses_same_cuts_for_preview_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'pauses.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=20',
                    '-f', 'lavfi', '-i', 'sine=frequency=480:sample_rate=48000',
                    '-vf', "drawbox=color=black:t=fill:enable='between(t,3,9)',"
                           "drawbox=x=3:y=3:w=8:h=8:color=white:t=fill:enable='between(t,3,9)*gt(mod(t,0.4),0.2)'",
                    '-af', "volume=0.25:enable='between(t,3,9)'", '-t', '12', '-c:v', 'libx264', '-c:a', 'aac', source)
            original = hashlib.sha256(source.read_bytes()).digest()
            job = pipeline.prepare_job(settings, source, options())
            clip = pipeline.review(job, None, 1, 11, 'Есть пауза', 'approved', edit_mode='tight')
            write_json(job.transcript_dir / 'transcript.json', {'words': [
                {'start': 1.25, 'end': 2.5, 'text': 'До'}, {'start': 9.5, 'end': 10.75, 'text': 'После'}]})
            stop, notify = Event(), Mock()
            full = pipeline.preview(settings, job, 0, 10, 'wide', 'fit', True, 'cpu', stop,
                                    candidate_id=clip['id'], edit_mode='full')
            with patch('streamclip.pacing.scan_pauses', wraps=scan_pauses) as scan:
                tight = pipeline.preview(settings, job, 0, 10, 'wide', 'fit', True, 'cpu', stop,
                                         candidate_id=clip['id'], on_edit=notify)
                exported, = pipeline.export(settings, job, 'wide', 'fit', True, 'cpu', stop, Mock())
                scan.assert_called_once_with(job, 1, 11, stop)
            count, before, after = notify.call_args.args
            self.assertEqual((1, 10), (count, before))
            self.assertAlmostEqual(10, probe(full).duration, delta=.1)
            self.assertGreater(before - after, 4)
            for path in (tight, exported):
                metadata = probe(path)
                self.assertAlmostEqual(after, metadata.duration, delta=.1)
                self.assertTrue(metadata.audio)
                command('ffmpeg', '-v', 'error', '-xerror', '-i', path, '-f', 'null', '-')
            self.assertEqual(original, hashlib.sha256(source.read_bytes()).digest())

    def test_webcam_shorts_exports_a_camera_panel_and_falls_back_without_camera(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root)
            source = root / 'webcam-demo.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=640x360:rate=24',
                    '-vf', 'drawbox=0:70:128:144:red:t=fill', '-t', '2', '-c:v', 'libx264', source)
            job = pipeline.prepare_job(settings, source, options(visual_analysis=True))
            pipeline.review(job, None, 0, .75, 'Есть камера', 'approved')
            pipeline.review(job, None, 1, 1.75, 'Нет камеры', 'approved')
            report = Mock()
            with patch('streamclip.pipeline.locate_webcam', side_effect=[[0, 193, 200, 595], None]):
                exports = pipeline.export(settings, job, 'shorts', 'webcam', False, 'cpu', Event(), report)
            self.assertIn('веб-камера не найдена', report.call_args.args[1])
            self.assertEqual([(1080, 1920)] * 2, [probe(output).dimensions for output in exports])
            from PIL import Image
            frame = root / 'camera-frame.png'
            command('ffmpeg', '-v', 'error', '-i', exports[0], '-frames:v', '1', frame)
            with Image.open(frame) as pixels:
                self.assertGreater(pixels.getpixel((540, 350))[0], 200)
                self.assertGreater(pixels.getpixel((540, 760))[0], 200)
                self.assertGreater(pixels.getpixel((540, 774))[2], 200)
                self.assertGreater(pixels.getpixel((540, 1440))[2], 200)

    def test_shorts_layouts_keep_an_overview_and_save_focus_per_clip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root)
            source = root / 'panorama.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=640x360:rate=24',
                    '-vf', 'drawbox=0:0:120:360:red:t=fill,drawbox=520:0:120:360:lime:t=fill',
                    '-t', '2', '-c:v', 'libx264', source)
            job = pipeline.prepare_job(settings, source, options(visual_analysis=True))
            first = pipeline.review(job, None, 0, .75, 'Левый', 'approved', focus=0)
            second = pipeline.review(job, None, 1, 1.75, 'Правый', 'approved', focus=100)
            self.assertEqual([0, 100], [row['focus'] for row in job.candidates()])
            stop = Event()
            a = pipeline.preview(settings, job, 0, .75, 'shorts', 'focus', False, 'cpu', stop,
                                 candidate_id=first['id'])
            b = pipeline.preview(settings, job, 0, .75, 'shorts', 'focus', False, 'cpu', stop,
                                 candidate_id=first['id'], focus=100)
            self.assertNotEqual(a, b)
            blurred = pipeline.preview(settings, job, 0, .75, 'shorts', 'blur', False, 'cpu', stop,
                                       candidate_id=second['id'])
            self.assertEqual((360, 640), probe(blurred).dimensions)
            exports = pipeline.export(settings, job, 'shorts', 'focus', False, 'cpu', stop, Mock())
            from PIL import Image
            for index, video in enumerate(exports):
                self.assertEqual((1080, 1920), probe(video).dimensions)
                frame = root / f'frame-{index}.png'
                command('ffmpeg', '-v', 'error', '-i', video, '-frames:v', '1', frame)
                with Image.open(frame) as pixels:
                    self.assertGreater(pixels.getpixel((80, 1440))[0], 200)
                    self.assertGreater(pixels.getpixel((1000, 1440))[1], 200)
                    region = (100, 500) if index == 0 else (980, 500)
                    self.assertGreater(pixels.getpixel(region)[index], 200)

    def test_adds_subtitles_to_a_standalone_mov_and_reuses_transcription(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root, encoder='cpu')
            source = root / 'монтаж.mov'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x180:rate=25',
                    '-f', 'lavfi', '-i', 'sine=frequency=480:sample_rate=48000', '-t', '2',
                    '-c:v', 'libx264', '-c:a', 'aac', source)
            original = hashlib.sha256(source.read_bytes()).digest()
            transcription = {'words': [{'start': .1, 'end': 1.6, 'text': '«Привет!»'}], 'units': [],
                             'units_version': UNITS_VERSION}
            stop, report = Event(), Mock()
            analysis = options()
            asr = pipeline.transcript_id(settings, source_signature(source), analysis)
            stale = key([pipeline.RENDER_VERSION, asr, 'yellow', 'words', settings.font, 'cpu', 140])[:12]
            old_video = settings.exports / 'subtitles' / f'монтаж-subtitles-{stale}.mp4'
            old_video.parent.mkdir(parents=True)
            old_video.write_bytes(b'cache from the old word subtitle renderer')
            with patch('streamclip.pipeline.transcribe', return_value=transcription) as transcribe_video:
                yellow = pipeline.subtitle_video(settings, source, analysis, 'yellow', 'words', stop, report)
                repeated = pipeline.subtitle_video(settings, source, analysis, 'yellow', 'words', stop, report)
                self.assertNotEqual(yellow, old_video)
                self.assertEqual(yellow, repeated)
                transcribe_video.assert_called_once()
                job = transcribe_video.call_args.args[0]
            write_json(job.transcript_dir / 'transcript.json', transcription)
            with patch('streamclip.transcribe.load_whisper') as whisper:
                white = pipeline.subtitle_video(settings, source, options(), 'box', 'phrases', stop, report,
                                                font='Verdana', size=125)
                whisper.assert_not_called()
            self.assertNotEqual(yellow, white)
            self.assertEqual((320, 180), probe(yellow).dimensions)
            self.assertEqual('25/1', command('ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                            'stream=avg_frame_rate', '-of', 'csv=p=0', yellow).strip())
            self.assertEqual(original, hashlib.sha256(source.read_bytes()).digest())
            self.assertFalse((settings.work / 'jobs').exists())

    def test_silent_video_uses_frames_and_exports_without_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root)
            recording = root / 'без звука.mp4'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24',
                    '-t', '8', '-c:v', 'libx264', recording)
            job = pipeline.prepare_job(settings, recording, options(visual_analysis=True))
            ollama = Mock()
            ollama.model_digest.return_value = 'f' * 64
            ollama.clip_response.return_value = [row(1, 5)]
            clip, = pipeline.continue_job(settings, job, Event(), Mock(), ollama=ollama)
            self.assertEqual('video', clip['origin'])
            self.assertEqual(2, len(ollama.clip_response.call_args.args[2]['images']))
            self.assertFalse(list(job.directory.glob('frames-*')))
            pipeline.review(job, clip['id'], clip['start'], clip['end'], clip['title'], 'approved')
            result, = pipeline.export(settings, job, 'shorts', 'fit', True, 'cpu', Event(), Mock())
            self.assertEqual((), probe(result).audio)
            command('ffmpeg', '-v', 'error', '-xerror', '-i', result, '-f', 'null', '-')

    def test_seek_near_end_of_two_hour_recording(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recording = root / 'two-hours.mkv'
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=size=32x32:rate=1',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=8000:duration=3',
                    '-af', 'adelay=7240000:all=1', '-t', '7250', '-c:v', 'mpeg4', '-c:a', 'aac',
                    '-b:a', '16k', recording)
            self.assertGreater(probe(recording).duration, 7200)
            chunk = root / 'tail.wav'
            extract_audio(recording, chunk, 7240.5, 7242.5, 0)
            with wave.open(str(chunk), 'rb') as audio:
                self.assertEqual(32000, audio.getnframes())
                samples = array('h', audio.readframes(audio.getnframes()))
                self.assertGreater(max(samples), 1000)

    def test_mp4_mkv_shorts_wide_and_compilation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = replace(load_settings(), root=root)
            mp4 = root / 'оригинал.mp4'
            mkv = root / 'стрим.mkv'
            stop = Event()
            command('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=320x240:rate=24',
                    '-f', 'lavfi', '-i', 'sine=frequency=480:sample_rate=48000', '-t', '5',
                    '-c:v', 'libx264', '-c:a', 'aac', mp4)
            command('ffmpeg', '-v', 'error', '-i', mp4, '-map', '0', '-c', 'copy', mkv)
            self.assertGreater(probe(mp4).duration, 4.9)
            self.assertGreater(probe(mkv).duration, 4.9)
            original = hashlib.sha256(mkv.read_bytes()).digest()
            job = pipeline.prepare_job(settings, mkv, options())
            extract_audio(mkv, root / 'chunk.wav', 0.5, 2.5, 0, stop)
            self.assertLess(abs(float(command('ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                               '-of', 'csv=p=0', root / 'chunk.wav').strip()) - 2), .02)
            write_json(job.transcript_dir / 'transcript.json', {'units': [], 'words': [
                {'start': .6, 'end': 1.3, 'text': 'Привет!'},
                {'start': 3.0, 'end': 3.4, 'text': 'Пока!'},
            ]})
            item = pipeline.review(job, None, .5, 2.0, 'Тест Shorts', 'approved')
            pipeline.review(job, None, 2.5, 4.0, 'Второй клип', 'approved')
            pipeline.review(job, None, 0, 1, 'Отклонённый', 'rejected')
            with self.assertRaises(AppError):
                pipeline.review(job, item['id'], 3, 1, 'Неверный', 'approved')
            encoder = 'auto' if detect_encoder() == 'h264_nvenc' else 'cpu'
            report = Mock()
            with patch('streamclip.pipeline.LOG.info') as log:
                vertical = pipeline.export(settings, job, 'shorts', 'fit', True, encoder, stop, report)
                self.assertEqual(encoder == 'auto', any(x.args[-1] == 'h264_nvenc' for x in log.call_args_list))
            horizontal = pipeline.export(settings, job, 'wide', 'crop', True, 'cpu', stop, report)
            compilation, = pipeline.export(settings, job, 'compilation', 'crop', True, 'cpu', stop, report)
            self.assertEqual((2, 2), (len(vertical), len(horizontal)))
            for path, dimensions in [(vertical[0], '1080x1920'), (horizontal[0], '1920x1080'),
                                     (compilation, '1920x1080')]:
                size = command('ffprobe', '-v', 'error', '-select_streams', 'v:0',
                               '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', path).strip()
                self.assertEqual(dimensions, size)
                command('ffmpeg', '-v', 'error', '-xerror', '-i', path, '-f', 'null', '-')
            self.assertAlmostEqual(3, probe(compilation).duration, delta=.15)
            self.assertEqual(original, hashlib.sha256(mkv.read_bytes()).digest())


if __name__ == '__main__':
    unittest.main()
