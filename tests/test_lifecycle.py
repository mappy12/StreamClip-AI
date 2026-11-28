from threading import Event, Thread
import unittest
from unittest.mock import patch

from streamclip.settings import AppError
from streamclip.ui import ActiveWork, BrowserSessions, TAB_CLOSE_DELAY, format_edit_time, next_pending, parse_edit_time


class BrowserSessionsTests(unittest.TestCase):
    def test_waits_for_last_tab_and_allows_reload(self):
        sessions = BrowserSessions()
        with patch('streamclip.ui.monotonic', return_value=100) as clock:
            sessions.closed('untracked')
            self.assertFalse(sessions.should_exit())
            sessions.opened('first')
            sessions.opened('second')
            sessions.closed('first')
            clock.return_value += TAB_CLOSE_DELAY + 1
            self.assertFalse(sessions.should_exit())

            sessions.closed('second')
            clock.return_value += TAB_CLOSE_DELAY - 1
            self.assertFalse(sessions.should_exit())
            sessions.opened('reloaded')
            clock.return_value += 2
            self.assertFalse(sessions.should_exit())

            sessions.closed('reloaded')
            clock.return_value += TAB_CLOSE_DELAY
            self.assertTrue(sessions.should_exit())

    def test_shutdown_waits_until_current_operation_releases_resources(self):
        work = ActiveWork()
        ended = Event()

        def close():
            work.shutdown()
            ended.set()

        with work.begin() as stop:
            closing = Thread(target=close, daemon=True)
            closing.start()
            self.assertTrue(stop.wait(2))
            self.assertFalse(ended.is_set())
        self.assertTrue(ended.wait(2))
        closing.join(2)
        with self.assertRaises(AppError), work.begin():
            pass


class EditTimeTests(unittest.TestCase):
    def test_next_pending_skips_reviewed_and_wraps(self):
        rows = [{'id': 'a', 'status': 'pending'}, {'id': 'b', 'status': 'approved'},
                {'id': 'c', 'status': 'rejected'}, {'id': 'd', 'status': 'pending'}]
        self.assertEqual('a', next_pending(rows, None))
        self.assertEqual('d', next_pending(rows, 'a'))
        self.assertEqual('a', next_pending(rows, 'd'))
        self.assertIsNone(next_pending(rows[1:3], 'b'))

    def test_formats_and_parses_clip_times_to_milliseconds(self):
        for seconds, label in [(0, '00:00'), (71.21, '01:11,21'), (-3.005, '-00:03,005'), (5730, '95:30')]:
            with self.subTest(label=label):
                self.assertEqual(label, format_edit_time(seconds))
                self.assertEqual(seconds, parse_edit_time(label))
        self.assertEqual('01:00', format_edit_time(59.9998))
        self.assertEqual(-0.25, parse_edit_time(' −00:00.25 '))

    def test_rejects_invalid_minutes_and_seconds(self):
        for value in ('', '25', '01:60', '1:01:23', '00:00,0001'):
            with self.subTest(value=value), self.assertRaises(AppError):
                parse_edit_time(value)
