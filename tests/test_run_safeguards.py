import io
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import MagicMock, patch

import main
from scripts import db_shard
from src.ai.summarizer import Summarizer
from src.api.webvpn import PasswordRejectedError, SecondFactorError
from src.data.database import Database


class LoginRetryTests(unittest.TestCase):
    def _attempts(self, error, expected):
        with patch.object(main, "WebVPNSession") as session, \
                patch.object(main.time, "sleep"), redirect_stdout(io.StringIO()):
            session.return_value.login.side_effect = error
            with self.assertRaises(expected):
                main.login_with_retry()
            return session.return_value.login.call_count

    def test_rejected_password_is_tried_only_twice(self):
        self.assertEqual(
            self._attempts(PasswordRejectedError("no"), PasswordRejectedError), 2)

    def test_transient_errors_keep_ten_attempts(self):
        self.assertEqual(self._attempts(ConnectionError("x"), ConnectionError), 10)

    def test_second_factor_error_stops_immediately(self):
        self.assertEqual(
            self._attempts(SecondFactorError("x"), SecondFactorError), 1)


class FailureLimitTests(unittest.TestCase):
    def _enumerate(self, retry_failed):
        db = Database(":memory:")
        self.addCleanup(db.conn.close)
        for sub_id, stage, count in [("bad", "transcribe", 3),
                                     ("twice", "transcribe", 2),
                                     ("llm", "summarize", 5)]:
            db.insert_lecture(sub_id, "1", sub_id, "2026-01-01")
            for _ in range(count):
                db.update_error(sub_id, stage, "x")
        client = MagicMock()
        client.get_course_detail.return_value = {
            "title": "t", "teacher": "t",
            "lectures": [{"sub_id": s, "sub_title": s, "date": "2026-01-01",
                          "has_playback": True}
                         for s in ("bad", "twice", "llm", "new")],
        }
        with patch.object(main.config, "COURSE_IDS", ["1"]), \
                patch.object(main.config, "RETRY_FAILED", retry_failed):
            return [lec["sub_id"] for _, _, lec in
                    main._enumerate_lectures(client, db, MagicMock())]

    def test_daily_run_skips_only_repeated_transcription_failures(self):
        self.assertEqual(self._enumerate(False), ["twice", "llm", "new"])

    def test_single_run_retries_everything(self):
        self.assertEqual(self._enumerate(True), ["bad", "twice", "llm", "new"])


class PasswordChangeTests(unittest.TestCase):
    def test_old_database_is_read_and_rewritten_with_new_password(self):
        def env(**values):
            return patch.dict(os.environ, {"STUID": "1", "UISPSW_OLD": "", **values})

        def quiet():
            return redirect_stdout(io.StringIO())

        with tempfile.TemporaryDirectory() as tmp:
            source, restored = os.path.join(tmp, "a.db"), os.path.join(tmp, "b.db")
            old_dir, new_dir = os.path.join(tmp, "old"), os.path.join(tmp, "new")
            db = Database(source)
            db.upsert_course("1", "Course", "Teacher")
            db.insert_lecture("10", "1", "Lecture", "2026-01-01")
            db.conn.close()

            with env(UISPSW="before"), quiet():
                db_shard._cmd_shard(source, old_dir)
            with env(UISPSW="after"), quiet(), redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    db_shard._cmd_reassemble(old_dir, restored)
            self.assertIn("UISPSW_OLD", err.getvalue())
            with env(UISPSW="after", UISPSW_OLD="before"), quiet():
                db_shard._cmd_reassemble(old_dir, restored)
                db_shard._cmd_shard(restored, new_dir)
            with env(UISPSW="after"), quiet():
                db_shard._cmd_reassemble(new_dir, restored)
            conn = sqlite3.connect(restored)
            self.assertEqual(conn.execute("SELECT sub_id FROM lectures").fetchall(),
                             [("10",)])
            conn.close()


class ModelFallbackTests(unittest.TestCase):
    def test_zhipu_is_first_and_only_it_gets_the_thinking_option(self):
        calls = []

        def create(**kwargs):
            calls.append((kwargs["model"], kwargs["extra_body"]))
            if len(calls) < 3:
                raise RuntimeError("unavailable")
            response = MagicMock(usage=None)
            response.choices[0].message.content = "notes"
            return response

        keys = {"CUSTOM_PROVIDER_1_API_KEY": "x", "DASHSCOPE_API_KEY": "y"}
        with patch.dict(os.environ, keys), redirect_stdout(io.StringIO()), \
                patch("src.ai.summarizer.OpenAI") as client:
            client.return_value.chat.completions.create.side_effect = create
            _, model = Summarizer().summarize("t", "content")

        off = {"thinking": {"type": "disabled"}}
        self.assertEqual(calls[:2], [("glm-5.2", off), ("glm-4.7-flash", off)])
        self.assertIsNone(calls[2][1])
        self.assertTrue(model.startswith("modelscope/"))


if __name__ == "__main__":
    unittest.main()
