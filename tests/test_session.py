"""会话存档测试。

守住三条：
    1. 存进去的东西能原样读回来（包括容易被漏掉的估算器单价）
    2. 存档坏了/名字有毒时，程序要「退化」而不是「崩溃」
    3. 写档不能写坏（原子替换）
"""

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mini_agent.session as session  # noqa: E402
from mini_agent.context import Conversation  # noqa: E402
from mini_agent.tokens import TokenEstimator  # noqa: E402


class SafeNameTest(unittest.TestCase):
    def test_path_traversal_is_neutralized(self):
        """`../../.env` 这种名字绝不能被当成路径写出去。"""
        for bad in ("../../.env", "..\\..\\secret", "/etc/passwd", "a/b"):
            name = session.safe_name(bad)
            self.assertNotIn("/", name)
            self.assertNotIn("\\", name)
            self.assertNotIn("..", name)

    def test_chinese_name_is_kept(self):
        self.assertEqual(session.safe_name("修bug"), "修bug")

    def test_empty_falls_back(self):
        self.assertEqual(session.safe_name(""), "default")
        self.assertEqual(session.safe_name("..."), "default")


class RoundTripTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = session.SESSIONS_DIR
        session.SESSIONS_DIR = self._tmp.name

    def tearDown(self):
        session.SESSIONS_DIR = self._old
        self._tmp.cleanup()

    def _conv(self) -> Conversation:
        conv = Conversation("守则", budget_tokens=1234,
                            estimator=TokenEstimator(chars_per_token=3.0))
        conv.add({"role": "user", "content": "帮我修好 hello.py"})
        conv.add({"role": "assistant", "content": "我先看看",
                  "tool_calls": [{"id": "c1", "function": {"name": "read_file",
                                                           "arguments": '{"path":"hello.py"}'}}]})
        conv.add({"role": "tool", "tool_call_id": "c1", "content": "def add(): ..."})
        return conv

    def test_messages_survive(self):
        conv = self._conv()
        session.save(conv, "s1")

        back = session.load("s1")
        self.assertIsNotNone(back)
        self.assertEqual(len(back.messages), 3)
        self.assertEqual(back.messages[-1]["content"], "def add(): ...")
        # 工具调用的结构必须完整保留，否则恢复后模型会看到「没有主人的 tool 结果」
        self.assertEqual(
            back.messages[1]["tool_calls"][0]["function"]["name"], "read_file")

    def test_task_and_budget_survive(self):
        conv = self._conv()
        session.save(conv, "s1")
        back = session.load("s1")

        self.assertEqual(back.task, "帮我修好 hello.py")
        self.assertEqual(back.budget, 1234)
        self.assertEqual(back.system["content"], "守则")

    def test_estimator_survives(self):
        """校准过的单价很值钱：丢了它，下次进来又得跑两轮才校准得回来。"""
        conv = self._conv()
        conv.estimator.calibrate(1000, 500)
        conv.estimator.calibrate(9000, 2500)   # 差分足够大，会真的校准
        before = conv.estimator.chars_per_token

        session.save(conv, "s1")
        back = session.load("s1")

        self.assertAlmostEqual(back.estimator.chars_per_token, before, places=5)
        self.assertEqual(back.estimator.calibrations,
                         conv.estimator.calibrations)

    def test_compaction_counters_survive(self):
        conv = self._conv()
        conv.compactions = 3
        conv.truncations = 7
        session.save(conv, "s1")
        back = session.load("s1")
        self.assertEqual((back.compactions, back.truncations), (3, 7))

    def test_load_missing_returns_none(self):
        self.assertIsNone(session.load("从没存过的名字"))

    def test_delete(self):
        session.save(self._conv(), "s1")
        self.assertTrue(session.exists("s1"))
        self.assertTrue(session.delete("s1"))
        self.assertFalse(session.exists("s1"))
        self.assertFalse(session.delete("s1"))   # 再删一次也不报错

    def test_no_tmp_file_left_behind(self):
        """原子写：写完之后目录里只该有正式的 .json，不该残留 .tmp。"""
        session.save(self._conv(), "s1")
        files = os.listdir(self._tmp.name)
        self.assertEqual(files, ["s1.json"])


class BrokenFileTest(unittest.TestCase):
    """存档是用户能随手改的东西 —— 坏了要退化成「新会话」，不能崩。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = session.SESSIONS_DIR
        session.SESSIONS_DIR = self._tmp.name

    def tearDown(self):
        session.SESSIONS_DIR = self._old
        self._tmp.cleanup()

    def _write_raw(self, name: str, text: str) -> None:
        with open(session.path_for(name), "w", encoding="utf-8") as f:
            f.write(text)

    def test_half_written_json(self):
        """模拟写档时被 Ctrl+C 打断留下的半截文件。"""
        self._write_raw("broken", '{"version": 1, "messages": [{"role": "us')
        self.assertIsNone(session.load("broken"))

    def test_not_a_dict(self):
        self._write_raw("weird", "[1, 2, 3]")
        self.assertIsNone(session.load("weird"))

    def test_messages_not_a_list(self):
        self._write_raw("weird", '{"messages": "oops"}')
        self.assertIsNone(session.load("weird"))

    def test_bad_messages_are_skipped(self):
        """个别坏消息不该让整段历史报废 —— 好的那几条要留下来。"""
        self._write_raw("mixed", json.dumps({
            "system": "守则", "task": "任务",
            "messages": [{"role": "user", "content": "好的一条"}, "不是字典", 42],
        }, ensure_ascii=False))
        conv = session.load("mixed")
        self.assertIsNotNone(conv)
        self.assertEqual(len(conv.messages), 1)
        self.assertEqual(conv.messages[0]["content"], "好的一条")

    def test_list_skips_broken_files(self):
        self._write_raw("broken", "{oops")
        conv = Conversation("守则")
        conv.add({"role": "user", "content": "正常任务"})
        session.save(conv, "good")

        rows = session.list_sessions()
        self.assertEqual([r["name"] for r in rows], ["good"])


class ListTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = session.SESSIONS_DIR
        session.SESSIONS_DIR = self._tmp.name

    def tearDown(self):
        session.SESSIONS_DIR = self._old
        self._tmp.cleanup()

    def test_sorted_by_recency(self):
        for name in ("old", "new"):
            conv = Conversation("守则")
            conv.add({"role": "user", "content": f"任务 {name}"})
            session.save(conv, name)
        # 把 old 的修改时间改成更早，确保排序有区分度
        os.utime(session.path_for("old"), (1000000, 1000000))

        rows = session.list_sessions()
        self.assertEqual(rows[0]["name"], "new")
        self.assertEqual(rows[-1]["name"], "old")
        self.assertEqual(rows[0]["messages"], 1)
        self.assertIn("任务 new", rows[0]["task"])

    def test_empty_dir(self):
        self.assertEqual(session.list_sessions(), [])


if __name__ == "__main__":
    unittest.main()
