"""上下文（对话历史）测试。

这个文件守住的是两条最容易写错、且错了就会让接口报错的规则：
    1. system 守则永远不会被压缩删掉
    2. 压缩必须「整组删」—— 绝不能留下找不到主人的孤儿 tool 消息
外加一条：保险丝必须真的能终止循环。
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mini_agent.context import MAX_COMPACT_ROUNDS, Conversation  # noqa: E402
from mini_agent.tokens import TokenEstimator  # noqa: E402


class ConversationTest(unittest.TestCase):
    def _conv(self, budget: int = 20000) -> Conversation:
        # 预算单位是 token。测试里把单价钉死成 1 字符 = 1 token，
        # 这样「多少字符 = 多少 token」，断言写起来直观，也不受校准影响。
        return Conversation("员工守则", budget_tokens=budget,
                            estimator=TokenEstimator(chars_per_token=1.0))

    def _turn(self, conv: Conversation, call_id: str, content: str) -> None:
        """往历史里追加一组「模型说话 + 工具结果」。"""
        conv.add({"role": "assistant", "content": f"说一句 {call_id}",
                  "tool_calls": [{"id": call_id}]})
        conv.add({"role": "tool", "tool_call_id": call_id, "content": content})

    def assertNoOrphanTool(self, messages: list) -> None:
        """断言不存在「前面没有 assistant 的 tool 消息」。

        这种孤儿消息会让 OpenAI 接口直接报错：
        相当于你告诉模型"这是 call_3 的结果"，可历史里根本没有发出 call_3 的那条。
        """
        seen_assistant = False
        for m in messages:
            role = m.get("role")
            if role == "assistant":
                seen_assistant = True
            elif role == "tool" and not seen_assistant:
                self.fail(f"出现孤儿 tool 消息：{m}")

    def test_system_prompt_survives_compaction(self):
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "结果 A")
        conv.compact()
        self.assertEqual(conv.all()[0]["role"], "system")
        self.assertEqual(conv.all()[0]["content"], "员工守则")

    def test_compact_removes_whole_group(self):
        conv = self._conv()
        conv.add({"role": "user", "content": "原始任务"})
        self._turn(conv, "a", "结果 A")
        self._turn(conv, "b", "结果 B")

        self.assertTrue(conv.compact())

        self.assertNoOrphanTool(conv.messages)
        remaining = [str(m.get("content")) for m in conv.messages]
        self.assertNotIn("结果 A", remaining)   # 第一组整组消失
        self.assertIn("结果 B", remaining)      # 第二组还在

    def test_task_is_remembered_after_compaction(self):
        """最初那条 user 任务消息本身会被删掉，所以必须重新插回去。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "帮我修好 hello.py"})
        self._turn(conv, "a", "结果 A")

        conv.compact()

        joined = " ".join(str(m.get("content")) for m in conv.messages)
        self.assertIn("帮我修好 hello.py", joined)

    def test_compact_returns_false_without_assistant(self):
        conv = self._conv()
        conv.add({"role": "user", "content": "还没开始"})
        self.assertFalse(conv.compact())

    def test_compaction_shrinks_history(self):
        """每压一轮必须净减少，否则主循环里的 while 永远出不来（第一版踩过）。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        for i in range(6):
            self._turn(conv, f"c{i}", "x" * 500)

        before = conv.size()
        conv.compact()
        self.assertLess(conv.size(), before)

    def test_ensure_fits_stops_at_fuse(self):
        """保险丝：哪怕压缩逻辑被改坏，也只是放弃压缩而不是卡死。"""
        conv = self._conv(budget=1)
        conv.add({"role": "user", "content": "x"})
        for i in range(300):
            self._turn(conv, f"c{i}", "y" * 200)

        rounds = conv.ensure_fits()
        self.assertLessEqual(rounds, MAX_COMPACT_ROUNDS)
        self.assertEqual(conv.compactions, rounds)


class GradedCompactionTest(unittest.TestCase):
    """分级压缩：先无损截断，再摘要保事实，最后才整组丢弃。

    这个顺序的意义，可以对照着「只有第三级」的旧版本看：
    旧版本一超预算就把最早一组整个删掉，模型随即忘记自己做过什么，
    于是重复读同一个文件、重跑同一条命令 —— 步数变多、token 更贵。
    """

    def _conv(self, budget: int = 20000) -> Conversation:
        return Conversation("员工守则", budget_tokens=budget,
                            estimator=TokenEstimator(chars_per_token=1.0))

    def _turn(self, conv, call_id, content, name="read_file", args='{"path": "a.py"}',
              intent="这一步我先看看"):
        conv.add({"role": "assistant", "content": intent,
                  "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": args}}]})
        conv.add({"role": "tool", "tool_call_id": call_id, "content": content})

    # ---------- 第一级：截断 ----------

    def test_truncate_keeps_head_and_tail(self):
        """报错原因在开头、结论在结尾，两头都要留住。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "BOOM 原因" + "x" * 5000 + "最后一句结论")

        self.assertEqual(conv.truncate_long_outputs(), 1)
        text = conv.messages[-1]["content"]
        self.assertIn("BOOM 原因", text)          # 开头的原因还在
        self.assertIn("最后一句结论", text)        # 结尾的结论还在
        self.assertIn("省略", text)                # 并且明确告知中间被砍了

    def test_truncate_is_idempotent(self):
        """砍过一次就不该再砍 —— 否则会退化成「只剩省略号」。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "y" * 9000)

        self.assertEqual(conv.truncate_long_outputs(), 1)
        after_first = len(conv.messages[-1]["content"])
        self.assertEqual(conv.truncate_long_outputs(), 0)
        self.assertEqual(len(conv.messages[-1]["content"]), after_first)

    def test_truncate_leaves_short_output_alone(self):
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "短短的结果")
        self.assertEqual(conv.truncate_long_outputs(), 0)

    # ---------- 第二级：摘要 ----------

    def test_summary_keeps_tool_facts(self):
        """摘要必须写出「调了什么、参数是什么、成没成」。

        只写「读过某个文件」是不够的 —— 模型连该读哪个都不知道，等于白记。
        """
        conv = self._conv()
        conv.add({"role": "user", "content": "修好 hello.py"})
        self._turn(conv, "a", "x" * 500, name="run_command",
                   args='{"command": "python -m unittest test_hello"}')

        self.assertTrue(conv.summarize_oldest_group())
        text = " ".join(str(m.get("content")) for m in conv.messages)

        self.assertIn("run_command", text)
        self.assertIn("python -m unittest test_hello", text)
        self.assertIn("500 字符", text)          # 规模
        self.assertIn("成功", text)               # 成败

    def test_summary_marks_failure(self):
        """失败的那一步必须被标成失败，否则模型会以为它已经做成了。

        注意这里的输出要够长：太短的组会被 `summarize_oldest_group` 主动放弃
        （压出来比原文还长，不如直接丢），那是另一条测试在守的事。
        """
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "错误：没有这个文件\n" + "stack..." * 100)

        self.assertTrue(conv.summarize_oldest_group())
        text = " ".join(str(m.get("content")) for m in conv.messages)
        self.assertIn("失败", text)

    def test_summary_does_not_repeat_itself(self):
        """压过的一组不能反复被压（摘要是 user 角色，查找 assistant 会跳过它）。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "x" * 500)
        self._turn(conv, "b", "y" * 500)

        self.assertTrue(conv.summarize_oldest_group())
        first = conv.messages[1]["content"]
        self.assertTrue(conv.summarize_oldest_group())

        self.assertEqual(conv.messages[1]["content"], first)   # 第一条摘要没被动
        self.assertIn("第 2 步", conv.messages[2]["content"])    # 压的是下一组

    def test_summary_refuses_when_it_would_grow(self):
        """压出来比原文还长就不压 —— 宁可交给第三级丢掉，也不能越压越大。"""
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        conv.add({"role": "assistant", "content": "",
                  "tool_calls": [{"id": "a", "function": {"name": "read_file", "arguments": "{}"}}]})
        conv.add({"role": "tool", "tool_call_id": "a", "content": "ok"})

        self.assertFalse(conv.summarize_oldest_group())

    def test_summary_leaves_no_orphan_tool(self):
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "x" * 500)
        conv.summarize_oldest_group()

        seen = False
        for m in conv.messages:
            if m.get("role") == "assistant":
                seen = True
            elif m.get("role") == "tool" and not seen:
                self.fail(f"摘要后出现了孤儿 tool 消息：{m}")

    # ---------- 顺序与配合 ----------

    def test_ensure_fits_truncates_before_dropping(self):
        """超预算但只是输出太长时，应该靠无损截断解决，而不是丢掉整组。"""
        conv = self._conv(budget=3000)
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "z" * 9000)

        conv.ensure_fits()

        self.assertGreater(conv.truncations, 0)     # 用了无损那一级
        self.assertEqual(conv.compactions, 0)       # 一条消息都没丢

    def test_compaction_preserves_earlier_summaries(self):
        """第三级删整组时，不能把前面辛苦压出来的摘要一起删掉。

        （早期版本是从头删 `del messages[:end]`，摘要会被连坐。）
        """
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        self._turn(conv, "a", "x" * 500)
        self._turn(conv, "b", "y" * 500)

        conv.summarize_oldest_group()
        summary = conv.messages[1]["content"]

        conv.compact()   # 再把下一组整组删掉

        texts = [str(m.get("content")) for m in conv.messages]
        self.assertIn(summary, texts)   # 之前的摘要还在

    def test_repeated_compaction_does_not_stack_hints(self):
        """连续丢几组之后，开头不能堆一叠一模一样的「已压缩」提示。

        这些提示每条几十字符，堆起来既占预算又挤掉真正的摘要。
        实测旧写法能堆到十几条，全是同一个句子。
        """
        conv = self._conv()
        conv.add({"role": "user", "content": "任务"})
        for i in range(5):
            self._turn(conv, f"c{i}", "内容" * 100)

        for _ in range(4):
            conv.compact()

        hints = [m for m in conv.messages
                  if str(m.get("content") or "").startswith("[上下文已压缩]")]
        self.assertEqual(len(hints), 1)

    def test_graded_fuse_still_holds(self):
        """加了分级之后，保险丝依然必须能终止循环。"""
        conv = self._conv(budget=1)
        conv.add({"role": "user", "content": "x"})
        for i in range(300):
            self._turn(conv, f"c{i}", "y" * 200)

        rounds = conv.ensure_fits()
        self.assertLessEqual(rounds, MAX_COMPACT_ROUNDS)


if __name__ == "__main__":
    unittest.main()
