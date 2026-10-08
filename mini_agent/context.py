"""上下文（对话历史）管理。

题目明确点名「对话历史与上下文管理」必须自己写，指的就是这个文件。

问题从哪来？
    每一轮我们都会把「全部历史」交给模型。工具返回的结果往往很大
    （一次测试失败的完整堆栈就有几千字符），跑十几轮之后
    历史就涨到几万字符：更贵、更慢，超过上限还会直接请求失败。

最简单的办法是「超过预算就扔掉最早的几条」——但这里有个致命细节：
    一条 assistant 消息如果带了 tool_calls，后面必然跟着若干条 tool 消息，
    它们是一组。如果只删 assistant 而留下 tool 消息，接口会直接报错
    （相当于你对模型说"这是 call_3 的结果"，但历史里根本没有 call_3）。
    所以必须**整组整组地删**，而且切口要落在 assistant 消息之前。
"""

from __future__ import annotations

import json

from .config import (
    LONG_OUTPUT_CHARS,
    MAX_CONTEXT_TOKENS,
    TRUNCATE_HEAD_CHARS,
    TRUNCATE_TAIL_CHARS,
)
from .tokens import TokenEstimator


MAX_COMPACT_ROUNDS = 50

# 摘要行的开头标记。它同时充当「这条已经压过了，别再压一次」的记号 ——
# 因为摘要存成 user 角色，查找「最早的 assistant」时会自然跳过它，
# 不需要额外的状态字段（额外字段还得担心被接口拒收）。
SUMMARY_MARK = "[摘要]"
COMPACT_MARK = "[上下文已压缩]"


class Conversation:
    """一段对话历史，带「超预算就压缩」的能力。

    预算的单位是 **token** 而不是字符（理由见 config.py 和 tokens.py）。
    """

    def __init__(self, system_prompt: str, budget_tokens: int = MAX_CONTEXT_TOKENS,
                 estimator: TokenEstimator | None = None):
        self.system = {"role": "system", "content": system_prompt}
        self.messages: list = []
        self.budget = budget_tokens
        # 不给就自己建一个。给了的话（比如测试里想钉死单价），全程共用同一个。
        self.estimator = estimator or TokenEstimator()
        self.task: str = ""
        self.compactions = 0      # 有损压缩次数（摘要 + 整组丢弃）
        self.truncations = 0      # 无损截断次数（只砍工具输出的中间部分）
        self._summarized = 0      # 已摘要到第几组，用于编号

    def add(self, message: dict) -> None:
        if message.get("role") == "user" and not self.task:
            self.task = message.get("content", "")
        self.messages.append(message)

    # ------------------------------------------------------------------ #
    # 存取（会话持久化用，见 session.py）
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """导出成可 JSON 序列化的字典。

        注意 **不存 system**：守则属于代码，不属于会话。
        将来改进了 system prompt，旧会话恢复后应该立刻用上新版，
        而不是抱着存盘时那份旧的继续跑。
        """
        return {
            "task": self.task,
            "messages": self.messages,
            "compactions": self.compactions,
            "truncations": self.truncations,
            "summarized": self._summarized,
            "estimator": self.estimator.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict, system_prompt: str,
                  budget_tokens: int = MAX_CONTEXT_TOKENS) -> Conversation:
        """从字典恢复。坏数据一律容忍（退回空会话），加载失败不该让程序崩。"""
        conv = cls(system_prompt, budget_tokens=budget_tokens,
                   estimator=TokenEstimator.from_dict(data.get("estimator")))
        msgs = data.get("messages")
        conv.messages = [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []
        conv.task = str(data.get("task") or "")
        conv.compactions = int(data.get("compactions") or 0)
        conv.truncations = int(data.get("truncations") or 0)
        conv._summarized = int(data.get("summarized") or 0)
        conv.sanitize()
        return conv

    def sanitize(self) -> int:
        """清掉会让接口报错的孤儿 tool 消息，返回清理了几条。

        正常跑出来的历史不会有这种消息（压缩逻辑保证了整组删），
        但会话文件是人能打开编辑的 JSON —— 手改过、或者中途换过版本，
        就可能留下「这是 call_3 的结果」而历史里根本没有 call_3 的情况。
        与其让接口报个看不懂的错，不如加载时就修干净。
        """
        kept = []
        seen_assistant = False
        dropped = 0
        for m in self.messages:
            role = m.get("role")
            if role == "assistant":
                seen_assistant = True
            elif role == "tool" and not seen_assistant:
                dropped += 1
                continue
            kept.append(m)
        self.messages = kept
        return dropped

    def all(self) -> list:
        """交给模型的完整消息列表。"""
        return [self.system] + self.messages

    def size(self) -> int:
        """当前历史占多少字符。只用于展示/对照，判断预算用的是 tokens()。"""
        total = len(self.system["content"])
        for m in self.messages:
            total += len(str(m.get("content") or ""))
        return total

    def tokens(self) -> int:
        """当前历史大概占多少 token —— 压缩判断以它为准。"""
        return self.estimator.estimate(self.size())

    def calibrate(self, real_prompt_tokens: int) -> bool:
        """把模型返回的真实 prompt_tokens 喂回估算器，让它下次估得更准。

        在每次请求之后调用。攒够两次样本才校准得出来，所以第一次返回 False 是正常的。
        """
        return self.estimator.calibrate(self.size(), real_prompt_tokens)

    # ------------------------------------------------------------------ #
    # 三级压缩。顺序很关键：先做无损的，实在不够再做有损的。
    # ------------------------------------------------------------------ #

    def truncate_long_outputs(self) -> int:
        """第一级（近乎无损）：把过长的工具输出砍成「头 + 尾」。返回截断了几条。

        为什么保留头尾各一段，而不是只留开头？
            报错堆栈的**原因**在最前面，而**结论**（哪几个用例失败、退出码多少）
            往往在最后面。只留开头会丢结论，只留结尾会丢原因。

        为什么这一级算「无损」：
            被砍掉的中间部分是已经看过、且能通过同一条命令重新拿到的原始数据；
            而下面两级丢掉的是「做过什么」这个事实，丢了就再也拼不回来。

        幂等性（很重要）：截断之后总长会降到阈值以下，所以再调用一次不会重复砍，
        不会出现「越砍越短直到只剩省略号」的退化。
        """
        n = 0
        for m in self.messages:
            if m.get("role") != "tool":
                continue
            text = str(m.get("content") or "")
            if len(text) <= LONG_OUTPUT_CHARS:
                continue
            head = text[:TRUNCATE_HEAD_CHARS]
            tail = text[-TRUNCATE_TAIL_CHARS:] if TRUNCATE_TAIL_CHARS else ""
            omitted = len(text) - len(head) - len(tail)
            m["content"] = (
                f"{head}\n\n"
                f"…（此处省略 {omitted} 字符，原文共 {len(text)} 字符。"
                f"需要看完整内容请重新调用该工具）\n\n"
                f"{tail}"
            )
            n += 1
        return n

    def summarize_oldest_group(self) -> bool:
        """第二级（有损但保事实）：把最早的一组压成一行「谁调用了什么、结果如何」。

        和 compact()（第三级）的区别：
            第三级是**整组消失**，模型只知道「被删了 N 条」；
            这一级留下的是一条结构化轨迹 —— 它知道自己读过哪个文件、
            跑过什么命令、那一步是成功还是失败。这样它就不会因为"忘了做过什么"
            而重复劳动，也不会误以为某件事没发生过。

        返回 False 的两种情况：
            1. 没有 assistant 消息可压（还没开始，或全压完了）
            2. 压出来的摘要比原文还长 —— 那就说明这组本来就不值得压，
               交给第三级直接丢掉更划算（宁可丢，也不能越压越大）
        """
        start = next(
            (i for i, m in enumerate(self.messages) if m.get("role") == "assistant"),
            None,
        )
        if start is None:
            return False

        end = start + 1
        while end < len(self.messages) and self.messages[end].get("role") == "tool":
            end += 1

        group = self.messages[start:end]
        self._summarized += 1
        summary = self._describe_group(group, self._summarized)

        old_chars = sum(len(str(m.get("content") or "")) for m in group)
        if len(summary) >= old_chars:
            self._summarized -= 1  # 没真压，编号别白白吃掉
            return False

        self.messages[start:end] = [{"role": "user", "content": summary}]
        return True

    def _describe_group(self, group: list, order: int) -> str:
        """把一组消息写成一行摘要。

        设计原则：**只记录事实，不记录内容。**
        「读过 calc.py，1234 字符，成功」—— 日后模型想起来还得读，就知道再读一次；
        但如果只写「读过某个文件」，它连该读哪个都不知道，等于白记。
        """
        head = group[0] if group else {}

        # 模型这一步的意图：取它说的第一句非空话（原文可能很长，只留 60 字符）
        intent = ""
        for line in str(head.get("content") or "").splitlines():
            if line.strip():
                intent = line.strip()[:60]
                break

        calls = head.get("tool_calls") or []
        results = group[1:]

        parts = []
        for i, call in enumerate(calls):
            name, args = self._call_name_args(call)
            brief = self._brief_args(args)
            res = results[i] if i < len(results) else None
            parts.append(f"{name}({brief}) → {self._result_status(res)}")

        body = "；".join(parts) if parts else "（未调用工具，只是说话）"
        return (
            f"{SUMMARY_MARK} 第 {order} 步「{intent}」：{body}。"
            f"原文已省略，需要细节请重新调用工具。"
        )

    @staticmethod
    def _call_name_args(call) -> tuple:
        """工具调用有两种长相：OpenAI 的 {function:{name,arguments}}，
        以及我们内部简化过的 {name,arguments}。两种都要认得。"""
        if not isinstance(call, dict):
            return "?", ""
        fn = call.get("function") or {}
        name = fn.get("name") or call.get("name") or "?"
        args = fn.get("arguments") or call.get("arguments") or ""
        return name, args

    @staticmethod
    def _brief_args(raw) -> str:
        """把工具参数压成 `path=calc.py, content=def add…` 这种一眼能看懂的形式。

        write_file 的 content 可能有几千字符，不截断的话摘要会比原文还长，
        那就失去压缩的意义了（上面 summarize_oldest_group 会因此放弃这一级）。
        """
        if not raw:
            return ""
        try:
            data = json.loads(raw)
        except Exception:
            return str(raw)[:60]
        if not isinstance(data, dict):
            return str(raw)[:60]
        items = []
        for k, v in data.items():
            s = str(v)
            if len(s) > 40:
                s = s[:40] + "…"
            items.append(f"{k}={s}")
        return ", ".join(items)

    @staticmethod
    def _result_status(res) -> str:
        """结果成败 + 规模。让模型知道这一步是成是败，以及返回有多大。"""
        if not res:
            return "无结果"
        text = str(res.get("content") or "")
        head = text[:200]
        failed = any(w in head for w in ("错误", "出错", "异常", "失败", "Traceback"))
        return f"{'失败' if failed else '成功'}，{len(text)} 字符"

    def compact(self) -> bool:
        """第三级（最狠）：删掉最早的一整组「模型说话 + 它引发的工具结果」。成功返回 True。

        必须整组删，理由见文件开头。这里还有一个容易写错的坑：
        如果每次删完都往头部再插一条「说明话」，而下一次删除又只删到那条说明为止，
        就会出现「删一条、加一条」，大小纹丝不动 → 主循环里 while 直接死循环。
        （我们第一版就踩了这个坑。）
        所以这里的做法是：连同之前的说明话一起删掉，再插入一条新的，
        保证每一轮都净减少至少一整组内容。
        """
        start = next(
            (i for i, m in enumerate(self.messages) if m.get("role") == "assistant"),
            None,
        )
        if start is None:  # 还没有任何 assistant，无从下手
            return False

        # 这组消息包括 assistant 本身，以及紧跟其后的所有 tool 结果
        end = start + 1
        while end < len(self.messages) and self.messages[end].get("role") == "tool":
            end += 1

        # 只删这一组，不碰它前面的东西。
        # 早期版本是 `del self.messages[:end]`（从头删），那会把第二级辛苦压出来的
        # 摘要行一起删掉 —— 越压越亏。改成只删目标组，前面的轨迹就能一直留着。

        # 但有个例外：如果紧挨着的前一条**也是**压缩提示，就把它一起替换掉，
        # 而不是再追加一条。否则连续丢几组之后，历史开头会堆一叠一模一样的
        # 「[上下文已压缩]…」，白白占预算，还挤掉真正有用的摘要（实测堆到过十几条）。
        replace_from = start
        prev = self.messages[start - 1] if start > 0 else None
        if prev is not None and str(prev.get("content") or "").startswith(COMPACT_MARK):
            replace_from = start - 1

        dropped_n = end - replace_from
        self.messages[replace_from:end] = [{
            "role": "user",
            "content": (
                f"{COMPACT_MARK} 为控制长度，已移除较早的 {dropped_n} 条记录。"
                f"你最初的任务是：{self.task}。"
                f"缺少信息请用工具重新查看，然后继续。"
            ),
        }]
        return True

    # ------------------------------------------------------------------ #
    # 存取：把整段对话存成 JSON，下次能接着聊
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """序列化。存的是「恢复一次对话所需的全部状态」。

        容易漏掉的两样：
        - estimator：校准过的单价很值钱（省得下次重新校准两轮才准）
        - compactions / truncations：统计数字，跨会话累计才对得上
        """
        return {
            "version": 1,
            "system": self.system.get("content", ""),
            "task": self.task,
            "budget": self.budget,
            "messages": self.messages,
            "compactions": self.compactions,
            "truncations": self.truncations,
            "_summarized": self._summarized,
            "estimator": self.estimator.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict | None):
        """反序列化。

        这里是**防御性**写法：会话文件是用户能随手改的东西，而且可能是旧版本写的。
        字段缺失、类型不对、messages 不是列表 —— 一律退回「当作全新会话」，
        绝不让「读档失败」变成「程序崩溃」。
        """
        if not isinstance(data, dict):
            return None
        messages = data.get("messages")
        if not isinstance(messages, list):
            return None

        conv = cls(
            str(data.get("system") or ""),
            budget_tokens=int(data.get("budget") or MAX_CONTEXT_TOKENS),
            estimator=TokenEstimator.from_dict(data.get("estimator")),
        )
        # 逐条校验：一条坏消息不该让整段历史报废
        for m in messages:
            if isinstance(m, dict) and m.get("role"):
                conv.messages.append(m)
        conv.task = str(data.get("task") or "")
        conv.compactions = int(data.get("compactions") or 0)
        conv.truncations = int(data.get("truncations") or 0)
        conv._summarized = int(data.get("_summarized") or 0)
        return conv

    def ensure_fits(self) -> int:
        """反复压缩直到装得下。返回一共压了几轮。

        顺序是**先无损、后有损**：
            1. truncate_long_outputs —— 只砍超长输出的中间部分，几乎不丢信息
            2. summarize_oldest_group —— 压成一行轨迹，丢内容但保事实
            3. compact              —— 整组丢弃，连事实一起丢

        为什么要分级？一刀切地丢，模型会「忘记自己做过什么」，
        于是重复读同一个文件、重跑同一条命令 —— 步数变多、token 更贵，
        还可能因为"我以为没做过"而给出错误结论。

        保险丝照旧：最多 MAX_COMPACT_ROUNDS 轮。哪怕将来某一级被人改坏、
        每轮不再变小，也只是放弃压缩而不是卡死整个程序。
        注意这里判的是 tokens() 而不是 size()：预算单位是 token。
        """
        rounds = 0
        while self.tokens() > self.budget and rounds < MAX_COMPACT_ROUNDS:
            n = self.truncate_long_outputs()
            if n:
                self.truncations += n
                rounds += 1
                continue
            if self.summarize_oldest_group():
                self.compactions += 1
                rounds += 1
                continue
            if self.compact():
                self.compactions += 1
                rounds += 1
                continue
            break  # 三级都无从下手，再循环也不会变小
        return rounds
