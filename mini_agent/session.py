"""会话持久化：把整段对话存成 JSON，下次启动能接着聊。

为什么要有这一层？
    agent 的记忆只在内存里，进程一退就全没了。于是「上次我们改到哪了」
    这种最自然的用法根本没法用，只能每次从头再讲一遍背景。

为什么存 JSON 而不是数据库？
    一段对话就是一份几百 KB 的文本，JSON 直接可读、可直接 diff、可直接删。
    引入数据库是为了「查询」和「并发」，这里两样都不需要 —— 多一个依赖不划算。

设计上只有一个真正的难点：**写档不能写坏**。
    直接 open(path,"w") 覆盖写，写到一半进程被 Ctrl+C 打断，
    文件就变成半截 JSON，下次读档失败 —— 这比没存还糟，因为用户以为存住了。
    所以这里用「先写临时文件，写完了再原子替换」（os.replace 在同一分区是原子操作）。
"""

from __future__ import annotations

import json
import os
import re
import time

from .config import SESSIONS_DIR
from .context import Conversation

# 会话名只允许这些字符。中文要放行（用户很可能直接写中文名）。
# 目的是挡掉路径分隔符和 `..`，避免 `../../.env` 这种名字写到别处去。
_UNSAFE = re.compile(r"[^\w\u4e00-\u9fa5-]")
MAX_NAME_LEN = 40


def safe_name(name: str) -> str:
    """把任意输入洗成一个安全的文件名。

    不做「校验并报错」，而是「洗干净继续用」—— 用户随手打的名字不该让程序拒绝工作。
    """
    cleaned = _UNSAFE.sub("_", (name or "").strip())
    cleaned = cleaned.strip("._")       # 挡掉 "."、".." 和隐藏文件
    return cleaned[:MAX_NAME_LEN] or "default"


def ensure_dir() -> str:
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    return SESSIONS_DIR


def path_for(name: str) -> str:
    return os.path.join(SESSIONS_DIR, f"{safe_name(name)}.json")


def save(conv: Conversation, name: str) -> str:
    """存一段对话，返回文件路径。

    原子写：先写 .tmp，再 os.replace。中途被打断最多留下一个 .tmp 垃圾，
    正式文件始终要么是旧版完整内容、要么是新版完整内容，不会是半截。
    """
    ensure_dir()
    path = path_for(name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(conv.to_dict(), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load(name: str):
    """读一段对话。不存在或坏了就返回 None（调用方当作「新会话」处理）。

    这里绝不能抛异常：读档失败顶多是「从头开始聊」，
    而抛异常是「程序直接打不开」，代价差得太远。
    """
    path = path_for(name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):   # ValueError 含 JSONDecodeError
        return None
    return Conversation.from_dict(data)


def exists(name: str) -> bool:
    return os.path.exists(path_for(name))


def delete(name: str) -> bool:
    path = path_for(name)
    if not os.path.exists(path):
        return False
    os.remove(path)
    return True


def list_sessions() -> list:
    """列出所有会话，最近用过的排前面。"""
    if not os.path.isdir(SESSIONS_DIR):
        return []
    out = []
    for fn in os.listdir(SESSIONS_DIR):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(SESSIONS_DIR, fn)
        try:
            mtime = os.path.getmtime(path)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        messages = data.get("messages") if isinstance(data, dict) else None
        out.append({
            "name": fn[:-5],
            "mtime": mtime,
            "when": time.strftime("%m-%d %H:%M", time.localtime(mtime)),
            "messages": len(messages) if isinstance(messages, list) else 0,
            "task": str((data or {}).get("task") or "")[:40],
            "bytes": os.path.getsize(path),
        })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def describe(conv: Conversation | None) -> str:
    """给「恢复成功」提示用的一句话。"""
    if conv is None:
        return "（没有历史）"
    n = len(conv.messages)
    task = conv.task[:24] + ("…" if len(conv.task) > 24 else "")
    return f"{n} 条记录，上次任务：{task or '（空）'}"
