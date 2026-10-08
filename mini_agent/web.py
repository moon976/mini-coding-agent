"""网页界面后端 —— 只用 Python 标准库，不引入 Flask / FastAPI。

为什么不装一个 Web 框架？
    这个项目从头到尾刻意保持「零第三方依赖」（除了模型厂商的 HTTP 客户端）。
    网页层只是给同一个 agent 换一种呈现方式，不该为此拖进来一整套框架。
    而且标准库的 http.server 对这种「一个人用的本地工具」完全够用。

整个文件只做三件事：
    1. 把 agent 跑出来的事件，通过 SSE 实时推给浏览器
    2. 接收浏览器的指令（发任务、停止、确认危险命令）
    3. 提供 workspace 的文件树和内容，供界面右侧浏览

这里有一个必须想清楚的对应关系：
    命令行里，危险命令是靠 input() 阻塞等人敲 y；
    网页里没人敲键盘，于是改成 —— agent 线程发一个 confirm 事件后阻塞在队列上，
    等浏览器 POST 回「允许/拒绝」。逻辑没变，只是把「人」从终端换成了按钮。
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .agent import Agent
from .cli import build_client
from .config import TRACES_DIR, WORKSPACE_DIR, ensure_workspace
from .context import Conversation
from .session import delete as session_delete
from .session import list_sessions, load as session_load, safe_name, save as session_save
from .tools import set_confirm_hook
from .trace import TraceRecorder, report_data

WEB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"
)
# 等人点「允许/拒绝」的最长时间。超时按「不执行」处理 ——
# 安全相关的默认值永远选保守的那个，拿不到回答就别动。
CONFIRM_TIMEOUT = 180
IGNORE_DIRS = {"__pycache__", "node_modules", ".git", ".venv", "venv", ".idea"}


class Session:
    """一次服务的共享状态：事件订阅者、确认队列、当前在跑的 agent、当前对话历史。

    history 这个字段是「网页端多轮」的关键：
        它跨任务保留，于是网页上连着发第二个任务时，模型能看到第一个任务的上下文。
    session_name 决定要不要同时落盘：
        None = 只在内存里（关掉浏览器就没了）；有名字 = 每次任务后存进 sessions/，
        下次启动还能读回来。两条路径共用同一段对话，不重复实现。
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.subscribers: list[queue.Queue] = []
        self.confirm_queue: queue.Queue = queue.Queue()
        self.agent: Agent | None = None
        self.busy = False
        self.history: Conversation | None = None
        self.session_name: str | None = None

    # ---- 事件广播 ----

    def subscribe(self) -> queue.Queue:
        """每个 SSE 连接一个自己的队列（刷新页面也能收到完整事件）。"""
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def emit(self, kind: str, **payload) -> None:
        item = dict(payload)
        item["type"] = kind
        item["ts"] = time.time()
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            q.put(item)

    # ---- 危险命令确认 ----

    def ask_confirm(self, command: str, reason: str) -> bool:
        """在 agent 线程里被调用：弹给浏览器，然后阻塞等回答。"""
        self.emit("confirm", command=command, reason=reason)
        try:
            return bool(self.confirm_queue.get(timeout=CONFIRM_TIMEOUT))
        except queue.Empty:
            self.emit("notice", message="等待确认超时，已按「不执行」处理。")
            return False


def _run_task(session: Session, task: str, use_mock: bool, script: str,
              max_steps: int, record_trace: bool = True) -> None:
    """在后台线程里跑一个任务，把全过程变成事件流。

    record_trace=True 时，同一份事件除了推给浏览器，还会同时落盘到 traces/。
    注意这里没有第二套逻辑：主循环只管 emit，我们在转发的同时顺手抄一份 ——
    网页跑出来的任务和命令行跑出来的，进的是同一份统计。
    """
    try:
        client = build_client(use_mock, script, announce=False)
    except RuntimeError as e:
        session.emit("error", message=str(e))
        session.emit("end", ok=False)
        session.busy = False
        return

    mode = f"假模型（剧本 {script}）" if use_mock else f"真实模型 {client.model}"
    session.emit("mode", mode=mode, mock=use_mock)

    recorder = TraceRecorder.new_file(TRACES_DIR, task) if record_trace else None
    if recorder:
        session.emit("notice", message="本次过程会记录到 traces/，可用「统计报告」汇总")

    def on_event(kind: str, payload: dict) -> None:
        session.emit(kind, **payload)
        if recorder is not None:
            recorder.record(kind, payload)

    # history 传进去 = 接着上一轮的记录往下聊（网页多轮）。
    # 一开始是 None，run() 会新建一本，下面 finally 里再回写给 session 留着下次用。
    agent = Agent(
        client,
        max_steps=max_steps,
        verbose=False,
        on_event=on_event,
        history=session.history,
    )
    session.agent = agent
    try:
        agent.run(task)
    except Exception as e:  # 兜底：任何意外都要告诉界面，而不是让线程悄悄死掉
        session.emit("error", message=f"{type(e).__name__}: {e}")
    finally:
        # 回写：哪怕中途出错，已经聊过的部分也要留住
        session.history = agent.history
        if session.session_name:
            hist = agent.history
            try:
                session_save(hist, session.session_name)
                session.emit("session", name=session.session_name, saved=True,
                             messages=len(hist.messages) if hist else 0)
            except OSError as e:  # 存档失败不该影响正在跑的任务
                session.emit("session", name=session.session_name, saved=False,
                             messages=len(hist.messages) if hist else 0, message=str(e))
        if recorder is not None:
            recorder.close()
            session.emit("trace", path=os.path.basename(recorder.path))
        session.agent = None
        session.busy = False
        session.emit("end", ok=True)


# ------------------------------------------------------------------ 文件浏览


def _file_tree(max_depth: int = 3) -> dict:
    """列出 workspace 的文件树，供界面侧栏显示。"""
    base = os.path.abspath(WORKSPACE_DIR)

    def walk(abs_dir: str, depth: int) -> list:
        if depth > max_depth:
            return []
        items = []
        try:
            entries = sorted(os.listdir(abs_dir))
        except OSError:
            return []
        for name in entries:
            if name.startswith(".") or name in IGNORE_DIRS:
                continue
            full = os.path.join(abs_dir, name)
            rel = os.path.relpath(full, base).replace("\\", "/")
            if os.path.isdir(full):
                items.append({
                    "name": name, "path": rel, "type": "dir",
                    "children": walk(full, depth + 1),
                })
            else:
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                items.append({"name": name, "path": rel, "type": "file", "size": size})
        return items

    return {"name": "workspace", "path": ".", "type": "dir", "children": walk(base, 1)}


# ------------------------------------------------------------------ HTTP


class Handler(BaseHTTPRequestHandler):
    session: Session = None  # 由 serve() 注入

    def log_message(self, fmt, *args):  # 静音：默认会把每条请求打到终端，很吵
        pass

    # ---- 工具方法 ----

    def _send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, rel_path: str) -> None:
        # 只服务 web/ 目录里的文件，且把 ../ 挡在外面。
        #
        # 判据必须带 os.sep，不能只写 startswith(WEB_DIR)：
        # 只判前缀的话，/../web-backup/x.txt 会解析成 .../coding-agent/web-backup/x.txt，
        # 它同样「以 web 开头」，于是被误放行 —— 任何名字以 web 开头的兄弟目录都能被读到。
        # 这里跟 tools.py 的 _safe_path 保持同一套判据（审计时发现的写法不一致）。
        safe = os.path.normpath(os.path.join(WEB_DIR, rel_path.lstrip("/")))
        if not (safe == WEB_DIR or safe.startswith(WEB_DIR + os.sep)):
            self.send_error(404)
            return
        if not os.path.isfile(safe):
            self.send_error(404)
            return
        ext = os.path.splitext(safe)[1].lower()
        ctype = {".html": "text/html; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8"}.get(ext, "application/octet-stream")
        with open(safe, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    # ---- GET ----

    def do_GET(self):
        url = urlparse(self.path)
        path, qs = url.path, parse_qs(url.query)

        if path in ("/", "/index.html"):
            self._send_file("index.html")
        elif path in ("/style.css", "/app.js"):
            self._send_file(path.lstrip("/"))
        elif path == "/api/events":
            self._stream_events()
        elif path == "/api/files":
            self._send_json(_file_tree())
        elif path == "/api/file":
            self._send_file_content((qs.get("path") or [""])[0])
        elif path == "/api/report":
            # 结构化统计（跟命令行 --report 同一份聚合结果，口径不会打架）
            self._send_json(report_data(TRACES_DIR))
        elif path == "/api/sessions":
            self._send_json({
                "current": self.session.session_name,
                "messages": len(self.session.history.messages)
                            if self.session.history else 0,
                "sessions": list_sessions(),
            })
        else:
            self.send_error(404)

    def _send_file_content(self, rel: str) -> None:
        if not rel:
            self._send_json({"error": "缺少 path 参数"}, 400)
            return
        base = os.path.abspath(WORKSPACE_DIR)
        target = os.path.abspath(os.path.join(base, rel))
        if not (target == base or target.startswith(base + os.sep)):
            self._send_json({"error": "路径越界"}, 400)
            return
        if not os.path.isfile(target):
            self._send_json({"error": "文件不存在"}, 404)
            return
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                self._send_json({"path": rel, "content": f.read()})
        except OSError as e:
            self._send_json({"error": str(e)}, 500)

    def _stream_events(self) -> None:
        """SSE：把 session 里的事件一条条推给浏览器。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")  # 防止中间层缓冲导致不实时
        self.end_headers()

        q = self.session.subscribe()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    item = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")  # 心跳，防止连接被判定为闲置
                    self.wfile.flush()
                    continue
                data = json.dumps(item, ensure_ascii=False)
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass  # 浏览器关掉了页面，正常
        finally:
            self.session.unsubscribe(q)

    # ---- POST ----

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_body()

        if path == "/api/task":
            self._post_task(body)
        elif path == "/api/session":
            self._post_session(body)
        elif path == "/api/confirm":
            self.session.confirm_queue.put(bool(body.get("allow")))
            self._send_json({"ok": True})
        elif path == "/api/stop":
            if self.session.agent:
                self.session.agent.request_stop()
            self._send_json({"ok": True})
        else:
            self.send_error(404)

    def _post_session(self, body: dict) -> None:
        """切换 / 新建 / 删除会话存档。

        跑任务途中不允许切换：history 正被 agent 线程用着，
        这时候换掉会出现「两个线程写同一本记录」，上下文就串味了。
        """
        s = self.session
        if s.busy:
            self._send_json({"error": "agent 正在忙，等它跑完再切换会话"}, 409)
            return

        action = (body.get("action") or "").strip()
        name = safe_name(body.get("name") or "")

        if action == "open":
            if not name:
                self._send_json({"error": "缺少会话名"}, 400)
                return
            conv = session_load(name)      # 不存在就是 None → 下一个任务自动新开
            s.session_name = name
            s.history = conv
            n = len(conv.messages) if conv else 0
            s.emit("session", name=name, restored=conv is not None, messages=n)
            self._send_json({"ok": True, "current": name, "restored": conv is not None,
                             "messages": n})

        elif action == "new":
            if not name:
                self._send_json({"error": "缺少会话名"}, 400)
                return
            s.session_name = name
            s.history = None              # 新会话 = 一本空白记录
            s.emit("session", name=name, restored=False, messages=0)
            self._send_json({"ok": True, "current": name})

        elif action == "close":
            # 回到「临时会话」：还是能多轮聊，只是不落盘
            s.session_name = None
            s.history = None
            s.emit("session", name=None, restored=False, messages=0)
            self._send_json({"ok": True, "current": None})

        elif action == "delete":
            removed = session_delete(name)
            if removed and s.session_name == name:
                s.session_name = None
                s.history = None
            self._send_json({"ok": removed})

        else:
            self._send_json({"error": f"未知的 action：{action}"}, 400)

    def _post_task(self, body: dict) -> None:
        task = (body.get("task") or "").strip()
        if not task:
            self._send_json({"error": "任务内容为空"}, 400)
            return
        if self.session.busy:
            self._send_json({"error": "agent 正在忙，等它跑完或点停止"}, 409)
            return

        use_mock = bool(body.get("mock"))
        script = body.get("script") or "fix"
        # 默认落盘：网页是最顺手的跑批量任务的地方，不落盘就白跑了
        record_trace = body.get("trace", True) is not False
        try:
            max_steps = int(body.get("max_steps") or 20)
        except (TypeError, ValueError):
            max_steps = 20
        max_steps = max(1, min(max_steps, 100))

        self.session.busy = True
        threading.Thread(
            target=_run_task,
            args=(self.session, task, use_mock, script, max_steps, record_trace),
            daemon=True,  # 主线程退出时不必等它
        ).start()
        self._send_json({"ok": True})


def serve(port: int = 8000, use_mock: bool = False, script: str = "fix",
          max_steps: int = 20, auto_yes: bool = False, open_browser: bool = True) -> None:
    """启动网页服务。"""
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ensure_workspace()
    session = Session()

    if auto_yes:
        def _auto(cmd, reason):
            session.emit("notice", message=f"[auto_yes] {reason} → {cmd}")
            return True
        set_confirm_hook(_auto)
    else:
        set_confirm_hook(session.ask_confirm)

    Handler.session = session

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print("=" * 56)
    print("  mini coding agent —— 网页界面")
    print(f"  地址：{url}")
    print("  停止：在这个窗口按 Ctrl+C")
    print("=" * 56)
    print("提示：网页只是给同一个 agent 换了个界面，主循环、工具、安全策略完全共用。")

    if open_browser:
        try:
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()
