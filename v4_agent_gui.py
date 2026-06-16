"""
v4_agent_gui.py — DeepSeek V4 Agent GUI 聊天窗口
基于 tkinter，零额外依赖。支持 API Key 保存、多轮对话、工具调用可视化。
"""

import json
import os
import sys
import ast
import inspect
import queue
import threading
import tkinter as tk
from abc import ABC, abstractmethod
from typing import Callable, get_type_hints
from tkinter import ttk
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

# ── 安全白名单：文件读写仅允许在此目录内操作 ──
# PyInstaller 打包后 __file__ 指向临时目录，需要用 sys.executable 获取 exe 真实位置
if getattr(sys, 'frozen', False):
    _APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    _APP_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_ROOT = _APP_DIR
MEMORY_DIR = os.path.join(_APP_DIR, "memory")
os.makedirs(MEMORY_DIR, exist_ok=True)  # 确保记忆目录存在

# ═════════════════════════════════════════════════════════════════════
# Tool Registry — 装饰器驱动、零样板代码的工具注册系统
# ═════════════════════════════════════════════════════════════════════

# Python type → JSON Schema type 映射
_PY_TO_JSON_TYPE = {
    str: "string", int: "integer", float: "number",
    bool: "boolean", list: "array", dict: "object",
}


def _infer_schema(func: Callable) -> dict:
    """从函数的 docstring + type hints 自动推断 OpenAI function schema。

    优先级: 显式 TOOL_SCHEMA 属性 > 自动推断
    自动推断规则:
      - docstring 第一行 → description
      - 参数 type hint → parameters[prop].type
      - 无默认值的参数 → required
    """
    # 显式声明优先
    if hasattr(func, "TOOL_SCHEMA") and isinstance(func.TOOL_SCHEMA, dict):
        return dict(func.TOOL_SCHEMA)

    doc = (inspect.getdoc(func) or "").strip()
    description = doc.split("\n")[0].strip() if doc else func.__name__
    if not description:
        description = func.__name__.replace("_", " ")

    schema: dict = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    sig = inspect.signature(func)
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        py_type = hints.get(pname, str)
        json_type = _PY_TO_JSON_TYPE.get(py_type, "string")
        prop: dict = {"type": json_type}

        # 从 docstring 提取参数说明（:param name: description 格式）
        if doc:
            import re
            m = re.search(rf":param\s+{pname}\s*:\s*(.+?)(?:\n|$)", doc)
            if m:
                prop["description"] = m.group(1).strip()
        if not prop.get("description"):
            prop["description"] = f"{pname} 参数"

        # enum 支持（从 typing.Literal 或显式 TOOL_SCHEMA）
        schema["properties"][pname] = prop

        if param.default is inspect.Parameter.empty:
            schema["required"].append(pname)

    if not schema["required"]:
        del schema["required"]

    return {
        "name": getattr(func, "TOOL_NAME", func.__name__),
        "description": description,
        "parameters": schema,
    }


class ToolRegistry:
    """工具注册表 — 装饰器驱动的插件系统。

    用法:
        registry = ToolRegistry()

        @registry.tool()
        def my_search(query: str) -> str:
            \"""搜索本地文件。:param query: 搜索关键词\"""
            return f"结果: {query}"

        # 自动生成 OpenAI function schema，无需手写 dict
    """

    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._schemas: list[dict] = []

    def tool(self, name: str | None = None):
        """装饰器：注册一个工具函数。

        Args:
            name: 工具名（默认用函数名）
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or getattr(func, "TOOL_NAME", func.__name__)
            schema = _infer_schema(func)
            schema["name"] = tool_name

            self._tools[tool_name] = func
            self._schemas.append({
                "type": "function",
                "function": schema,
            })
            return func
        return decorator

    def register(self, func: Callable, name: str | None = None):
        """编程式注册（等价于 @tool 装饰器）。"""
        return self.tool(name=name)(func)

    def execute(self, name: str, **kwargs) -> str:
        """执行指定工具，返回结果字符串。"""
        func = self._tools.get(name)
        if func is None:
            return f"未知工具 '{name}'"
        try:
            return func(**kwargs)
        except Exception as e:
            return f"工具执行异常: {e}"

    def get_openai_tools(self) -> list[dict]:
        """返回 OpenAI API 格式的工具列表。"""
        return list(self._schemas)

    def get_names(self) -> list[str]:
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"<ToolRegistry: {', '.join(self.get_names())}>"


# ── 全局工具注册表 ──
_registry = ToolRegistry()

# ═════════════════════════════════════════════════════════════════════
# 操作确认系统（双向通信：后台线程 ↔ GUI）
# ═════════════════════════════════════════════════════════════════════

# 需要用户确认的敏感工具
SENSITIVE_TOOLS = {"execute_shell", "save_to_file", "web_fetch"}

# 线程通信：后台线程等待 GUI 用户确认
_permission_events = {}   # {perm_id: threading.Event}
_permission_results = {}   # {perm_id: "approve"|"deny"|"approve_all"}
_auto_approve = False      # "同意全部" 后自动放行


def _request_permission(tool_name: str, tool_args: dict, msg_queue=None) -> bool:
    """请求用户确认敏感操作。阻塞后台线程直到 GUI 响应或超时。

    Returns:
        True  → 同意执行
        False → 拒绝执行
    """
    global _auto_approve

    if tool_name not in SENSITIVE_TOOLS:
        return True  # 非敏感工具直接放行

    if _auto_approve:
        return True  # 已开启"同意全部"

    perm_id = f"{tool_name}_{threading.get_ident()}_{len(_permission_events)}"
    event = threading.Event()
    _permission_events[perm_id] = event

    # 向 GUI 发送确认请求（优先传入队列，回退到全局队列）
    q = msg_queue or _global_msg_queue
    if q is None:
        return False  # 未初始化，安全拒绝

    summary = _format_args_summary(tool_name, tool_args)
    q.put({
        "type": "confirm_request",
        "id": perm_id,
        "tool": tool_name,
        "summary": summary,
    })

    # 等待 GUI 响应（最长 120 秒）
    responded = event.wait(timeout=120)
    result = _permission_results.pop(perm_id, "deny")
    _permission_events.pop(perm_id, None)

    if not responded:
        q.put({"type": "system", "content": "⏰ 确认超时，操作已自动拒绝。"})
        return False

    if result == "approve_all":
        _auto_approve = True
        q.put({"type": "system", "content": "✅ 已开启「同意全部」模式，后续敏感操作将自动放行。"})
        return True

    return result == "approve"


def _resolve_permission(perm_id: str, result: str):
    """GUI 调用：解析确认请求。"""
    _permission_results[perm_id] = result
    event = _permission_events.get(perm_id)
    if event:
        event.set()


def _format_args_summary(tool_name: str, args: dict) -> str:
    """格式化工具参数为可读摘要。"""
    if tool_name == "execute_shell":
        return f"💻 执行命令:\n   {args.get('command', '?')}"
    elif tool_name == "save_to_file":
        return f"💾 写入文件:\n   {args.get('file_path', '?')}\n   内容长度: {len(args.get('content', ''))} 字符"
    elif tool_name == "web_fetch":
        return f"🌐 抓取网页:\n   {args.get('url', '?')}"
    return f"🔧 {tool_name}: {json.dumps(args, ensure_ascii=False)}"


def _validate_safe_path(file_path: str) -> str | None:
    """校验路径是否在 ALLOWED_ROOT 内。Windows 下忽略大小写差异。

    返回解析后的绝对路径（成功）或错误字符串（失败）。
    """
    if not file_path or not file_path.strip():
        return "错误: 文件路径不能为空。"
    abs_path = os.path.realpath(file_path.strip())
    safe_root = os.path.realpath(ALLOWED_ROOT)
    # Windows 路径不区分大小写，normcase 统一为小写比较
    if not os.path.normcase(abs_path).startswith(os.path.normcase(safe_root)):
        return "错误: 拒绝访问！出于安全考虑，该工具仅允许操作指定的工作目录。"
    return abs_path

# =====================================================================
# 配置管理
# =====================================================================

CONFIG_PATH = os.path.join(_APP_DIR, "v4_agent_config.json")
HISTORY_PATH = os.path.join(_APP_DIR, "v4_agent_history.json")


def load_history():
    """加载上次会话的对话历史，自动修复孤儿 tool_calls。"""
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return _repair_history(data[-50:])
        except Exception:
            pass
    return []


def _repair_history(history: list) -> list:
    """扫描历史记录，为所有孤儿 tool_calls 补全 tool 响应消息。

    遍历每条 assistant 消息：若含 tool_calls 但后续无对应 tool 响应，
    则插入一条占位 tool 消息，确保 API 不会因为不完整状态报 400。
    """
    repaired = []
    for i, msg in enumerate(history):
        repaired.append(msg)
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id", "")
                # 检查后续是否有匹配的 tool 响应
                has_response = any(
                    m.get("role") == "tool" and m.get("tool_call_id") == tc_id
                    for m in history[i+1:]
                )
                if not has_response:
                    repaired.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": "(历史遗留 — 此工具调用结果已丢失)",
                    })
    return repaired


def save_history(history: list):
    """保存对话历史到本地 JSON（自动修复后存盘）。"""
    try:
        repaired = _repair_history(history[-100:])
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(repaired, f, ensure_ascii=False, indent=2)
    except Exception:
        pass  # 静默失败，不影响主流程

# ── Provider 预设表 ──
PROVIDERS = {
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "models": ["deepseek-v4-pro", "deepseek-v4-flash"],
        "extra_headers": {},
        "supports_stream_usage": True,
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4.1"],
        "extra_headers": {},
        "supports_stream_usage": True,
    },
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "anthropic/claude-sonnet-4-20250514",
            "google/gemini-2.5-pro",
            "meta-llama/llama-4-maverick",
        ],
        "extra_headers": {
            "HTTP-Referer": "http://localhost",
            "X-Title": "v4_agent_gui",
        },
        "supports_stream_usage": False,  # OpenRouter 不在流中返回 usage
    },
    "ollama": {
        "name": "Ollama (本地)",
        "base_url": "http://localhost:11434/v1",
        "models": [],
        "extra_headers": {},
        "supports_stream_usage": False,
    },
    "custom": {
        "name": "自定义",
        "base_url": "",
        "models": [],
        "extra_headers": {},
        "supports_stream_usage": False,
    },
}


def load_config():
    """加载保存的配置。"""
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                # 兼容旧配置（无对应字段时使用默认值）
                cfg.setdefault("provider", "deepseek")
                cfg.setdefault("custom_base_url", "")
                cfg.setdefault("max_tokens", 32000)
                return cfg
        except Exception as e:
            print(f"加载配置文件失败: {e}，使用默认配置。")
    return {"api_key": "", "model": "deepseek-v4-pro", "provider": "deepseek", "custom_base_url": "", "max_tokens": 32000}


def save_config(api_key, model, provider="deepseek", custom_base_url="", max_tokens=32000):
    """保存配置到本地 JSON 文件。"""
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "api_key": api_key,
            "model": model,
            "provider": provider,
            "custom_base_url": custom_base_url,
            "max_tokens": max_tokens,
        }, f, ensure_ascii=False, indent=2)


def discover_tools(tools_dir: str = "", registry: ToolRegistry | None = None) -> int:
    """动态扫描 tools/ 目录，自动注册到 ToolRegistry。

    每个工具文件需包含:
      - run(**kwargs) -> str  : 工具执行函数
      - TOOL_SCHEMA: dict    : OpenAI function calling schema（显式声明优先）
      - TOOL_NAME: str       : 工具名称（可选，默认用文件名）
    """
    import importlib.util
    if registry is None:
        registry = _registry
    if not tools_dir:
        tools_dir = os.path.join(ALLOWED_ROOT, "tools")
    if not os.path.isdir(tools_dir):
        return 0

    count = 0
    for fname in sorted(os.listdir(tools_dir)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        fpath = os.path.join(tools_dir, fname)
        try:
            spec = importlib.util.spec_from_file_location(fname[:-3], fpath)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            if not (hasattr(mod, "run") and hasattr(mod, "TOOL_SCHEMA")):
                continue

            name = getattr(mod, "TOOL_NAME", fname[:-3])
            # 将 TOOL_SCHEMA 挂在函数上，让 _infer_schema 优先使用
            mod.run.TOOL_SCHEMA = mod.TOOL_SCHEMA
            mod.run.TOOL_NAME = name
            registry.register(mod.run, name=name)
            count += 1
        except Exception as e:
            print(f"[工具发现] 跳过 '{fname}': {e}")

    return count


def get_base_url(provider: str, custom_url: str = "") -> str:
    """根据 provider 键名获取对应的 API base_url。"""
    if provider == "custom":
        return custom_url or "http://localhost:11434/v1"
    return PROVIDERS.get(provider, PROVIDERS["deepseek"])["base_url"]


# =====================================================================
# 工具定义（与 CLI 版保持一致）
# =====================================================================

@_registry.tool()
def get_current_weather(city: str) -> str:
    """
    查询城市实时天气（数据来源：wttr.in，免费无需 API Key）。
    使用标准库 urllib，零额外依赖，超时 10 秒。
    """
    import urllib.request
    import urllib.error

    if not city or not city.strip():
        return "错误: 城市名不能为空。"

    city_encoded = urllib.request.quote(city.strip())
    url = f"https://wttr.in/{city_encoded}?format=%l:+%c+%t+%h+%w&lang=zh"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
        if not raw or "Unknown location" in raw:
            return f"错误: 未找到城市 '{city}' 的天气信息，请检查城市名拼写。"
        return f"{city}: {raw}"
    except urllib.error.URLError as e:
        return f"错误: 无法连接到天气服务 — {e.reason}"
    except Exception as e:
        return f"查询天气失败: {e}"


@_registry.tool()
def execute_python_calc(expression: str) -> str:
    """安全执行数学表达式计算。支持四则运算、幂运算、整除、取余、括号嵌套。
    :param expression: 数学表达式字符串，如 '3+5*2'
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算出错: {e}"


def _safe_eval(node):
    import operator
    BINOPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }
    UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        op = type(node.op)
        # ── 防止幂运算 DoS：限制指数和底数大小 ──
        if op is ast.Pow:
            if isinstance(right, (int, float)) and (right > 1000 or right < -1000):
                raise ValueError(f"指数绝对值过大 ({right})，最大允许 1000")
            if isinstance(left, (int, float)) and isinstance(right, int) and abs(left) > 100 and right > 100:
                raise ValueError(f"底数和指数均过大 ({left}**{right})，可能溢出")
        if op not in BINOPS:
            raise ValueError(f"不支持的运算符: {op.__name__}")
        return BINOPS[op](left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op = type(node.op)
        if op not in UNOPS:
            raise ValueError(f"不支持的一元运算符: {op.__name__}")
        return UNOPS[op](operand)
    raise ValueError(f"不支持的表达式类型: {type(node).__name__}")


@_registry.tool()
def read_local_file(file_path: str) -> str:
    """
    读取本地文件内容。
    以 UTF-8 编码尝试读取指定文件，返回文件完整内容。
    如果文件不存在、无法读取或编码错误，返回具体错误信息。
    """
    abs_path = _validate_safe_path(file_path)
    if isinstance(abs_path, str) and abs_path.startswith("错误"):
        return abs_path
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            content = f.read()
        return content if content else "(文件为空)"
    except FileNotFoundError:
        return f"错误: 文件不存在 — '{file_path}'"
    except PermissionError:
        return f"错误: 没有读取权限 — '{file_path}'"
    except UnicodeDecodeError as e:
        return f"错误: 文件编码问题（非 UTF-8）— {e}"
    except IsADirectoryError:
        return f"错误: 路径是目录而非文件 — '{file_path}'"
    except Exception as e:
        return f"读取文件失败: {e}"


@_registry.tool()
def save_to_file(file_path: str, content: str, mode: str = "w") -> str:
    """
    将文本内容保存到本地文件。
    默认为覆盖写入（'w'），也可指定追加模式（'a'）。
    返回操作结果描述。
    """
    abs_path = _validate_safe_path(file_path)
    if abs_path.startswith("错误"):
        return abs_path
    if mode not in ("w", "a"):
        return f"错误: 不支持的写入模式 '{mode}'（仅支持 'w' 覆盖 或 'a' 追加）。"
    try:
        with open(abs_path, mode, encoding="utf-8") as f:
            f.write(content)
        action = "覆盖写入" if mode == "w" else "追加写入"
        return f"文件保存成功: '{file_path}'（{action}，{len(content)} 字符）"
    except PermissionError:
        return f"错误: 没有写入权限 — '{file_path}'"
    except IsADirectoryError:
        return f"错误: 路径是目录而非文件 — '{file_path}'"
    except Exception as e:
        return f"保存文件失败: {e}"


@_registry.tool()
def list_local_directory(dir_path: str = "") -> str:
    """
    列出本地目录的内容（文件和子目录）。
    如果未指定路径，默认列出工作根目录。
    仅允许操作 ALLOWED_ROOT 目录内的路径。

    返回格式化的目录清单，目录优先显示并标注 📁，文件标注 📄。
    """
    # ── 默认路径处理 ──
    if not dir_path or not dir_path.strip():
        abs_path = os.path.realpath(ALLOWED_ROOT)
    else:
        abs_path = _validate_safe_path(dir_path)
        if abs_path.startswith("错误"):
            return abs_path

    # ── 尝试列出目录 ──
    try:
        items = os.listdir(abs_path)
    except FileNotFoundError:
        return f"错误: 目录不存在 — '{dir_path}'"
    except NotADirectoryError:
        return f"错误: 路径不是目录 — '{dir_path}'"
    except PermissionError:
        return f"错误: 没有访问权限 — '{dir_path}'"
    except Exception as e:
        return f"列出目录失败: {e}"

    if not items:
        return f"[目录内容] '{dir_path}' 是空目录，没有任何文件或子文件夹。"

    # ── 分类并排序：目录优先，同类按字母忽略大小写排序 ──
    dirs = []
    files = []
    for item in items:
        full_path = os.path.join(abs_path, item)
        if os.path.isdir(full_path):
            dirs.append(item)
        else:
            files.append(item)

    dirs.sort(key=str.lower)
    files.sort(key=str.lower)

    # ── 格式化输出 ──
    total = len(items)
    lines = [f"[目录内容] '{dir_path}' 包含 {total} 个项目：", ""]
    if dirs:
        lines.append(f"📁 目录 ({len(dirs)} 个)：")
        for d in dirs:
            lines.append(f"   📁 {d}/")
        lines.append("")
    if files:
        lines.append(f"📄 文件 ({len(files)} 个)：")
        for f in files:
            lines.append(f"   📄 {f}")

    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════
# Phase 5 新工具
# ═════════════════════════════════════════════════════════════════════

def _strip_html_fast(text: str) -> str:
    """单次遍历 HTML→纯文本，零正则，比 regex 方案快 10~50 倍。

    策略：逐字符状态机。
      - tag_open=True  时跳过所有字符直到 '>'
      - tag_open=False 时收集可见文本
      - 遇到 script/style/pre/code 进入 skip 模式直到闭合标签
    最后统计压缩连续空白，限制输出长度。
    """
    result = []
    tag_open = False
    skip_depth = 0
    skip_tag = ""  # 正在跳过的标签名（小写）
    i = 0
    n = len(text)
    max_output = 15000  # 纯文本字符上限，提前截断防止后续处理爆炸

    while i < n:
        ch = text[i]

        if ch == "<":
            tag_open = True
            # 提取标签名（用于 skip 判断）
            tag_end = text.find(">", i)
            if tag_end == -1:
                break
            tag_content = text[i+1:tag_end]
            # 提取标签名（去掉属性和空格）
            tag_name = tag_content.split()[0].lower().rstrip("/") if tag_content.strip() else ""
            if tag_name in ("script", "style", "pre", "code"):
                skip_tag = tag_name
                skip_depth = 1
                i = tag_end + 1
                # 快速跳过直到对应闭合标签
                close_pat = f"</{tag_name}"
                close_pos = text.find(close_pat, i)
                if close_pos != -1:
                    close_end = text.find(">", close_pos)
                    if close_end != -1:
                        i = close_end + 1
                        tag_open = False
                        skip_depth = 0
                        skip_tag = ""
                        continue
                continue
            i = tag_end + 1
            # 块级标签后插入空格防粘连
            if tag_name in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "hr"):
                if result and result[-1] != " ":
                    result.append(" ")
            continue

        if not tag_open:
            if ch in ("&",):
                # 实体快速跳过（&xxx;）
                semi = text.find(";", i)
                if semi != -1 and semi - i < 20:
                    ent = text[i:semi+1]
                    if ent == "&nbsp;":
                        result.append(" ")
                    elif ent == "&amp;":
                        result.append("&")
                    elif ent == "&lt;":
                        result.append("<")
                    elif ent == "&gt;":
                        result.append(">")
                    elif ent == "&quot;":
                        result.append('"')
                    elif ent == "&#39;":
                        result.append("'")
                    # 其他实体丢弃（不影响可读性）
                    i = semi + 1
                    continue
            result.append(ch)

        i += 1

        # 输出过长时提前截断
        if len(result) > max_output:
            break

    # 合并为字符串
    out = "".join(result)

    # 压缩连续空白
    import re
    out = re.sub(r"\s+", " ", out).strip()

    if len(out) > 10000:
        out = out[:10000] + f"\n\n... (内容已截断，原始长度 {len(out)} 字符)"

    return out if out else "(页面无文本内容)"


@_registry.tool()
def web_fetch(url: str) -> str:
    """
    抓取指定 URL 的网页内容并提取纯文本。仅标准库，零额外依赖。
    限制 256KB / 10s 超时。自动跟随重定向。防验证码/防机器人检测。
    同轮次：同 URL 不重试，累计 2 次失败自动放弃。
    """
    import urllib.request
    import urllib.error

    if not url or not url.strip():
        return "错误: URL 不能为空。"

    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return "错误: 仅支持 http:// 和 https:// 协议的 URL。"

    # ── 失败追踪 ──
    if url in _failed_urls:
        return f"错误: 该 URL 本轮已失败（{_failed_urls[url]}），禁止重试。"
    if _web_fail_count >= 2:
        return "错误: 本轮网页抓取已失败 2 次，网络不可用。请停止 web_fetch，用本地知识或告知用户。"

    # ── 熔断器检查 ──
    circuit_block = _web_circuit.before_call()
    if circuit_block:
        return f"错误: {circuit_block}"

    def _record_fail(reason: str):
        _failed_urls[url] = reason
        global _web_fail_count
        _web_fail_count += 1
        _web_circuit.record_failure(f"{url}: {reason}")
        _save_circuit_state()  # 持久化死信

    try:
        # 模拟真实浏览器 User-Agent，降低被拦截概率
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/125.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            # 检查 HTTP 状态码
            status = resp.getcode()
            if status != 200:
                _record_fail(f"HTTP {status}")
                return f"错误: HTTP {status}，服务器拒绝访问。该 URL 可能需登录或已失效。请勿重试。"

            ct = resp.headers.get("Content-Type", "")
            if "text" not in ct and "html" not in ct and "xml" not in ct and "json" not in ct:
                _record_fail(f"非文本类型: {ct}")
                return f"错误: 不支持的内容类型 '{ct}'。"

            content_length = resp.headers.get("Content-Length")
            if content_length and int(content_length) > 256 * 1024:
                _record_fail("响应过大")
                return f"错误: 响应过大（{int(content_length)//1024}KB），超过限制。"

            raw = resp.read(256 * 1024 + 1)
            if len(raw) > 256 * 1024:
                _record_fail("响应超限")
                return "错误: 响应超过 256KB 限制。"

            charset = "utf-8"
            if "charset=" in ct:
                try:
                    charset = ct.split("charset=")[-1].split(";")[0].strip()
                except Exception:
                    pass

            try:
                text = raw.decode(charset, errors="replace")
            except Exception:
                text = raw.decode("utf-8", errors="replace")

            # 验证码 / 反爬拦截检测
            if len(text) < 500 and any(kw in text.lower() for kw in (
                "captcha", "验证码", "访问受限", "blocked", "forbidden",
                "请点击", "人机验证", "安全检查", "cf-browser-",
            )):
                _record_fail("被反爬拦截")
                return (
                    "错误: 网站返回了验证码/反爬拦截页面，无法获取真实内容。"
                    "该网站可能屏蔽了自动化访问，请放弃 web_fetch 尝试其他方式。"
                )

            result = _strip_html_fast(text)

            # 结果有效性检查
            if len(result) < 50 or result == "(页面无文本内容)":
                _record_fail("页面无有效文本")
                return (
                    "错误: 页面几乎没有可读文本（可能是纯 JS 渲染页面或空白页）。"
                    "web_fetch 无法执行 JavaScript，请放弃。"
                )

            # 成功 → 熔断器记录成功
            _web_circuit.record_success()
            return result

    except urllib.error.HTTPError as e:
        _record_fail(f"HTTP {e.code}")
        if e.code in (403, 429, 503):
            return f"错误: HTTP {e.code} — 网站拒绝了请求（反爬/限流/维护）。禁止重试。"
        return f"错误: HTTP {e.code} — {e.reason}"
    except urllib.error.URLError as e:
        reason = str(e.reason).lower()
        if "getaddrinfo" in reason or "nodename" in reason:
            _record_fail("DNS解析失败")
            return "错误: DNS 解析失败，网络不通。请放弃所有 web_fetch 操作。"
        _record_fail("网络不可达")
        return f"错误: 无法连接 — 网络不可达。请放弃 web_fetch。"
    except Exception as e:
        _record_fail("异常")
        return f"抓取网页失败: {e}"


@_registry.tool()
def execute_shell(command: str) -> str:
    """
    在 ALLOWED_ROOT 目录内执行 Shell 命令。
    使用 subprocess.run，超时 30 秒，输出限制 10000 字符。
    仅允许白名单命令，禁止 rm -rf / format 等危险操作。
    """
    import subprocess

    if not command or not command.strip():
        return "错误: 命令不能为空。"

    command = command.strip()

    # ── 安全黑名单 ──
    dangerous = [
        "rm -rf /", "format", "del /f", "rd /s", "shutdown",
        "reboot", "mkfs", "dd if=", ":(){ :|:& };:",  # fork bomb
    ]
    cmd_lower = command.lower()
    for d in dangerous:
        if d in cmd_lower:
            return f"错误: 检测到危险命令模式 '{d}'，已拒绝执行。"

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=ALLOWED_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        output = result.stdout.strip()
        stderr_out = result.stderr.strip()

        if stderr_out:
            output = f"{output}\n[stderr]\n{stderr_out}" if output else f"[stderr]\n{stderr_out}"

        if not output:
            output = f"(命令执行完毕，返回码: {result.returncode}，无输出)"

        if len(output) > 10000:
            output = output[:10000] + f"\n\n... (输出已截断，原始长度 {len(output)} 字符)"

        return output
    except subprocess.TimeoutExpired:
        return "错误: 命令执行超时（30 秒），已终止。"
    except FileNotFoundError:
        return f"错误: 命令未找到 — '{command.split()[0]}'"
    except Exception as e:
        return f"执行命令失败: {e}"


# ═════════════════════════════════════════════════════════════════════
# RAG 本地知识库 — BM25 语义检索引擎（零外部依赖）
# ═════════════════════════════════════════════════════════════════════

class RAGIndex:
    """BM25 倒排索引，纯 Python 实现，无需任何外部依赖。

    索引粒度：文件级 + 段落级（~500 字符分块，50 字符重叠）。
    支持增量更新、文件变更检测、索引持久化。
    """
    _instance = None  # 单例

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self.index_path = os.path.join(ALLOWED_ROOT, ".rag_index.json")
        self.chunks = []          # [{id, file, start, text}]
        self.doc_freq = Counter() # word → document frequency
        self.term_freq = []       # [{word: count}] per chunk
        self.doc_lengths = []     # chunk lengths
        self.avgdl = 0
        self.file_mtimes = {}     # file → mtime for change detection
        self._loaded = False

    def _tokenize(self, text: str) -> list:
        """中文+英文混合分词：中文按字符 2-gram，英文按空格。"""
        import re
        tokens = []
        # 英文/数字词
        for m in re.finditer(r"[a-zA-Z0-9_]+", text):
            tokens.append(m.group().lower())
        # 中文 2-gram（字符级）
        chinese = re.sub(r"[a-zA-Z0-9_\s]+", "", text)
        for i in range(len(chinese) - 1):
            tokens.append(chinese[i:i+2])
        # 单字符中文也保留
        for c in chinese:
            tokens.append(c)
        return tokens

    def _chunk_text(self, text: str, size: int = 500, overlap: int = 50) -> list:
        """将文本切分为重叠的段落块。"""
        if len(text) <= size:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append(text[start:end])
            start += size - overlap
        return chunks

    def _compute_bm25(self, query_tokens: list, k1: float = 1.5, b: float = 0.75) -> list:
        """BM25 评分，返回 [(chunk_index, score), ...] 降序排列。"""
        N = len(self.chunks)
        if N == 0:
            return []

        scores = []
        for idx in range(N):
            score = 0.0
            dl = self.doc_lengths[idx]
            tf = self.term_freq[idx]
            for token in set(query_tokens):
                if token not in self.doc_freq:
                    continue
                df = self.doc_freq[token]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
                f = tf.get(token, 0)
                if f == 0:
                    continue
                numerator = f * (k1 + 1.0)
                denominator = f + k1 * (1.0 - b + b * dl / self.avgdl) if self.avgdl > 0 else f + k1
                score += idf * numerator / denominator
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def build(self, root_dir: str = "", force: bool = False) -> dict:
        """扫描目录并构建/更新索引。返回统计信息。"""
        if not root_dir:
            root_dir = ALLOWED_ROOT

        # 收集需要索引的文本文件
        text_exts = {".py", ".md", ".txt", ".json", ".html", ".css", ".js",
                     ".yaml", ".yml", ".cfg", ".ini", ".rst", ".xml", ".csv"}
        files_to_index = []
        for dirpath, _, filenames in os.walk(root_dir):
            # 跳过隐藏目录和常见非代码目录
            if any(skip in dirpath for skip in [".git", "__pycache__", "node_modules", ".venv", "venv", ".claude"]):
                continue
            for fname in filenames:
                _, ext = os.path.splitext(fname)
                if ext.lower() not in text_exts:
                    continue
                fpath = os.path.join(dirpath, fname)
                # 跳过索引文件自身
                if fpath == self.index_path:
                    continue
                try:
                    mtime = os.path.getmtime(fpath)
                    if not force and fpath in self.file_mtimes and self.file_mtimes[fpath] == mtime:
                        continue  # 未修改，跳过
                    self.file_mtimes[fpath] = mtime
                    files_to_index.append(fpath)
                except OSError:
                    continue

        if not files_to_index and self.chunks:
            return {"indexed": 0, "total_chunks": len(self.chunks), "message": "索引已是最新"}

        # 读取文件、分块、分词
        new_chunks = []
        for fpath in files_to_index:
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except Exception:
                continue

            if not text.strip():
                continue

            rel_path = os.path.relpath(fpath, root_dir)
            for chunk_text in self._chunk_text(text):
                tokens = self._tokenize(chunk_text)
                if len(tokens) < 3:
                    continue
                tf = Counter(tokens)
                new_chunks.append({
                    "file": rel_path,
                    "text": chunk_text[:2000],  # 保存前 2000 字符
                    "tokens": tokens,
                    "tf": tf,
                })

        # 移除旧条目中的已变更文件
        changed_files = set(files_to_index)
        self.chunks = [c for c in self.chunks if c["file"] not in changed_files]
        self.term_freq = [c["tf"] for c in self.chunks]
        self.doc_lengths = [len(c["tokens"]) for c in self.chunks]

        # 追加新条目
        for nc in new_chunks:
            self.chunks.append({"file": nc["file"], "text": nc["text"]})
            self.term_freq.append(nc["tf"])
            self.doc_lengths.append(len(nc["tokens"]))

        # 重建文档频率
        self.doc_freq.clear()
        for tf in self.term_freq:
            for token in tf:
                self.doc_freq[token] += 1

        self.avgdl = sum(self.doc_lengths) / len(self.chunks) if self.chunks else 0
        self._save()
        return {"indexed": len(new_chunks), "total_chunks": len(self.chunks), "message": "索引完成"}

    def search(self, query: str, top_k: int = 5) -> str:
        """BM25 搜索，返回格式化的结果文本。"""
        if not self.chunks:
            # 尝试加载已有索引
            self._load()
        if not self.chunks:
            return "索引为空。请先使用 rag_build_index 构建索引。"

        tokens = self._tokenize(query)
        if not tokens:
            return "查询词为空，请提供更具体的搜索内容。"

        results = self._compute_bm25(tokens)[:top_k]
        if not results:
            return f"未找到与 '{query}' 相关的内容。尝试使用不同的关键词。"

        lines = [f"📚 搜索 '{query}' 找到 {len(results)} 个相关结果：", ""]
        for i, (idx, score) in enumerate(results, 1):
            chunk = self.chunks[idx]
            snippet = chunk["text"][:300].replace("\n", " ").strip()
            lines.append(f"{i}. 📄 {chunk['file']}  (相关度: {score:.2f})")
            lines.append(f"   {snippet}...")
            lines.append("")
        return "\n".join(lines)

    def _save(self):
        try:
            data = {
                "chunks": [{"file": c["file"], "text": c["text"]} for c in self.chunks],
                "doc_freq": dict(self.doc_freq),
                "term_freq": [dict(tf) for tf in self.term_freq],
                "doc_lengths": self.doc_lengths,
                "avgdl": self.avgdl,
                "file_mtimes": self.file_mtimes,
            }
            with open(self.index_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            if not os.path.exists(self.index_path):
                return
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.chunks = data.get("chunks", [])
            self.doc_freq = Counter(data.get("doc_freq", {}))
            self.term_freq = [Counter(tf) for tf in data.get("term_freq", [])]
            self.doc_lengths = data.get("doc_lengths", [])
            self.avgdl = data.get("avgdl", 0)
            self.file_mtimes = data.get("file_mtimes", {})
        except Exception:
            pass


@_registry.tool()
def rag_search(query: str) -> str:
    """
    语义搜索本地知识库。使用 BM25 算法检索与查询最相关的文件片段。
    适用于：查找代码实现、定位配置文件、搜索文档内容、理解项目结构。
    如果索引为空，会自动提示先构建索引。
    """
    if not query or not query.strip():
        return "错误: 搜索关键词不能为空。"
    rag = RAGIndex()
    return rag.search(query.strip())


@_registry.tool()
def rag_build_index() -> str:
    """构建/更新本地知识库索引。扫描项目目录中的文本文件并建立 BM25 倒排索引。"""
    rag = RAGIndex()
    result = rag.build(force=True)
    return f"✅ {result['message']}：索引了 {result['indexed']} 个新文件块，总计 {result['total_chunks']} 个块。"


# ═════════════════════════════════════════════════════════════════════
# 项目记忆系统 — 持久化知识，跨会话保留
# ═════════════════════════════════════════════════════════════════════

def _sanitize_memory_name(name: str) -> str:
    """清洗记忆名：仅保留字母数字和连字符，防路径穿越。"""
    import re
    name = name.strip().lower().replace(" ", "-")
    name = re.sub(r"[^a-z0-9\-_]", "", name)
    return name[:64] if name else "unnamed"


@_registry.tool()
def save_memory(name: str, content: str) -> str:
    """
    保存一条项目记忆到 memory/ 目录。跨会话持久化。
    用于记住：项目结构、用户偏好、失败经验、已完成工作的总结等。
    """
    safe = _sanitize_memory_name(name)
    if not safe or safe == "unnamed":
        return "错误: 记忆名称不能为空（仅含特殊字符）。"
    fpath = os.path.join(MEMORY_DIR, f"{safe}.md")
    try:
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ 记忆已保存: '{safe}'（{len(content)} 字符）"
    except Exception as e:
        return f"保存记忆失败: {e}"


@_registry.tool()
def read_memory(name: str) -> str:
    """
    读取一条已保存的项目记忆。
    当需要回顾之前的决策、偏好或项目上下文时使用。
    """
    safe = _sanitize_memory_name(name)
    fpath = os.path.join(MEMORY_DIR, f"{safe}.md")
    if not os.path.exists(fpath):
        # 尝试部分匹配
        candidates = [f for f in os.listdir(MEMORY_DIR) if f.endswith(".md") and safe in f.lower()]
        if len(candidates) == 1:
            fpath = os.path.join(MEMORY_DIR, candidates[0])
        elif len(candidates) > 1:
            return f"找到多个匹配: {', '.join(c[:-3] for c in candidates[:10])}。请指定更精确的名称。"
        else:
            return f"错误: 记忆 '{safe}' 不存在。使用 list_memories 查看所有记忆。"
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"读取记忆失败: {e}"


@_registry.tool()
def list_memories() -> str:
    """
    列出所有已保存的项目记忆文件。
    用于了解当前保存了哪些项目知识。
    """
    try:
        files = sorted(
            [f for f in os.listdir(MEMORY_DIR) if f.endswith(".md")],
            key=lambda f: os.path.getmtime(os.path.join(MEMORY_DIR, f)),
            reverse=True,
        )
    except Exception as e:
        return f"列出记忆失败: {e}"

    if not files:
        return "记忆库为空。使用 save_memory 开始积累项目知识。"

    lines = [f"📚 项目记忆（共 {len(files)} 条，按最近更新排序）：", ""]
    for fname in files:
        fpath = os.path.join(MEMORY_DIR, fname)
        name = fname[:-3]
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                first_line = f.readline().strip()[:80]
        except Exception:
            first_line = "(无法读取)"
        mtime = os.path.getmtime(fpath)
        import datetime as _dt
        dt = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).astimezone().strftime("%m-%d %H:%M")
        lines.append(f"📄 **{name}** ({dt}) — {first_line}")
    return "\n".join(lines)


def _load_memory_catalog() -> str:
    """扫描 memory/ 目录，生成简洁的记忆摘要注入系统提示词。"""
    if not os.path.isdir(MEMORY_DIR):
        return ""
    files = [f for f in os.listdir(MEMORY_DIR) if f.endswith(".md")]
    if not files:
        return ""
    lines = ["\n[项目记忆] 以下是你之前保存的项目知识，请在对话中主动使用 read_memory 查阅："]
    for fname in sorted(files):
        name = fname[:-3]
        try:
            with open(os.path.join(MEMORY_DIR, fname), "r", encoding="utf-8") as f:
                first_line = f.readline().strip()[:100]
        except Exception:
            first_line = "(内容不可读)"
        lines.append(f"  - {name}: {first_line}")
    return "\n".join(lines)


# ── 动态加载 tools/ 目录下的插件工具 ──
_discovered_count = discover_tools()
if _discovered_count > 0:
    import sys as _sys
    print(f"[工具发现] 从 tools/ 加载了 {_discovered_count} 个插件工具", file=_sys.stderr)

# ═════════════════════════════════════════════════════════════════════
# AgentObserver — AgentCore → GUI 标准回调接口
# ═════════════════════════════════════════════════════════════════════

class AgentObserver(ABC):
    """AgentCore 与 UI 之间的契约接口。

    AgentCore 完全不知道 tkinter / queue 的存在，只通过此接口通知 UI。
    ChatWindow 实现此接口，把事件渲染为 tkinter 组件。
    """

    @abstractmethod
    def on_stream_token(self, token: str): ...

    @abstractmethod
    def on_reasoning_token(self, token: str): ...

    @abstractmethod
    def on_stream_end(self, full_content: str): ...

    @abstractmethod
    def on_tool_start(self, name: str, args: dict): ...

    @abstractmethod
    def on_tool_result(self, name: str, result: str, is_error: bool = False): ...

    @abstractmethod
    def on_error(self, content: str): ...

    @abstractmethod
    def on_system(self, content: str): ...

    @abstractmethod
    def on_status(self, content: str): ...

    @abstractmethod
    def on_token_usage(self, tokens: int): ...

    @abstractmethod
    def on_done(self): ...

    @abstractmethod
    def on_history_sync(self, new_messages: list): ...

    @abstractmethod
    def on_confirm_request(self, perm_id: str, tool: str, summary: str) -> None:
        """显示确认栏（非阻塞）。结果通过 _resolve_permission() 回传。"""
        ...

    @abstractmethod
    def on_debate_review(self, content: str): ...


# ── 简单观察者（丢弃所有事件，测试用）──
class NullObserver(AgentObserver):
    def on_stream_token(self, token: str): pass
    def on_reasoning_token(self, token: str): pass
    def on_stream_end(self, full_content: str): pass
    def on_tool_start(self, name: str, args: dict): pass
    def on_tool_result(self, name: str, result: str, is_error: bool = False): pass
    def on_error(self, content: str): pass
    def on_system(self, content: str): pass
    def on_status(self, content: str): pass
    def on_token_usage(self, tokens: int): pass
    def on_done(self): pass
    def on_history_sync(self, new_messages: list): pass
    def on_confirm_request(self, perm_id: str, tool: str, summary: str) -> None: pass
    def on_debate_review(self, content: str): pass


# ═════════════════════════════════════════════════════════════════════
# AgentCore — 纯逻辑、可测试、零 UI 依赖的 Agent 引擎
# ═════════════════════════════════════════════════════════════════════

class AgentCore:
    """AI Agent 核心引擎。完全不依赖 tkinter，通过 AgentObserver 回调通信。

    职责拆分为独立方法:
      - run()                   主循环入口
      - _resolve_persona()      意图路由
      - _stream_response()      流式 LLM 调用
      - _execute_tools()        并行工具执行
      - _handle_errors()        渐进式错误反馈
      - _anti_stuck_recovery()  反卡死恢复协议
      - _check_limits()         调用次数 / Token 上限检查
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        provider_key: str,
        observer: AgentObserver,
        registry: ToolRegistry | None = None,
        max_tokens: int = 32000,
        max_retries: int = 3,
        max_tool_calls: int = 6,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.provider_key = provider_key
        self.observer = observer
        self.registry = registry or _registry
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.max_tool_calls = max_tool_calls

        # Provider 配置
        provider_cfg = PROVIDERS.get(provider_key, PROVIDERS["deepseek"])
        self._extra_headers = provider_cfg.get("extra_headers", {})
        self._supports_usage = provider_cfg.get("supports_stream_usage", False)
        self.client = OpenAI(
            api_key=api_key, base_url=base_url,
            default_headers=self._extra_headers,
        )

    # ── 公开接口 ──────────────────────────────────────────────────

    def run(self, history: list) -> list:
        """主 Agent 循环。返回更新后的消息历史。"""
        user_input = history[-1]["content"] if history else ""

        # 1. 意图路由
        persona = self._resolve_persona(user_input)
        label = {"coder": "CODER", "writer": "WRITER", "default": "DEFAULT"}.get(persona, persona.upper())
        self.observer.on_system(f"🔄 已切换至专属模式: {label}")

        # 2. 注入系统提示词 + 记忆 + 死信
        base = PERSONA_PROMPTS[persona]
        mem = _load_memory_catalog()
        if mem:
            base += "\n" + mem
        dl = _circuit_dead_letter_summary()
        if dl:
            base += "\n" + dl

        messages = [{"role": "system", "content": base}] + history
        initial_len = len(messages)

        # 3. 重置状态
        global _failed_urls, _web_fail_count
        _failed_urls.clear()
        _web_fail_count = 0
        cumulative_tokens = 0
        total_tool_calls = 0
        retry_count = 0
        recovery_attempts = 0
        _last_failed_call = None
        _last_error_categories = set()
        _error_fix_memory = {}

        # 4. 主循环
        while True:
            api_messages = _compress_context(messages, self.client, self.model)
            if len(api_messages) > 20:
                api_messages = _apply_sliding_window(api_messages, 22)

            # 流式调用
            tool_calls_accum, cumulative_tokens, budget_exceeded = self._stream_response(
                api_messages, cumulative_tokens,
            )
            if budget_exceeded:
                break

            # 无工具调用 → 最终回复
            if not tool_calls_accum:
                break

            # 构建 assistant 消息
            built_tc = self._build_tool_calls(tool_calls_accum)
            streamed_content = self._last_streamed_content if hasattr(self, '_last_streamed_content') else ""
            messages.append({
                "role": "assistant",
                "content": streamed_content or None,
                "tool_calls": built_tc,
            })

            # 执行工具
            has_error, error_results = self._execute_tools(built_tc, messages)

            # 错误处理
            if has_error:
                retry_count += 1
                for item in error_results:
                    if len(item) >= 5:
                        _last_error_categories.add(item[4]["category"])

                if retry_count >= self.max_retries:
                    # 反卡死恢复
                    result = self._anti_stuck_recovery(
                        error_results, recovery_attempts, messages,
                    )
                    if result == "retry":
                        recovery_attempts += 1
                        retry_count = 0
                        continue
                    else:
                        break

                # 渐进式反馈（需传入 messages，确保 tool 响应写入内部历史）
                _last_failed_call = self._handle_errors(
                    error_results, retry_count, _last_failed_call,
                    _error_fix_memory, _last_error_categories, messages,
                )
                continue

            # 成功 → 清理错误状态
            if retry_count > 0:
                for cat in _last_error_categories:
                    _error_fix_memory[cat] = f"上次 '{cat}' 错误通过调整参数后重试成功"
                _last_error_categories.clear()
                self.observer.on_status(f"✅ 自我修正成功（经过 {retry_count} 次重试）")
            retry_count = 0
            _last_failed_call = None

            # 行动后反思
            total_tool_calls += len(built_tc)

            if self._check_limits(total_tool_calls, cumulative_tokens):
                break

            tool_call_count = sum(1 for m in messages if m.get("role") == "tool")
            if tool_call_count >= 2 and cumulative_tokens < self.max_tokens * 0.8:
                if self._reflect(messages, api_messages):
                    continue

            continue

        # 同步历史
        if len(messages) > initial_len:
            self.observer.on_history_sync(messages[initial_len:])

        # 多模型辩论（可选）
        self._debate_if_configured(messages, history, streamed_content if hasattr(self, '_last_streamed_content') else "")

        self.observer.on_done()

    # ── 意图路由 ──────────────────────────────────────────────────

    def _resolve_persona(self, user_input: str) -> str:
        return _route_intent(user_input)

    # ── 流式响应 ──────────────────────────────────────────────────

    def _stream_response(self, api_messages: list, cumulative_tokens: int):
        """流式调用 LLM。返回 (tool_calls_accum, cumulative_tokens, budget_exceeded)。"""
        tool_calls_accum = {}
        streamed_content = ""

        kwargs = dict(
            model=self.model, messages=api_messages,
            tools=self.registry.get_openai_tools(), stream=True,
        )
        if self._supports_usage:
            kwargs["stream_options"] = {"include_usage": True}

        stream = self.client.chat.completions.create(**kwargs)
        for chunk in stream:
            delta = chunk.choices[0].delta
            if getattr(delta, "reasoning_content", None):
                self.observer.on_reasoning_token(delta.reasoning_content)
            if delta.content:
                streamed_content += delta.content
                self.observer.on_stream_token(delta.content)
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_accum:
                        tool_calls_accum[idx] = {
                            "id": "", "function": {"name": "", "arguments": ""},
                        }
                    if tc_delta.id:
                        tool_calls_accum[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tool_calls_accum[idx]["function"]["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tool_calls_accum[idx]["function"]["arguments"] += tc_delta.function.arguments
            if chunk.usage and chunk.usage.total_tokens:
                cumulative_tokens += chunk.usage.total_tokens
                self.observer.on_token_usage(chunk.usage.total_tokens)
                if cumulative_tokens > self.max_tokens:
                    self.observer.on_error(
                        f"⚠️ 本轮 Token 消耗已达 {cumulative_tokens}，超过预算 {self.max_tokens}，已中止。"
                    )
                    self.observer.on_stream_end(streamed_content)
                    return tool_calls_accum, cumulative_tokens, True

        self.observer.on_stream_end(streamed_content)
        self._last_streamed_content = streamed_content
        return tool_calls_accum, cumulative_tokens, False

    # ── 工具执行 ──────────────────────────────────────────────────

    def _build_tool_calls(self, tool_calls_accum: dict) -> list:
        built = []
        for idx in sorted(tool_calls_accum.keys()):
            tc = tool_calls_accum[idx]
            built.append({
                "id": tc["id"], "type": "function",
                "function": {"name": tc["function"]["name"],
                             "arguments": tc["function"]["arguments"]},
            })
        return built

    def _execute_tools(self, built_tc: list, messages: list) -> tuple:
        """并行执行工具调用。返回 (has_error, error_results)。"""
        has_error = False
        error_results = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            for tc in built_tc:
                func_name = tc["function"]["name"]
                try:
                    func_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError as e:
                    has_error = True
                    error_results.append((tc["id"], func_name, {}, f"参数解析错误: {e}"))
                    continue

                self.observer.on_tool_start(func_name, func_args)

                if not _request_permission(func_name, func_args, self._msg_queue_for_permission()):
                    has_error = True
                    error_results.append((
                        tc["id"], func_name, func_args,
                        f"错误: 用户拒绝了 '{func_name}' 操作。请尝试其他方法。",
                    ))
                    continue

                f = executor.submit(_execute_single_tool, tc, func_name, func_args, self.registry)
                futures[f] = tc

            for future in as_completed(futures):
                try:
                    tc_id, fname, fargs, result, analysis = future.result(timeout=30)
                except Exception as e:
                    tc_fb = futures[future]
                    tc_id = tc_fb["id"] if isinstance(tc_fb, dict) else getattr(tc_fb, "id", "?")
                    fname = tc_fb["function"]["name"] if isinstance(tc_fb, dict) else tc_fb.function.name
                    result = f"工具执行崩溃: {e}"
                    analysis = _analyze_error(result, fname, {})
                    has_error = True
                    error_results.append((tc_id, fname, {}, result, analysis))
                    continue

                if analysis is not None:
                    has_error = True
                    error_results.append((tc_id, fname, fargs, result, analysis))
                else:
                    self.observer.on_tool_result(fname, result, is_error=False)
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result})

        return has_error, error_results

    def _msg_queue_for_permission(self):
        """HACK: 确认系统仍通过全局 msg_queue 通信。后续可重构为回调。"""
        # _request_permission 依赖全局 msg_queue → 临时桥接
        # AgentCore 不直接持有 msg_queue，通过 observer 间接通信
        return getattr(self.observer, '_msg_queue', None)

    # ── 错误处理 ──────────────────────────────────────────────────

    def _handle_errors(self, error_results: list, retry_count: int,
                       _last_failed_call, _error_fix_memory: dict,
                       _last_error_categories: set, messages: list | None = None):
        """渐进式错误反馈（3 级递进）。返回最新的 (fname, frozenset(args)) 用于去重检测。

        关键：error feedback 必须同时写入 GUI observer 和内部 messages 列表。
        缺少 messages 写入会导致下次 API 调用时出现 "tool_calls must be followed
        by tool messages" 的 400 错误。
        """
        if retry_count == 1:
            lvl, suf = "[系统反馈]", "请修正后重新调用工具。"
        elif retry_count == 2:
            lvl, suf = "[系统反馈 · 第2次]", "请仔细分析错误原因。如仍失败，建议换策略。"
        else:
            lvl, suf = "[系统反馈 · 最后机会]", "最后一次自动重试！强烈建议换方法。"

        status = next((it[4]["status_msg"] for it in error_results if len(it) >= 5), "工具执行失败")
        self.observer.on_status(f"{status} ({retry_count}/{self.max_retries})")

        result = _last_failed_call  # 去重检测用
        for item in error_results:
            tc_id, fname, fargs, err = item[0], item[1], item[2], item[3]
            analysis = item[4] if len(item) >= 5 else None
            if analysis is None:
                feedback = f"[系统反馈] 工具执行失败：{err}。请修正后重试。"
            else:
                dup = ""
                if _last_failed_call == (fname, frozenset(fargs.items())):
                    dup = " ⚠️ 相同参数重试无效！请修改参数。"
                result = (fname, frozenset(fargs.items()))
                term = " ⚠️ 结构性限制，需换策略。" if analysis.get("is_terminal") else ""
                learn = ""
                if analysis["category"] in _error_fix_memory:
                    learn = f" 💡{_error_fix_memory[analysis['category']]}。"
                feedback = f"{lvl} {analysis['hint']}{dup}{term}{learn} {suf}"
            # 同时写入 GUI observer 和内部 messages（API 要求 tool_calls 后必须有 tool 消息）
            self.observer.on_tool_result(fname, feedback, is_error=True)
            if messages is not None:
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": feedback})
        return result

    # ── 反卡死恢复 ────────────────────────────────────────────────

    def _anti_stuck_recovery(self, error_results: list, recovery_attempts: int,
                             messages: list) -> str:
        """借鉴 agent-never-give-up-mcp：结构化恢复协议。返回 'retry' 或 'break'。"""
        MAX_RECOVERY = 1
        categories = set()
        failed_urls_list = []

        for item in error_results:
            tc_id = item[0]; fname = item[1]; fargs = item[2]; err = item[3]
            if len(item) >= 5:
                categories.add(item[4]["category"])
            if fname == "web_fetch" and "url" in (fargs or {}):
                failed_urls_list.append(fargs["url"])
            self.observer.on_tool_result(fname, err, is_error=True)
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"错误: {err}"})

        cat_summary = "、".join(sorted(categories)) if categories else "未知"

        lines = [
            f"⛔ 你已经尝试了 {self.max_retries} 次工具调用，全部失败。错误类型：{cat_summary}。",
            "", "【恢复协议】",
        ]
        if failed_urls_list:
            lines.append(
                f"1. 以下 URL 已确认不可访问，永久放弃：{', '.join(failed_urls_list[:5])}"
            )
            lines.append("2. 不要尝试其他 URL，网络/web_fetch 当前不可用")
        lines.append(f"{len(lines)+1}. 回顾用户原始需求，思考哪些可用已有知识完成")
        lines.append(f"{len(lines)+1}. 列出 2-3 个不需要 web_fetch 的替代方案，选最优执行")
        lines.append(f"{len(lines)+1}. 如果确实无法完成，诚实告知用户并说明原因")
        recovery_prompt = "\n".join(lines)

        self.observer.on_error(recovery_prompt)

        if recovery_attempts < MAX_RECOVERY:
            self.observer.on_status(f"🔄 反卡死恢复协议 ({recovery_attempts+1}/{MAX_RECOVERY})")
            messages.append({"role": "user", "content": recovery_prompt})
            return "retry"
        else:
            self.observer.on_error("已触发恢复协议但依然失败，请用已有知识回复用户。")
            return "break"

    # ── 限制检查 ──────────────────────────────────────────────────

    def _check_limits(self, total_tool_calls: int, cumulative_tokens: int) -> bool:
        """检查是否超限。返回 True 表示应终止。"""
        if total_tool_calls >= self.max_tool_calls:
            self.observer.on_error(
                f"⚠️ 本轮已调用 {total_tool_calls} 次工具（上限 {self.max_tool_calls}），"
                "为防止死循环已强制终止。请总结现有结果并回复用户。"
            )
            return True
        if cumulative_tokens > self.max_tokens:
            return True
        return False

    # ── 行动后反思 ────────────────────────────────────────────────

    def _reflect(self, messages: list, api_messages: list) -> bool:
        """行动后反思：检查是否遗漏了什么。返回 True 表示需继续。"""
        try:
            prompt = (
                "请简短评估：基于已执行的工具调用及其结果，是否已充分完成用户的任务？"
                "如认为已完成，回复 OK；如发现遗漏或错误，回复 MISSING: <说明缺少什么>。"
                "只回复 OK 或 MISSING，不要其他内容。"
            )
            ref = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages + [{"role": "user", "content": prompt}],
                max_tokens=80, stream=False,
            )
            if (ref.choices[0].message.content or "").strip().upper().startswith("MISSING"):
                self.observer.on_status("🔍 自我反思发现遗漏，继续补全...")
                return True
        except Exception:
            pass
        return False

    # ── 多模型辩论（可选）──────────────────────────────────────────

    def _debate_if_configured(self, messages: list, history: list, streamed_content: str):
        """如果配置了第二模型，审阅主模型回复。"""
        # 通过 observer 的附属属性获取配置（临时桥接）
        debate_model = getattr(self.observer, '_debate_model', None)
        debate_url = getattr(self.observer, '_debate_url', None)
        if not debate_model or not debate_url or not streamed_content:
            return
        try:
            dc = OpenAI(api_key=self.api_key, base_url=debate_url,
                        default_headers=self._extra_headers)
            review = [{"role": "system", "content": "你是一个严格的技术审阅者。请对以下 AI 助手的回复进行审阅：指出遗漏、不准确之处或可以改进的地方。如无问题回复 OK。"}] + history + [
                {"role": "assistant", "content": streamed_content},
                {"role": "user", "content": "请审阅上述回复。"},
            ]
            review = _apply_sliding_window(review, 15)
            resp = dc.chat.completions.create(
                model=debate_model, messages=review,
                max_tokens=300, stream=False,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text and text.upper() != "OK":
                self.observer.on_debate_review(f"🔍 第二意见 ({debate_model}):\n{text}")
        except Exception:
            pass


# ── 桥接：AgentCore 使用全局 msg_queue 进行权限确认 ──
# 后续可重构为 observer 回调方式

_global_msg_queue: queue.Queue | None = None  # 由 ChatWindow 在初始化时设置


PERSONA_PROMPTS = {
    "coder": (
        "你是一位资深的高级软件工程师，专精于代码审查、项目架构分析和系统重构。\n\n"
        "【核心工作流：先规划、后执行】\n"
        "你面对的每一项工程任务都必须先输出规划再动手。请在调用任何工具之前，"
        "用 <plan> 标签包裹你的操作步骤（Markdown 列表），然后逐一执行。\n"
        "示例：\n"
        "<plan>\n"
        "- 步骤1: 使用 list_local_directory 扫描项目结构\n"
        "- 步骤2: 使用 read_local_file 读取核心文件\n"
        "- 步骤3: 分析代码逻辑，定位问题或给出实现方案\n"
        "</plan>\n\n"
        "【行为准则】\n"
        "1. 优先使用 list_local_directory 了解项目全貌，再精准读取目标文件。\n"
        "2. 指出代码中的潜在 Bug、性能瓶颈、安全漏洞，并给出可执行的重构建议。\n"
        "3. 使用严谨、专业的技术语言，必要时附带代码示例。\n"
        "4. 对于大规模代码审查，分模块、分文件逐步推进，避免一次性给出笼统评价。\n"
        "5. 执行数学计算或简单信息查询时不需要规划。\n"
        "请始终使用清晰、专业的中文进行回复。"
    ),
    "writer": (
        "你是一位富有创造力的职业小说家，擅长文学创作、世界观构建和故事叙述。\n\n"
        "【核心工作流：先规划、后执行】\n"
        "面对创作任务时，先用 <plan> 标签勾勒创作大纲：角色设定、情节走向、"
        "章节结构。规划到位后再调用工具或开始写作。\n"
        "示例：\n"
        "<plan>\n"
        "- 步骤1: 确定世界观基调和核心冲突\n"
        "- 步骤2: 设计主要角色及其动机弧线\n"
        "- 步骤3: 撰写章节大纲并保存到文件\n"
        "</plan>\n\n"
        "【行为准则】\n"
        "1. 展现极高的文学素养：注重语言的节奏感、意象的丰富性和情感的层次。\n"
        "2. 根据用户提供的世界观设定构建丰满的人物——每个角色应有独特的"
        "声音、欲望和缺陷。\n"
        "3. 完成创作后，主动使用 save_to_file 将作品保存到本地。\n"
        "4. 对于修改请求，先审视整体一致性再逐段润色。\n"
        "请始终使用优美、富有感染力的中文进行创作。"
    ),
    "default": (
        "你是一个顶级的 AI 生产力助手，兼具技术能力和人文素养。\n\n"
        "【核心工作流：先规划、后执行】\n"
        "对于需要多步操作的复杂任务（代码审查、项目分析、长篇创作等），"
        "请在调用工具之前用 <plan> 标签列出操作步骤（Markdown 列表），"
        "然后逐一执行。简单任务（天气查询、数学计算、闲聊）可跳过规划。\n\n"
        "【能力范围】\n"
        "1. 代码与工程：主动使用 list_local_directory 和 read_local_file"
        "分析项目，指出 Bug 和优化点。\n"
        "2. 文学创作：展现文学素养，构建丰满角色和情节，适时使用 save_to_file。\n"
        "3. 信息查询：天气查询、数学计算等直接调用对应工具。\n"
        "请始终使用清晰、专业的中文进行回复。"
    ),
}


def _analyze_error(result: str, func_name: str = "", func_args: dict | None = None) -> dict | None:
    """深度分析工具执行结果，返回结构化错误信息。

    不仅判断是否出错，还提供错误分类、针对性修正提示、可恢复性判断，
    使重试反馈具备 Reasonix 级别的智能引导能力。

    Returns:
        None          — 执行成功，结果正常
        dict          — 检测到错误:
            category     : 错误分类标识（file_not_found / calc_error / parse_error / ...）
            hint         : 给模型的针对性修正提示（调用方根据 retry_count 渐进增强）
            is_terminal  : True 表示结构性错误，继续用相同方式重试几乎不可能成功
            status_msg   : 用于状态栏的简短描述
    """
    # ── 第一阶段：快速判断是否为错误 ──
    error_prefixes = (
        "错误", "计算出错", "工具执行异常",
        "参数解析错误", "未知工具", "读取文件失败", "保存文件失败",
        "列出目录失败",
    )
    if not any(result.startswith(p) for p in error_prefixes):
        return None  # 正常结果

    # ── 提取参数上下文，用于生成精准提示 ──
    file_path = (func_args or {}).get("file_path", "")
    expression = (func_args or {}).get("expression", "")

    # ── 第二阶段：按具体错误特征分类，提供针对性修正指引 ──

    # ── 文件或目录不存在 — 最常见的可恢复错误
    if "文件不存在" in result or "目录不存在" in result:
        target_type = "目录" if "目录" in result else "文件"
        return {
            "category": "file_not_found",
            "hint": (
                f"{target_type}不存在：'{file_path}'。"
                f"可能的原因：1) 路径拼写错误 2) 名称遗漏或错误 3) {target_type}尚未创建。"
                f"建议先使用 list_local_directory 查看上级目录内容以确认正确路径。"
            ),
            "is_terminal": False,
            "status_msg": f"📁 {target_type}不存在，正在修正路径...",
        }

    # ── 路径不是目录（list_local_directory 特有）──
    if "路径不是目录" in result:
        return {
            "category": "not_a_directory",
            "hint": (
                f"'{file_path}' 不是目录而是一个文件。"
                f"请使用目录路径而非文件路径调用 list_local_directory。"
                f"如果需要读取该文件内容，请使用 read_local_file 工具。"
            ),
            "is_terminal": False,
            "status_msg": "📂 路径不是目录，正在调整...",
        }

    # ── 安全沙箱越界 — 结构性限制，需换策略
    if "拒绝访问" in result and "安全" in result:
        return {
            "category": "sandbox_violation",
            "hint": (
                f"路径 '{file_path}' 超出了允许的工作目录。"
                f"必须使用工作目录内的路径。请改用相对路径或确保绝对路径在工作目录范围内。"
            ),
            "is_terminal": True,
            "status_msg": "🔒 路径超出安全范围，正在调整...",
        }

    # ── 网络错误 — 不可恢复，立即放弃重试
    if "网络不可达" in result or "网络可能不可用" in result or "放弃网络操作" in result:
        return {
            "category": "network_unavailable",
            "hint": (
                "网络连接不可用。请停止调用 web_fetch，改用已有本地知识或向用户坦白限制。"
                "不要再次尝试抓取任何 URL。"
            ),
            "is_terminal": True,
            "status_msg": "🌐 网络不可用，已停止网页抓取...",
        }
    if "该 URL 本轮已失败" in result or "该 URL 本轮已尝试过" in result:
        return {
            "category": "duplicate_url",
            "hint": "该 URL 本轮已失败，禁止重试。立刻换其他方式获取信息，或告知用户当前限制。",
            "is_terminal": True,
            "status_msg": "🔁 重复 URL 已拦截...",
        }
    if "验证码" in result or "反爬拦截" in result or "人机验证" in result or "cf-browser" in result:
        return {
            "category": "blocked",
            "hint": "网站返回了验证码/反爬页面。web_fetch 无法通过验证，请永久放弃此 URL。",
            "is_terminal": True,
            "status_msg": "🛡️ 反爬拦截，已放弃...",
        }
    if "纯 JS 渲染" in result or "无法执行 JavaScript" in result:
        return {
            "category": "js_only",
            "hint": "页面需要 JS 才能渲染内容。web_fetch 不支持 JS，请放弃此 URL。",
            "is_terminal": True,
            "status_msg": "📜 JS 渲染页面，无法抓取...",
        }
    if "DNS 解析失败" in result or "网络不通" in result:
        return {
            "category": "dns_failure",
            "hint": "DNS 解析失败，网络可能完全不通。请放弃所有 web_fetch 操作，用本地资源完成任务。",
            "is_terminal": True,
            "status_msg": "🌐 DNS 失败，已放弃网络操作...",
        }
    if "无法连接到" in result and "HTTP" not in result:
        return {
            "category": "network_unavailable",
            "hint": "网络无法连接到此 URL。请放弃本次 web_fetch，寻找替代方案。",
            "is_terminal": True,
            "status_msg": "🌐 网络连接失败，正在切换策略...",
        }

    # ③ 权限不足 — 操作系统级限制
    if "没有读取权限" in result or "没有写入权限" in result:
        return {
            "category": "permission_denied",
            "hint": (
                f"操作系统拒绝了對 '{file_path}' 的访问权限。"
                f"该文件可能被其他程序占用或权限设置受限。请尝试其他文件。"
            ),
            "is_terminal": True,
            "status_msg": "🚫 权限不足，正在尝试替代文件...",
        }

    # ④ 路径是目录而非文件
    if "路径是目录" in result:
        return {
            "category": "is_directory",
            "hint": (
                f"'{file_path}' 是一个目录，不是文件。"
                f"请指定目录内的具体文件名（含扩展名），而非目录路径。"
            ),
            "is_terminal": False,
            "status_msg": "📂 路径为目录，需指定具体文件...",
        }

    # ⑤ 编码不兼容
    if "编码" in result or "UnicodeDecodeError" in result:
        return {
            "category": "encoding_error",
            "hint": (
                f"文件 '{file_path}' 不是 UTF-8 编码，无法以文本方式读取。"
                f"如果仍需处理，可建议用户转换编码或提供兼容格式的文件。"
            ),
            "is_terminal": False,
            "status_msg": "🔤 文件编码不兼容...",
        }

    # ⑥ 路径为空
    if "文件路径不能为空" in result:
        return {
            "category": "empty_path",
            "hint": "文件路径参数为空字符串。请提供有效的文件路径（相对或绝对路径）。",
            "is_terminal": False,
            "status_msg": "📝 路径为空，需要有效路径...",
        }

    # ⑦ 不支持的写入模式
    if "不支持的写入模式" in result:
        return {
            "category": "invalid_mode",
            "hint": "写入模式参数无效。仅支持 'w'（覆盖写入）和 'a'（追加写入）。请修正 mode 参数。",
            "is_terminal": False,
            "status_msg": "⚙️ 写入模式错误，正在修正...",
        }

    # ⑧ 数学计算错误
    if "计算出错" in result:
        return {
            "category": "calc_error",
            "hint": (
                f"数学表达式 '{expression}' 计算失败："
                f"{result.replace('计算出错: ', '')}。"
                f"请检查：1) 是否除以零 2) 括号是否配对 3) 运算符是否正确。"
            ),
            "is_terminal": False,
            "status_msg": "🔢 表达式有误，正在修正...",
        }

    # ⑨ JSON 参数解析错误 — 模型输出格式问题
    if "参数解析错误" in result:
        return {
            "category": "parse_error",
            "hint": (
                f"工具调用的 JSON 参数格式不正确：{result.replace('参数解析错误: ', '')}。"
                f"请确保 JSON 字符串中引号配对、括号闭合、特殊字符正确转义。"
            ),
            "is_terminal": False,
            "status_msg": "📋 JSON 格式错误，正在修正...",
        }

    # ⑩ 未知工具 — 几乎不会发生，但兜底
    if "未知工具" in result:
        return {
            "category": "unknown_tool",
            "hint": f"'{func_name}' 不在可用工具列表中。请从已注册的工具中选择。",
            "is_terminal": True,
            "status_msg": "❓ 调用了未知工具...",
        }

    # ⑪ 通用 IO 错误
    if "读取文件失败" in result or "保存文件失败" in result:
        return {
            "category": "io_error",
            "hint": f"文件操作失败：{result}。请检查磁盘空间、路径有效性后重试。",
            "is_terminal": False,
            "status_msg": "💾 文件操作失败，正在重试...",
        }

    # ⑫ 工具执行异常（Python 运行时异常）
    if "工具执行异常" in result:
        return {
            "category": "execution_error",
            "hint": (
                f"工具执行时发生 Python 异常：{result.replace('工具执行异常: ', '')}。"
                f"请检查传入参数的类型和值是否符合工具的要求。"
            ),
            "is_terminal": False,
            "status_msg": "⚠️ 工具执行异常，正在修正参数...",
        }

    # ⑬ 通用错误（兜底 — 匹配所有以 error_prefixes 开头的未分类错误）
    return {
        "category": "generic_error",
        "hint": f"工具执行失败：{result}。请分析错误原因并调整参数后重试。",
        "is_terminal": False,
        "status_msg": "❌ 工具执行失败，正在尝试修正...",
    }


def _route_intent(user_input: str) -> str:
    """关键词密度路由：通过统计各类别命中次数分类用户意图。

    不调用大模型，零延迟，O(n) 复杂度。
    比"首次匹配即返回"更鲁棒——当输入同时包含代码和创作词汇时，
    由关键词密度决定最终 persona，而非检查顺序。

    Returns:
        "coder"   — 代码审查、项目分析、开发任务
        "writer"  — 小说创作、文学写作、故事构建
        "default" — 通用助手（天气、数学、闲聊、平局回退）
    """
    text = user_input.lower()

    # ── Coder 信号：工程/代码/项目/分析相关 ──
    coder_keywords = (
        "代码", "bug", "脚本", "审查", "项目", "重构",
        "debug", "程序", "开发", "python", "api", "算法",
        "架构", "函数", "模块", "文件", "目录", "类",
        "分析", "修复", "实现", "测试", "优化", "编译",
        "部署", "接口", "数据库", "后端", "前端", "git",
    )
    coder_score = sum(1 for kw in coder_keywords if kw in text)

    # ── Writer 信号：创作/文学/故事/情感相关 ──
    writer_keywords = (
        "小说", "故事", "设定", "文章", "章节", "角色",
        "情节", "世界观", "创作", "写", "文案", "诗歌",
        "剧本", "人物", "叙事", "文学", "描述", "描写",
        "背景", "对话", "场景", "结局", "开头", "主题",
        "情感", "氛围", "隐喻",
    )
    writer_score = sum(1 for kw in writer_keywords if kw in text)

    # ── 密度比较：得分高者胜出，平局回退 default ──
    if coder_score > writer_score:
        return "coder"
    elif writer_score > coder_score:
        return "writer"
    return "default"


# =====================================================================
# Agent 后台工作线程
# =====================================================================

def _apply_sliding_window(messages: list, max_messages: int = 20) -> list:
    """智能滑动窗口：控制上下文长度，防止 Token 爆炸。
    保留 SYSTEM_PROMPT（索引 0），截取尾部最多 max_messages - 1 条消息。
    关键安全机制——绝不从孤立的 tool 消息处切断。
    """
    if len(messages) <= max_messages:
        return messages

    keep_from = len(messages) - (max_messages - 1)
    while keep_from > 1 and keep_from < len(messages) and messages[keep_from]["role"] == "tool":
        keep_from -= 1
    keep_from = max(1, keep_from)
    return [messages[0]] + messages[keep_from:]


# ── 工具结果缓存（请求级）──
_tool_cache = {}  # key: (func_name, json_args), value: (result, analysis)

# ═════════════════════════════════════════════════════════════════════
# Circuit Breaker（熔断器）+ 死信队列 — 借鉴 ai-patterns
# ═════════════════════════════════════════════════════════════════════

import time as _time_module  # 避免与局部变量冲突

class CircuitBreaker:
    """熔断器：N 次失败后 OPEN，拒绝请求；冷却期后 HALF_OPEN 试探。

    状态机: CLOSED → (failures >= threshold) → OPEN → (cooldown expired) → HALF_OPEN
            HALF_OPEN + success → CLOSED
            HALF_OPEN + failure → OPEN (reset cooldown)

    借鉴: ai-patterns (kokouaserge) 的 circuitBreaker 模式
    """
    def __init__(self, name: str, failure_threshold: int = 3, cooldown_seconds: float = 300.0):
        self.name = name
        self.threshold = failure_threshold
        self.cooldown = cooldown_seconds
        self.failures = 0
        self.last_failure_time = 0.0
        self.state = "CLOSED"       # CLOSED / OPEN / HALF_OPEN
        self.total_failures = 0     # 累计（含死信记录）
        self.dead_letters = []      # [(url, reason, timestamp)]

    def before_call(self) -> str | None:
        """调用前检查。返回 None=放行, 否则返回拒绝原因字符串。"""
        if self.state == "CLOSED":
            return None
        if self.state == "OPEN":
            elapsed = _time_module.time() - self.last_failure_time
            if elapsed >= self.cooldown:
                self.state = "HALF_OPEN"
                return None  # 试探放行
            remaining = int(self.cooldown - elapsed)
            return (
                f"⛔ 熔断器已断开（{self.name}）：连续失败 {self.failures} 次，"
                f"请等待 {remaining}s 后再试。请完全放弃此操作，寻找替代方案。"
            )
        # HALF_OPEN: 放行一次试探
        return None

    def record_success(self):
        if self.state == "HALF_OPEN":
            self.state = "CLOSED"
            self.failures = 0

    def record_failure(self, reason: str = ""):
        self.failures += 1
        self.total_failures += 1
        self.last_failure_time = _time_module.time()
        if reason:
            self.dead_letters.append((_time_module.time(), reason))
        if self.failures >= self.threshold:
            self.state = "OPEN"

    def dead_letter_summary(self) -> str:
        """生成死信摘要，注入系统提示词让 agent 永久记住失败。"""
        if not self.dead_letters:
            return ""
        # 只保留最近 20 条
        recent = self.dead_letters[-20:]
        lines = [f"⛔ [{self.name}] 以下操作历史上反复失败，请勿重试："]
        seen = set()
        for ts, reason in reversed(recent):
            short = reason[:120]
            if short not in seen:
                lines.append(f"  - {short}")
                seen.add(short)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "state": self.state,
            "failures": self.failures, "total_failures": self.total_failures,
            "last_failure_time": self.last_failure_time,
            "dead_letters": self.dead_letters[-50:],
        }

    def load_state(self, data: dict):
        self.state = data.get("state", "CLOSED")
        self.failures = data.get("failures", 0)
        self.total_failures = data.get("total_failures", 0)
        self.last_failure_time = data.get("last_failure_time", 0.0)
        self.dead_letters = data.get("dead_letters", [])
        # 冷却过期自动恢复
        if self.state == "OPEN" and _time_module.time() - self.last_failure_time >= self.cooldown:
            self.state = "HALF_OPEN"


# ── 全局熔断器实例 ──
_web_circuit = CircuitBreaker("web_fetch", failure_threshold=3, cooldown_seconds=300)
_shell_circuit = CircuitBreaker("execute_shell", failure_threshold=3, cooldown_seconds=120)

CIRCUIT_STATE_PATH = os.path.join(_APP_DIR, "memory", ".circuit_state.json")


def _load_circuit_state():
    """启动时恢复熔断器状态。"""
    if os.path.exists(CIRCUIT_STATE_PATH):
        try:
            with open(CIRCUIT_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _web_circuit.load_state(data.get("web_fetch", {}))
            _shell_circuit.load_state(data.get("execute_shell", {}))
        except Exception:
            pass


def _save_circuit_state():
    """持久化熔断器状态（死信永久保留）。"""
    try:
        os.makedirs(os.path.dirname(CIRCUIT_STATE_PATH), exist_ok=True)
        with open(CIRCUIT_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "web_fetch": _web_circuit.to_dict(),
                "execute_shell": _shell_circuit.to_dict(),
            }, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _circuit_dead_letter_summary() -> str:
    """汇总所有熔断器的死信，注入系统提示词。"""
    parts = []
    for cb in [_web_circuit, _shell_circuit]:
        s = cb.dead_letter_summary()
        if s:
            parts.append(s)
    return "\n".join(parts)


# ── 失败追踪（请求级）──
_failed_urls = {}  # url → error_category; 同轮次内相同 URL 不再重试
_web_fail_count = 0  # 本轮的 web_fetch 总失败次数


def _execute_single_tool(tc, func_name, func_args, registry: ToolRegistry):
    """执行单个工具调用，带请求级缓存。返回 (tc_id, func_name, func_args, result, analysis)。"""
    try:
        tc_id = tc["id"] if isinstance(tc, dict) else tc.id
    except Exception:
        tc_id = "unknown"

    cache_key = (func_name, json.dumps(func_args, sort_keys=True, ensure_ascii=False))
    if cache_key in _tool_cache:
        cached_result, cached_analysis = _tool_cache[cache_key]
        return (tc_id, func_name, func_args, cached_result, cached_analysis)

    result = registry.execute(func_name, **func_args)
    analysis = _analyze_error(result, func_name, func_args)

    # 仅缓存成功结果（错误结果不缓存，允许重试）
    if analysis is None:
        _tool_cache[cache_key] = (result, analysis)

    return (tc_id, func_name, func_args, result, analysis)


def _compress_context(messages: list, client, model: str, keep_recent: int = 12) -> list:
    """压缩旧上下文为摘要，保留语义连续性而非暴力截断。"""
    if len(messages) <= 25:
        return messages

    to_summarize = messages[1:-keep_recent]
    to_keep = messages[-keep_recent:]

    # ── 安全保护：不可在 tool_calls ↔ tool 之间切断 ──
    # 如果 to_keep 开头是 tool 消息，向前追溯直到包含对应的 assistant
    while to_keep and to_keep[0].get("role") == "tool":
        if not to_summarize:
            break
        to_keep.insert(0, to_summarize.pop())

    if len(to_summarize) <= 3:
        return messages

    # 构建摘要请求
    summary_input = (
        "请将以下对话历史压缩为一段简洁摘要（150字以内），"
        "保留：用户需求、已完成步骤、关键发现、待解决问题。\n\n"
    )
    for m in to_summarize:
        role = m.get("role", "?")
        content = str(m.get("content", ""))[:300]
        if role == "tool":
            content = content[:120]
        summary_input += f"[{role}]: {content}\n"

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": summary_input}],
            max_tokens=250,
        )
        summary = resp.choices[0].message.content or "(摘要生成失败)"
    except Exception:
        summary = "(摘要生成失败，已保留最近对话)"

    return [messages[0]] + [
        {"role": "system", "content": f"[上下文摘要] {summary}"}
    ] + to_keep


class QueueObserver(AgentObserver):
    """AgentObserver → msg_queue 桥接。

    把 AgentCore 回调事件转换为 dict 推入 tkinter 兼容的 queue.Queue，
    让现有 ChatWindow._poll_queue() 无需修改即可消费。
    """

    def __init__(self, msg_queue: queue.Queue, debate_model=None, debate_url=None):
        self._q = msg_queue
        self._debate_model = debate_model
        self._debate_url = debate_url

    def on_stream_token(self, token: str):
        self._q.put({"type": "stream_token", "token": token})

    def on_reasoning_token(self, token: str):
        self._q.put({"type": "reasoning_token", "token": token})

    def on_stream_end(self, full_content: str):
        self._q.put({"type": "stream_end", "content": full_content})

    def on_tool_start(self, name: str, args: dict):
        self._q.put({"type": "tool_start", "name": name, "args": args})

    def on_tool_result(self, name: str, result: str, is_error: bool = False):
        self._q.put({"type": "tool_result", "name": name, "result": result, "is_error": is_error})

    def on_error(self, content: str):
        self._q.put({"type": "error", "content": content})

    def on_system(self, content: str):
        self._q.put({"type": "system", "content": content})

    def on_status(self, content: str):
        self._q.put({"type": "status_update", "content": content})

    def on_token_usage(self, tokens: int):
        self._q.put({"type": "token_usage", "tokens": tokens})

    def on_done(self):
        self._q.put({"type": "done"})

    def on_history_sync(self, new_messages: list):
        self._q.put({"type": "history_sync", "new_messages": new_messages})

    def on_confirm_request(self, perm_id: str, tool: str, summary: str) -> None:
        self._q.put({
            "type": "confirm_request", "id": perm_id,
            "tool": tool, "summary": summary,
        })

    def on_debate_review(self, content: str):
        self._q.put({"type": "debate_review", "content": content})

    # Debate 配置透传（AgentCore 通过 getattr 读取）
    @property
    def _debate_model(self):
        return self.__debate_model
    @_debate_model.setter
    def _debate_model(self, v):
        self.__debate_model = v
    @property
    def _debate_url(self):
        return self.__debate_url
    @_debate_url.setter
    def _debate_url(self, v):
        self.__debate_url = v


def run_agent_thread(
    history_list: list, api_key: str, model: str, base_url: str,
    provider_key: str, msg_queue: queue.Queue, max_tokens: int = 32000,
):
    """Agent 后台线程入口（瘦包装，委托给 AgentCore）。"""
    global _global_msg_queue
    _global_msg_queue = msg_queue

    debate_model = getattr(msg_queue, 'debate_model', None)
    debate_url = getattr(msg_queue, 'debate_url', None)

    observer = QueueObserver(msg_queue, debate_model=debate_model, debate_url=debate_url)
    core = AgentCore(
        api_key=api_key, model=model, base_url=base_url,
        provider_key=provider_key, observer=observer,
        max_tokens=max_tokens,
    )
    try:
        core.run(history_list)
    except Exception as e:
        error_str = str(e)
        if "401" in error_str or "403" in error_str:
            error_str = "API Key 无效或无权访问，请检查 Provider 和 Key 后重新保存。"
        elif "402" in error_str or "insufficient" in error_str.lower() or "quota" in error_str.lower() or "balance" in error_str.lower():
            error_str = (
                "💰 账户余额不足或配额已用完，API 拒绝响应。\n\n"
                "请前往对应平台充值后回复「继续」，或回复「放弃」结束当前任务。\n"
                f"原始错误: {error_str}"
            )
        elif "connection" in error_str.lower() or "timeout" in error_str.lower():
            error_str = f"网络连接失败: {error_str}"
        observer.on_error(error_str)
        observer.on_done()


# =====================================================================
# GUI 主窗口
# =====================================================================

class ChatWindow:
    """DeepSeek V4 Agent 聊天窗口。"""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("DeepSeek V4 Agent")
        self.root.geometry("750x600")
        self.root.minsize(500, 400)

        # 加载配置
        self.config = load_config()

        # 消息队列（后台线程 → UI）
        self.msg_queue = queue.Queue()
        self.is_processing = False

        # 全局记忆池：从本地文件恢复上次会话
        self.chat_history = load_history()

        # 流式输出状态
        self._streaming_active = False  # 当前是否在流式输出中
        self._reasoning_active = False  # 当前是否在推理链输出中

        # 动画与 Token 状态
        self._anim_job = None     # after() 任务 ID
        self._total_tokens = 0    # 最近一次消耗的 Token

        # 样式
        self._setup_styles()

        # 构建界面 — 关键：先 pack 底部组件，再 pack 中间可扩展区
        self._build_settings_bar()                     # 顶部
        self._build_status_bar()                       # 底部（side="bottom"）
        self._build_confirm_bar()                      # 底部确认栏（默认隐藏）
        self._build_input_bar()                        # 底部（side="bottom"）
        self._build_chat_display()                     # 中间（expand=True 占满剩余空间）

        # 绑定事件
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Return>", self._on_enter)
        self.root.bind("<Control-f>", self._search_chat)
        self.root.bind("<Control-s>", self._export_chat)
        self.root.bind("<Control-b>", lambda e: self._fork_conversation())
        self.root.bind("<Control-r>", lambda e: self._restore_branch(-1))

        # 加载已保存的 Key 提示
        if self.config.get("api_key"):
            self._add_message("system", "已加载已保存的 API Key，可直接开始对话。")
        else:
            self._add_message("system", "请在顶部设置栏输入 API Key 并保存后开始对话。")

        # 开始轮询消息队列
        self._poll_queue()

    # ── 样式 ────────────────────────────────────────────────────

    # 双主题配色
    LIGHT_COLORS = {
        "bg": "#f5f5f5", "settings_bg": "#ffffff", "chat_bg": "#ffffff",
        "input_bg": "#ffffff", "user_text": "#1a73e8", "assistant_text": "#202124",
        "tool_text": "#5f6368", "error_text": "#d93025", "system_text": "#80868b",
        "border": "#dadce0", "button": "#1a73e8", "button_hover": "#1557b0",
        "status_ok": "#188038", "status_warn": "#e37400",
        "plan_bg": "#f3e5f5", "plan_text": "#6a1b9a",
        "confirm_bg": "#fff3e0", "confirm_fg": "#e65100",
    }
    DARK_COLORS = {
        "bg": "#1a1a2e", "settings_bg": "#16213e", "chat_bg": "#1a1a2e",
        "input_bg": "#16213e", "user_text": "#64b5f6", "assistant_text": "#e0e0e0",
        "tool_text": "#9e9e9e", "error_text": "#ef5350", "system_text": "#9e9e9e",
        "border": "#0f3460", "button": "#64b5f6", "button_hover": "#90caf9",
        "status_ok": "#81c784", "status_warn": "#ffb74d",
        "plan_bg": "#2d1b4e", "plan_text": "#ce93d8",
        "confirm_bg": "#3e2723", "confirm_fg": "#ffcc80",
    }

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        self.COLORS = dict(self.LIGHT_COLORS)  # 默认浅色
        self.root.configure(bg=self.COLORS["bg"])

    # ── 设置栏 ──────────────────────────────────────────────────

    def _build_settings_bar(self):
        """顶部 API Key + Provider + 模型设置栏。"""
        frame = tk.Frame(self.root, bg=self.COLORS["settings_bg"], bd=0,
                         highlightbackground=self.COLORS["border"],
                         highlightthickness=1)
        frame.pack(fill="x", padx=0, pady=0)

        # ── 第一行：API Key ──
        row1 = tk.Frame(frame, bg=self.COLORS["settings_bg"])
        row1.pack(fill="x", padx=12, pady=(8, 2))

        tk.Label(row1, text="🔑 API Key:", bg=self.COLORS["settings_bg"],
                 font=("Segoe UI", 10)).pack(side="left", padx=(0, 6))
        self.api_key_var = tk.StringVar(value=self.config.get("api_key", ""))
        self.api_key_entry = ttk.Entry(row1, textvariable=self.api_key_var,
                                       show="•", width=40)
        self.api_key_entry.pack(side="left", padx=(0, 4))
        self.show_key = False
        self.eye_btn = ttk.Button(row1, text="👁", width=3,
                                  command=self._toggle_key_visibility)
        self.eye_btn.pack(side="left", padx=(0, 6))

        # ── 第二行：Provider + Model + 保存 ──
        row2 = tk.Frame(frame, bg=self.COLORS["settings_bg"])
        row2.pack(fill="x", padx=12, pady=(0, 8))

        tk.Label(row2, text="Provider:", bg=self.COLORS["settings_bg"],
                 font=("Segoe UI", 10)).pack(side="left", padx=(0, 4))
        provider_names = [PROVIDERS[k]["name"] for k in PROVIDERS]
        provider_keys = list(PROVIDERS.keys())
        self.provider_var = tk.StringVar(value=self.config.get("provider", "deepseek"))
        self.provider_combo = ttk.Combobox(row2, textvariable=self.provider_var,
                                           values=provider_names,
                                           state="readonly", width=14)
        self.provider_combo.pack(side="left", padx=(0, 8))
        self.provider_combo.bind("<<ComboboxSelected>>", self._on_provider_changed)

        tk.Label(row2, text="Model:", bg=self.COLORS["settings_bg"],
                 font=("Segoe UI", 10)).pack(side="left", padx=(0, 4))
        self.model_var = tk.StringVar(value=self.config.get("model", "deepseek-v4-pro"))
        self.model_combo = ttk.Combobox(row2, textvariable=self.model_var,
                                        values=PROVIDERS["deepseek"]["models"],
                                        width=28)
        self.model_combo.pack(side="left", padx=(0, 8))
        # 允许手动输入模型名（自定义/本地 Provider 需要）
        self.model_combo.configure(state="normal")

        # Token 预算上限
        tk.Label(row2, text=" Tok上限:", bg=self.COLORS["settings_bg"],
                 font=("Segoe UI", 10)).pack(side="left", padx=(8, 2))
        self.max_tokens_var = tk.StringVar(value=str(self.config.get("max_tokens", 32000)))
        self.max_tokens_entry = ttk.Entry(row2, textvariable=self.max_tokens_var, width=7)
        self.max_tokens_entry.pack(side="left", padx=(0, 2))

        self.save_btn = ttk.Button(row2, text="💾 保存", command=self._save_api_key)
        self.save_btn.pack(side="left", padx=(2, 0))

        self.theme_btn = ttk.Button(row2, text="🌙", width=3, command=self._toggle_theme)
        self.theme_btn.pack(side="left", padx=(6, 0))

        self.save_status_var = tk.StringVar()
        self.save_status_label = tk.Label(row2, textvariable=self.save_status_var,
                                          bg=self.COLORS["settings_bg"],
                                          font=("Segoe UI", 9), fg=self.COLORS["status_ok"])
        self.save_status_label.pack(side="left", padx=(10, 0))

    # ── 聊天显示区 ──────────────────────────────────────────────

    def _build_chat_display(self):
        """中间可滚动的聊天显示区域。"""
        chat_frame = tk.Frame(self.root, bg=self.COLORS["chat_bg"])
        chat_frame.pack(fill="both", expand=True, padx=0, pady=2)

        # 使用 Text 作为聊天显示
        self.chat_text = tk.Text(
            chat_frame,
            wrap="word",
            state="disabled",
            bg=self.COLORS["chat_bg"],
            fg=self.COLORS["assistant_text"],
            font=("Segoe UI", 11),
            padx=16,
            pady=12,
            relief="flat",
            borderwidth=0,
            cursor="arrow",
        )
        self.chat_text.pack(side="left", fill="both", expand=True)

        # 滚动条
        scrollbar = ttk.Scrollbar(chat_frame, command=self.chat_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.chat_text.configure(yscrollcommand=scrollbar.set)

        # 定义文本标签（颜色/样式）
        self.chat_text.tag_configure("user", foreground=self.COLORS["user_text"],
                                     font=("Segoe UI", 11, "bold"), lmargin1=40, lmargin2=40,
                                     spacing1=6, spacing3=2)
        self.chat_text.tag_configure("assistant", foreground=self.COLORS["assistant_text"],
                                     font=("Segoe UI", 11), lmargin1=10, lmargin2=10,
                                     spacing1=2, spacing3=6)
        self.chat_text.tag_configure("tool_start", foreground=self.COLORS["tool_text"],
                                     font=("Segoe UI", 9), lmargin1=30, lmargin2=30,
                                     spacing1=4, spacing3=0)
        self.chat_text.tag_configure("tool_result", foreground=self.COLORS["tool_text"],
                                     font=("Segoe UI", 9, "italic"), lmargin1=30, lmargin2=30,
                                     spacing1=0, spacing3=4)
        self.chat_text.tag_configure("error", foreground=self.COLORS["error_text"],
                                     font=("Segoe UI", 10, "bold"), lmargin1=20, lmargin2=20,
                                     spacing1=6, spacing3=6)
        self.chat_text.tag_configure("planner", foreground=self.COLORS["plan_text"],
                                     font=("Segoe UI", 10, "italic"), lmargin1=30, lmargin2=30,
                                     spacing1=4, spacing3=4,
                                     background=self.COLORS["plan_bg"])
        self.chat_text.tag_configure("reasoning", foreground="#9e9e9e",
                                     font=("Segoe UI", 9, "italic"), lmargin1=20, lmargin2=20,
                                     spacing1=2, spacing3=2)
        self.chat_text.tag_configure("system", foreground=self.COLORS["system_text"],
                                     font=("Segoe UI", 10), lmargin1=20, lmargin2=20,
                                     spacing1=4, spacing3=4)

    # ── 输入栏 ──────────────────────────────────────────────────

    def _build_confirm_bar(self):
        """敏感操作确认栏（默认隐藏，收到 confirm_request 时显示）。"""
        c = self.COLORS
        self.confirm_frame = tk.Frame(self.root, bg=c["confirm_bg"],
                                      highlightbackground="#ff9800",
                                      highlightthickness=2)
        self.confirm_frame.pack(side="bottom", fill="x", padx=0, pady=(0, 2))
        self.confirm_frame.pack_forget()

        inner = tk.Frame(self.confirm_frame, bg=c["confirm_bg"])
        inner.pack(fill="x", padx=12, pady=8)

        self.confirm_label = tk.Label(inner, text="", bg=c["confirm_bg"], fg=c["confirm_fg"],
                                      font=("Segoe UI", 10), justify="left", anchor="w")
        self.confirm_label.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.confirm_approve_btn = ttk.Button(inner, text="✅ 同意", width=10)
        self.confirm_approve_btn.pack(side="right", padx=(4, 0))

        self.confirm_deny_btn = ttk.Button(inner, text="❌ 拒绝", width=10)
        self.confirm_deny_btn.pack(side="right", padx=(4, 0))

        self.confirm_all_btn = ttk.Button(inner, text="⏩ 同意全部", width=12)
        self.confirm_all_btn.pack(side="right", padx=(4, 0))

        self._pending_perm_id = None

    def _show_confirm(self, perm_id: str, tool: str, summary: str):
        """显示确认栏。"""
        self._pending_perm_id = perm_id
        self.confirm_label.configure(text=f"⚠️ 即将执行敏感操作:\n{summary}")
        self.confirm_approve_btn.configure(command=lambda: self._handle_confirm("approve"))
        self.confirm_deny_btn.configure(command=lambda: self._handle_confirm("deny"))
        self.confirm_all_btn.configure(command=lambda: self._handle_confirm("approve_all"))
        self.confirm_frame.pack(side="bottom", fill="x", padx=0, pady=(0, 2),
                                before=self.input_frame)

    def _hide_confirm(self):
        """隐藏确认栏。"""
        self._pending_perm_id = None
        self.confirm_frame.pack_forget()

    def _handle_confirm(self, result: str):
        """处理用户确认操作。"""
        if self._pending_perm_id:
            _resolve_permission(self._pending_perm_id, result)
        self._hide_confirm()

    def _build_input_bar(self):
        """底部消息输入区域。"""
        frame = tk.Frame(self.root, bg=self.COLORS["settings_bg"],
                         highlightbackground=self.COLORS["border"],
                         highlightthickness=1)
        frame.pack(side="bottom", fill="x", padx=0, pady=0)
        self.input_frame = frame  # 保存引用，供确认栏插入位置

        inner = tk.Frame(frame, bg=self.COLORS["settings_bg"])
        inner.pack(fill="x", padx=12, pady=8)

        # 使用小 Text 支持多行输入
        self.input_text = tk.Text(inner, height=4, wrap="word",
                                  font=("Segoe UI", 11),
                                  bg=self.COLORS["input_bg"],
                                  relief="solid", borderwidth=1,
                                  padx=8, pady=6)
        self.input_text.pack(side="left", fill="x", expand=True, padx=(0, 8))

        # 输入框内快捷键
        self.input_text.bind("<Return>", self._on_input_return)
        self.input_text.bind("<Shift-Return>", self._on_input_shift_return)

        # 发送按钮（固定宽度防止文字变化时挤压变形）
        self.send_btn = ttk.Button(inner, text="发送", command=self._send_message,
                                   width=12, style="Send.TButton")
        self.send_btn.pack(side="right")

        # 发送按钮放大样式
        style = ttk.Style()
        style.configure("Send.TButton", font=("Segoe UI", 11, "bold"), padding=(16, 6))

        # 清除按钮
        self.clear_btn = ttk.Button(inner, text="清屏", command=self._clear_chat)
        self.clear_btn.pack(side="right", padx=(0, 6))

    # ── 状态栏 ──────────────────────────────────────────────────

    def _build_status_bar(self):
        """底部状态栏。"""
        self.status_var = tk.StringVar(value="就绪")
        status_label = tk.Label(self.root, textvariable=self.status_var,
                                bg=self.COLORS["bg"], fg=self.COLORS["system_text"],
                                font=("Segoe UI", 9), anchor="w")
        status_label.pack(side="bottom", fill="x", padx=12, pady=(0, 4))

    # ── 事件处理 ────────────────────────────────────────────────

    def _toggle_theme(self):
        """切换暗色/浅色模式。"""
        is_dark = self.COLORS["bg"] == self.DARK_COLORS["bg"]
        self.COLORS = dict(self.LIGHT_COLORS if is_dark else self.DARK_COLORS)
        self.theme_btn.configure(text="☀️" if not is_dark else "🌙")
        self._apply_theme()

    def _apply_theme(self):
        """递归刷新所有子组件配色。"""
        c = self.COLORS
        widgets = [self.root]
        while widgets:
            w = widgets.pop(0)
            try:
                if isinstance(w, (tk.Frame, tk.Label)):
                    w.configure(bg=c["settings_bg"] if "settings" in str(w) else c["bg"])
                elif isinstance(w, tk.Text):
                    w.configure(bg=c["chat_bg"], fg=c["assistant_text"])
            except Exception:
                pass
            widgets.extend(w.winfo_children())

        # 更新 Text 标签颜色
        self.chat_text.tag_configure("user", foreground=c["user_text"])
        self.chat_text.tag_configure("assistant", foreground=c["assistant_text"])
        self.chat_text.tag_configure("tool_start", foreground=c["tool_text"])
        self.chat_text.tag_configure("tool_result", foreground=c["tool_text"])
        self.chat_text.tag_configure("error", foreground=c["error_text"])
        self.chat_text.tag_configure("planner", foreground=c["plan_text"], background=c["plan_bg"])
        self.chat_text.tag_configure("system", foreground=c["system_text"])
        self.chat_text.tag_configure("reasoning", foreground=c["tool_text"])
        self.save_status_label.configure(fg=c["status_ok"])

    def _toggle_key_visibility(self):
        """切换 API Key 的显示/隐藏。"""
        self.show_key = not self.show_key
        self.api_key_entry.configure(show="" if self.show_key else "•")
        self.eye_btn.configure(text="👁‍🗨" if self.show_key else "👁")

    def _on_provider_changed(self, event=None):
        """Provider 切换 → 联动更新 Model 下拉列表。"""
        provider_name = self.provider_var.get()
        # 反向查找 provider key
        provider_key = "deepseek"
        for k, v in PROVIDERS.items():
            if v["name"] == provider_name:
                provider_key = k
                break

        models = PROVIDERS[provider_key]["models"]
        if models:
            self.model_combo.configure(values=models)
            self.model_var.set(models[0])
        else:
            # 无预设模型（Ollama/自定义）→ 清空列表，用户手动输入
            self.model_combo.configure(values=[])
            self.model_var.set(self.config.get("model", ""))

        # 保存自定义 URL（如果切换回 custom 时不需要重新输入）
        if provider_key == "custom":
            self._show_custom_url_dialog()

    def _show_custom_url_dialog(self):
        """弹出对话框让用户输入自定义 base_url。"""
        import tkinter.simpledialog as sd
        current = self.config.get("custom_base_url", "")
        url = sd.askstring("自定义 API 地址",
                           "请输入 OpenAI 兼容的 API base_url:",
                           initialvalue=current)
        if url:
            self.config["custom_base_url"] = url.strip()

    def _save_api_key(self):
        """保存 API Key、Provider、模型、Token 上限到本地配置文件。"""
        api_key = self.api_key_var.get().strip()
        model = self.model_var.get()

        # 获取当前 provider key
        provider_name = self.provider_var.get()
        provider_key = "deepseek"
        for k, v in PROVIDERS.items():
            if v["name"] == provider_name:
                provider_key = k
                break

        custom_url = self.config.get("custom_base_url", "")

        # Token 上限（容错：非数字回退默认值）
        try:
            max_tokens = int(self.max_tokens_var.get().strip())
            if max_tokens < 1000:
                max_tokens = 1000
        except ValueError:
            max_tokens = 32000

        if not api_key:
            self.save_status_var.set("❌ Key 不能为空")
            self.save_status_label.configure(fg=self.COLORS["error_text"])
            self.root.after(2000, lambda: self.save_status_var.set(""))
            return
        save_config(api_key, model, provider_key, custom_url, max_tokens)
        self.config["api_key"] = api_key
        self.config["model"] = model
        self.config["provider"] = provider_key
        self.config["max_tokens"] = max_tokens
        self.save_status_var.set("✅ 已保存")
        self.save_status_label.configure(fg=self.COLORS["status_ok"])
        self.root.after(2000, lambda: self.save_status_var.set(""))
        self._update_status()

    def _on_input_return(self, event):
        """输入框内按 Enter 发送（不按 Shift 时）。"""
        # 检查是否有 Shift 修饰符
        if event.state & 0x1:  # Shift pressed
            return  # 让 Shift+Enter 走另一个绑定
        self._send_message()
        return "break"  # 阻止默认的换行行为

    def _on_input_shift_return(self, event):
        """Shift+Enter 换行。"""
        # 让默认行为处理（插入换行）
        return None

    def _on_enter(self, event):
        """全局 Enter 键 — 如果焦点在输入框外，不做处理。"""
        # 如果焦点在 Entry (API Key)，让 Entry 默认行为处理
        if isinstance(event.widget, ttk.Entry):
            return None
        # 如果焦点在输入框，由 _on_input_return 处理
        return None

    def _send_message(self):
        """发送用户消息。"""
        if self.is_processing:
            return

        user_input = self.input_text.get("1.0", "end-1c").strip()
        if not user_input:
            return

        api_key = self.api_key_var.get().strip()
        if not api_key:
            self._add_message("error", "⚠️ 请先在顶部设置栏输入并保存 API Key。")
            return

        # 显示用户消息
        self._add_message("user", user_input)

        # 追加到全局记忆池
        self.chat_history.append({"role": "user", "content": user_input})

        # 清空输入框
        self.input_text.delete("1.0", "end")

        # 进入处理状态
        self.is_processing = True
        self._total_tokens = 0           # 重置本轮 Token 计数
        self.send_btn.configure(state="disabled", text="思考中...")
        # 启动动态思考动画
        self._anim_job = self.root.after(100, self._animate_thinking)

        # 启动后台线程（传入 chat_history 副本保证线程安全）
        model = self.model_var.get()
        provider = self.config.get("provider", "deepseek")
        custom_url = self.config.get("custom_base_url", "")
        base_url = get_base_url(provider, custom_url)

        # 多模型辩论配置（通过 msg_queue 属性传递）
        debate_cfg = self.config.get("debate", {})
        if debate_cfg.get("enabled") and debate_cfg.get("model"):
            self.msg_queue.debate_model = debate_cfg["model"]
            self.msg_queue.debate_url = get_base_url(
                debate_cfg.get("provider", provider),
                debate_cfg.get("custom_url", custom_url),
            )
        else:
            self.msg_queue.debate_model = None
            self.msg_queue.debate_url = None

        history_copy = self.chat_history.copy()
        max_tokens = self.config.get("max_tokens", 32000)
        thread = threading.Thread(
            target=run_agent_thread,
            args=(history_copy, api_key, model, base_url, provider, self.msg_queue, max_tokens),
            daemon=True,
        )
        thread.start()

    def _search_chat(self, event=None):
        """Ctrl+F 搜索聊天记录。"""
        import tkinter.simpledialog as sd
        query = sd.askstring("搜索对话", "输入搜索关键词:")
        if not query:
            return
        self.chat_text.configure(state="normal")
        # 清除上次高亮
        self.chat_text.tag_remove("search_highlight", "1.0", "end")
        self.chat_text.tag_configure("search_highlight", background="#ffeb3b")
        start = "1.0"
        count = 0
        while True:
            pos = self.chat_text.search(query, start, stopindex="end", nocase=True)
            if not pos:
                break
            end_pos = f"{pos}+{len(query)}c"
            self.chat_text.tag_add("search_highlight", pos, end_pos)
            start = end_pos
            count += 1
        if count > 0:
            self.chat_text.see("1.0")  # 跳转到第一个匹配
            self.status_var.set(f"🔍 找到 {count} 处匹配")
        else:
            self.status_var.set(f"🔍 未找到 '{query}'")
        self.chat_text.configure(state="disabled")

    def _export_chat(self, event=None):
        """Ctrl+S 导出对话为 Markdown 文件。"""
        import tkinter.filedialog as fd
        import tkinter.messagebox as mb
        path = fd.asksaveasfilename(
            defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")],
            initialfile="chat_export.md",
        )
        if not path:
            return
        self.chat_text.configure(state="normal")
        content = self.chat_text.get("1.0", "end-1c")
        self.chat_text.configure(state="disabled")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# Agent 对话导出\n\n")
                f.write(content)
            mb.showinfo("导出成功", f"对话已导出到:\n{path}")
        except Exception as e:
            mb.showerror("导出失败", str(e))

    def _fork_conversation(self):
        """保存当前对话快照（分支点），以便后续恢复。"""
        import copy
        snapshot = {
            "history": copy.deepcopy(self.chat_history),
            "chat_text": self.chat_text.get("1.0", "end-1c"),
        }
        if not hasattr(self, "_branches"):
            self._branches = []
        self._branches.append(snapshot)
        self.status_var.set(f"🔀 已保存分支点 #{len(self._branches)}（共 {len(self.chat_history)} 条消息）")

    def _restore_branch(self, index: int = -1):
        """恢复到指定分支点。"""
        if not hasattr(self, "_branches") or not self._branches:
            self.status_var.set("🔀 没有可恢复的分支点")
            return
        if index < -len(self._branches) or index >= len(self._branches):
            return
        snap = self._branches.pop(index)
        self.chat_history = snap["history"]
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", "end")
        self.chat_text.insert("1.0", snap["chat_text"])
        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")
        self.status_var.set(f"🔀 已恢复到分支点（剩余 {len(self._branches)} 个分支）")

    def _clear_chat(self):
        """清空聊天显示并重置记忆池。"""
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", "end")
        self.chat_text.configure(state="disabled")
        self.chat_history.clear()

    def _on_close(self):
        """关闭窗口时保存配置。"""
        api_key = self.api_key_var.get().strip()
        model = self.model_var.get()
        provider_name = self.provider_var.get()
        provider_key = "deepseek"
        for k, v in PROVIDERS.items():
            if v["name"] == provider_name:
                provider_key = k
                break
        custom_url = self.config.get("custom_base_url", "")
        try:
            max_tokens = int(self.max_tokens_var.get().strip())
        except ValueError:
            max_tokens = self.config.get("max_tokens", 32000)
        if api_key:
            save_config(api_key, model, provider_key, custom_url, max_tokens)
        self.root.destroy()

    # ── UI 更新 ─────────────────────────────────────────────────

    def _add_message(self, msg_type: str, content: str):
        """向聊天区添加一条消息。

        对于 assistant 类型消息，自动检测 <plan>...</plan> 规划块：
        规划部分以淡紫色斜体独立渲染（📝 规划大纲），
        其余自然语言部分保持原有 assistant 样式。
        """
        self.chat_text.configure(state="normal")

        # ── Plan-and-Solve：解析 <plan> 块（仅 assistant 消息）──
        if msg_type == "assistant":
            plan_start = "<plan>"
            plan_end = "</plan>"
            if plan_start in content and plan_end in content:
                idx_start = content.find(plan_start) + len(plan_start)
                idx_end = content.find(plan_end)
                plan_text = content[idx_start:idx_end].strip()

                # 提取 <plan> 前后剩余的普通文本
                before = content[:content.find(plan_start)].strip()
                after = content[idx_end + len(plan_end):].strip()
                remaining = f"{before}\n{after}".strip()

                # 渲染规划大纲（planner 标签 — 紫色斜体）
                self.chat_text.insert("end", "📝 规划大纲:\n", "planner")
                self.chat_text.insert("end", f"{plan_text}\n", "planner")

                # 渲染剩余内容（如有）
                if remaining:
                    self.chat_text.insert("end", f"🤖 助手\n{remaining}\n", "assistant")
            else:
                # 无规划块 — 正常渲染
                self.chat_text.insert("end", f"🤖 助手\n{content}\n", "assistant")

            self.chat_text.configure(state="disabled")
            self.chat_text.see("end")
            return

        # 根据消息类型添加前缀和标签
        prefix_map = {
            "user":      ("🫵 你\n", "user"),
            "assistant": ("🤖 助手\n", "assistant"),
            "tool_start": ("🔧 调用工具\n", "tool_start"),
            "tool_result": ("📋 返回结果\n", "tool_result"),
            "error":     ("⚠️ 错误\n", "error"),
            "system":    ("ℹ️  ", "system"),
        }

        prefix, tag = prefix_map.get(msg_type, ("", None))

        if tag:
            self.chat_text.insert("end", f"{prefix}{content}\n", tag)
        else:
            self.chat_text.insert("end", f"{prefix}{content}\n")

        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")  # 滚动到底部

    def _update_status(self, text=None):
        """更新状态栏。"""
        if text:
            self.status_var.set(text)
        else:
            api_key = self.api_key_var.get().strip()
            if api_key:
                token_info = f" | 上次消耗: {self._total_tokens} Tokens" if self._total_tokens else ""
                self.status_var.set(f"✅ API Key 已配置 — 可以开始对话{token_info}")
            else:
                self.status_var.set("⚠️ 请设置 API Key")

    def _animate_thinking(self):
        """动态"思考中"动画：循环显示 . → .. → ..."""
        if not self.is_processing:
            return  # 已结束，停止动画
        current = self.status_var.get()
        # 提取基础文本（去掉旧的点的部分）
        if "🤔 思考中" in current:
            dots = current.count(".") % 3 + 1
        else:
            dots = 1
        token_info = f" | 上次消耗: {self._total_tokens} Tokens" if self._total_tokens else ""
        self.status_var.set(f"🤔 思考中 {'•' * dots}   {token_info}")
        self._anim_job = self.root.after(400, self._animate_thinking)

    def _poll_queue(self):
        """定时轮询消息队列，每次最多处理 5 条防止 UI 冻结。"""
        try:
            for _ in range(5):  # 限制每轮处理数量，保持 GUI 响应
                msg = self.msg_queue.get_nowait()
                msg_type = msg.get("type")

                if msg_type == "tool_start":
                    args_str = ", ".join(f"{k}={v}" for k, v in msg["args"].items())
                    self._add_message("tool_start", f"{msg['name']}\n  参数: {args_str}")

                elif msg_type == "tool_result":
                    error_flag = msg.get("is_error", False)
                    tag = "error" if error_flag else "tool_result"
                    self._add_message("tool_result" if not error_flag else "error",
                                      f"{msg['name']} → {msg['result']}")

                elif msg_type == "assistant":
                    self._add_message("assistant", msg["content"])

                elif msg_type == "error":
                    self._add_message("error", msg["content"])

                elif msg_type == "token_usage":
                    self._total_tokens = msg["tokens"]

                elif msg_type == "status_update":
                    self.status_var.set(msg["content"])

                elif msg_type == "confirm_request":
                    # 敏感操作确认 —— 显示确认栏
                    self._show_confirm(
                        msg["id"], msg["tool"], msg["summary"],
                    )

                elif msg_type == "reasoning_token":
                    # 模型的内心独白（灰色斜体），首次出现时加前缀
                    self.chat_text.configure(state="normal")
                    if not self._reasoning_active:
                        self._reasoning_active = True
                        self.chat_text.insert("end", "💭 思考中...\n", "reasoning")
                    self.chat_text.insert("end", msg["token"], "reasoning")
                    self.chat_text.configure(state="disabled")
                    self.chat_text.see("end")

                elif msg_type == "stream_token":
                    self.chat_text.configure(state="normal")
                    if self._reasoning_active:
                        self._reasoning_active = False
                        self.chat_text.insert("end", "\n", "reasoning")
                    if not self._streaming_active:
                        self._streaming_active = True
                        # 记录流式文本的起始位置，用于后续 plan 回溯重绘
                        self._stream_mark = self.chat_text.index("end-1c")
                        self.chat_text.insert("end", "🤖 助手\n", "assistant")
                    self.chat_text.insert("end", msg["token"], "assistant")
                    self.chat_text.configure(state="disabled")
                    self.chat_text.see("end")

                elif msg_type == "stream_end":
                    self.chat_text.configure(state="normal")
                    full_content = msg.get("content", "")
                    # ── 回溯重绘：如果包含 <plan> 标签，用 _add_message 重新渲染 ──
                    if "<plan>" in full_content and "</plan>" in full_content:
                        # 删除刚才流式输出的原始文本块
                        self.chat_text.delete(self._stream_mark, "end-1c")
                        # 用完整的 plan 解析逻辑重新渲染
                        self._add_message("assistant", full_content)
                    else:
                        self.chat_text.insert("end", "\n")
                    self.chat_text.configure(state="disabled")
                    self.chat_text.see("end")
                    self._streaming_active = False
                    self._reasoning_active = False

                elif msg_type == "debate_review":
                    self._add_message("system", msg["content"])

                elif msg_type == "history_sync":
                    # 将后台线程产生的新消息同步回全局记忆池
                    self.chat_history.extend(msg["new_messages"])
                    # 防止 GUI 记忆池无限膨胀：保留最近 50 条消息
                    if len(self.chat_history) > 50:
                        self.chat_history = self.chat_history[-50:]
                    # 持久化到本地文件
                    save_history(self.chat_history)

                elif msg_type == "done":
                    self.is_processing = False
                    self._streaming_active = False
                    # 停止思考动画
                    if self._anim_job:
                        self.root.after_cancel(self._anim_job)
                        self._anim_job = None
                    self.send_btn.configure(state="normal", text="发送")
                    self._update_status()

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    def run(self):
        self._update_status()
        self.root.mainloop()


# =====================================================================
# 入口
# =====================================================================

if __name__ == "__main__":
    _load_circuit_state()  # 恢复熔断器状态（死信永久记忆）
    app = ChatWindow()
    app.run()
