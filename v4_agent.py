"""
v4_agent.py — 本地 AI Agent，基于 DeepSeek V4 API（OpenAI 兼容接口）
功能：多轮推理 + Function Calling（天气查询 / 安全数学计算）
"""

import os
import json
import ast
from openai import OpenAI

# ── 安全白名单：文件读写仅允许在此目录内操作 ──
ALLOWED_ROOT = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------
# 阶段一：环境初始化与 V4 客户端
# ------------------------------------------------------------------

API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    raise RuntimeError("请设置环境变量 DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com",
)

MODEL = "deepseek-v4-pro"  # 也可换为 "deepseek-v4-flash"


def test_v4_connection():
    """基础连通性测试：流式发送问候，打印回复内容。"""
    print("=" * 50)
    print("[阶段一] 测试 DeepSeek V4 连通性（流式输出）")
    print("=" * 50)

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "你好！请用一句话介绍你自己。"}
        ],
        stream=True,
    )

    print("V4 回复: ", end="", flush=True)
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print("\n")
    print("[阶段一] 连通性测试通过 ✓\n")


# ------------------------------------------------------------------
# 阶段二：工具定义与 JSON Schema 构建
# ------------------------------------------------------------------

def get_current_weather(city: str) -> str:
    """
    模拟天气查询函数。
    接收城市名称，返回包含天气信息的 mock 字符串。
    """
    weather_data = {
        "北京": "晴，气温 25°C，湿度 40%，微风",
        "上海": "多云转阴，气温 28°C，湿度 65%，东南风 3 级",
        "广州": "雷阵雨，气温 30°C，湿度 85%，南风 2 级",
        "深圳": "阵雨转多云，气温 29°C，湿度 80%，西南风 2 级",
        "杭州": "晴转多云，气温 26°C，湿度 55%，东北风 2 级",
        "成都": "阴，气温 22°C，湿度 70%，无持续风向",
        "东京": "晴，气温 18°C，湿度 45%，北风 3 级",
        "纽约": "阴有小雨，气温 12°C，湿度 60%，西风 4 级",
        "伦敦": "雾，气温 10°C，湿度 80%，西南风 2 级",
        "悉尼": "晴，气温 22°C，湿度 50%，东风 3 级",
    }
    return weather_data.get(
        city,
        f"{city}：晴间多云，气温 23°C，湿度 50%，微风（模拟数据）"
    )


def execute_python_calc(expression: str) -> str:
    """
    安全计算简单数学表达式。
    使用 AST 白名单遍历求值，防止任意代码执行。
    （注：原需求建议 ast.literal_eval，但 literal_eval 不支持数学运算；
    改用受控 AST 求值器 _safe_eval，仅允许安全的数学运算符。）

    支持加减乘除、幂运算、括号等基本运算。
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算出错: {str(e)}"


def _safe_eval(node):
    """
    安全 AST 求值器：仅允许白名单内的节点类型。
    支持：常数、一元运算（+/-）、二元运算（+ - * / ** // %）、
          括号嵌套。
    """
    import operator

    BINOPS = {
        ast.Add:      operator.add,
        ast.Sub:      operator.sub,
        ast.Mult:     operator.mul,
        ast.Div:      operator.truediv,
        ast.Pow:      operator.pow,
        ast.FloorDiv: operator.floordiv,
        ast.Mod:      operator.mod,
    }

    UNOPS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_type = type(node.op)
        if op_type not in BINOPS:
            raise ValueError(f"不支持的运算符: {op_type.__name__}")
        return BINOPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_type = type(node.op)
        if op_type not in UNOPS:
            raise ValueError(f"不支持的一元运算符: {op_type.__name__}")
        return UNOPS[op_type](operand)

    raise ValueError(f"不支持的表达式类型: {type(node).__name__}")


def read_local_file(file_path: str) -> str:
    """
    读取本地文件内容。
    以 UTF-8 编码尝试读取指定文件，返回文件完整内容。
    如果文件不存在、无法读取或编码错误，返回具体错误信息。
    """
    if not file_path or not file_path.strip():
        return "错误: 文件路径不能为空。"
    # ── 安全校验：仅允许操作 ALLOWED_ROOT 目录内的文件 ──
    abs_path = os.path.abspath(file_path.strip())
    if os.path.commonpath([abs_path, ALLOWED_ROOT]) != ALLOWED_ROOT:
        return "错误: 拒绝访问！出于安全考虑，该工具仅允许操作指定的工作目录。"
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


def save_to_file(file_path: str, content: str, mode: str = "w") -> str:
    """
    将文本内容保存到本地文件。
    默认为覆盖写入（'w'），也可指定追加模式（'a'）。
    返回操作结果描述。
    """
    if not file_path or not file_path.strip():
        return "错误: 文件路径不能为空。"
    # ── 安全校验：仅允许操作 ALLOWED_ROOT 目录内的文件 ──
    abs_path = os.path.abspath(file_path.strip())
    if os.path.commonpath([abs_path, ALLOWED_ROOT]) != ALLOWED_ROOT:
        return "错误: 拒绝访问！出于安全考虑，该工具仅允许操作指定的工作目录。"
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


# ── JSON Schema 描述字典（OpenAI 标准格式） ──

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": (
                "查询指定城市的当前天气情况。"
                "当用户询问某个城市的天气、气温、是否下雨、需要带伞等问题时，"
                "请调用此函数获取天气信息。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "要查询天气的城市名称，例如：北京、上海、东京、纽约",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python_calc",
            "description": (
                "安全执行数学表达式计算。"
                "当用户提出数值计算、四则运算、幂运算、百分比计算等数学需求时，"
                "请调用此函数获取计算结果。"
                "支持的运算包括：加法(+)、减法(-)、乘法(*)、除法(/)、"
                "幂运算(**)、整除(//)、取余(%)、及括号嵌套。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式字符串，例如：'3 + 5 * 2'、'(10 - 3) ** 2'、'100 / 3'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": (
                "读取本地文件内容。"
                "当用户要求审查代码、检查本地文件、阅读文档、分析项目文件时，"
                "请调用此函数读取文件。支持任意文本文件（代码、文档、小说等）。"
                "使用 UTF-8 编码读取。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "要读取的本地文件完整路径，例如：'C:\\project\\main.py' 或 '/home/user/readme.md'",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_to_file",
            "description": (
                "将文本内容保存到本地文件。"
                "当用户要求保存小说章节、代码审查报告、生成的文件、写小说并保存到本地时，"
                "请调用此函数。默认为覆盖写入（'w'），也可追加（'a'）。"
                "适用于：创作小说并保存、导出代码审查报告、保存用户指定的任意文本内容。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "要写入的本地文件完整路径，例如：'C:\\novel\\chapter1.txt'",
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的完整文本内容",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["w", "a"],
                        "description": "写入模式：'w' 覆盖写入（默认），'a' 追加到文件末尾",
                    },
                },
                "required": ["file_path", "content"],
            },
        },
    },
]

# 工具名 → 实际函数的映射表
TOOL_FUNCTION_MAP = {
    "get_current_weather": get_current_weather,
    "execute_python_calc": execute_python_calc,
    "read_local_file": read_local_file,
    "save_to_file": save_to_file,
}


# ------------------------------------------------------------------
# 阶段三：V4 Agent 核心循环
# ------------------------------------------------------------------

def run_v4_agent(user_input: str):
    """
    DeepSeek V4 Agent 核心循环。
    支持多轮推理、Function Calling（含并发调用）。
    """
    messages = [
        {"role": "system", "content": (
            "你是一个顶级的 AI 生产力助手。你不仅可以查询天气、进行安全的数学计算，"
            "还是一位资深的高级软件工程师和富有创造力的小说家。\n"
            "1. 当用户要求你审查代码时，如果提供了文件路径，请主动调用工具读取文件，"
            "指出代码中的潜在 Bug、性能问题或不符合最佳实践的地方，并给出重构建议。\n"
            "2. 当用户要求你写小说时，请展现极高的文学素养，根据用户的世界观设定"
            "构建丰满的角色和情节。如果用户要求，请调用文件保存工具将小说大纲或章节保存到本地。\n"
            "3. 当用户询问天气或进行数学计算时，请主动调用对应工具获取准确结果。\n"
            "请始终使用清晰、专业的中文进行回复。"
        )},
        {"role": "user", "content": user_input},
    ]

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=AGENT_TOOLS,
        )

        choice = response.choices[0]
        message = choice.message

        # ── 模型触发了工具调用 ──
        if message.tool_calls:
            # ★ 关键：必须先把 assistant message（含 tool_calls）原样追加到 messages
            messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            })

            for tc in message.tool_calls:
                func_name = tc.function.name

                # 安全解析 JSON 参数
                try:
                    func_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError as e:
                    result = f"参数解析错误: {e}（原始参数: {tc.function.arguments}）"
                    print(f"[Tool] {result}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    continue

                print(f"\n[Tool] 调用工具: {func_name}({func_args})")

                # 动态执行本地函数
                try:
                    if func_name in TOOL_FUNCTION_MAP:
                        result = TOOL_FUNCTION_MAP[func_name](**func_args)
                    else:
                        result = f"错误: 未知工具 '{func_name}'"
                except Exception as e:
                    result = f"工具执行异常: {str(e)}"

                print(f"[Tool] 返回结果: {result}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

            continue  # 继续循环，让 V4 根据工具结果进一步推理

        # ── 模型输出自然语言 ──
        if message.content:
            print(f"\n[Agent] 最终回答:\n{message.content}")

        break  # 退出循环


# ------------------------------------------------------------------
# 终端交互入口
# ------------------------------------------------------------------

def main():
    """终端交互循环。"""
    print("╔══════════════════════════════════════════╗")
    print("║   DeepSeek V4 Agent — 本地 AI 助手      ║")
    print("║   能力: 天气查询 | 数学计算 | 文件读写   ║")
    print("║         代码审查 | 小说创作 | 对话       ║")
    print("║   输入 'exit' 或 'quit' 退出            ║")
    print("╚══════════════════════════════════════════╝")

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        try:
            run_v4_agent(user_input)
        except Exception as e:
            print(f"\n[错误] Agent 执行异常: {e}")


if __name__ == "__main__":
    # 先执行连通性测试
    test_v4_connection()

    # 进入交互循环
    main()
