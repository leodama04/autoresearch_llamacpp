import json
import os
import re
import subprocess
import urllib.error
import urllib.request

# --- Config server llama.cpp (LFM2.5-8B-A1B), stesso container su localhost ---
# Stessi nomi di env var usati in entrypoint.sh per avviare llama-server,
# cosi' client e server condividono host/porta/api-key senza doverli duplicare.
LLAMACPP_HOST = os.environ.get("LLAMACPP_HOST", "127.0.0.1")
LLAMACPP_PORT = os.environ.get("PORT", "8080")
LLAMACPP_API_KEY = os.environ.get("LLAMA_API_KEY", "local-llamacpp-key")
LLAMACPP_URL = f"http://{LLAMACPP_HOST}:{LLAMACPP_PORT}/v1/chat/completions"
MODEL_NAME = os.environ.get("LLAMACPP_MODEL_NAME", "local-llamacpp")

# Se il tool-calling nativo di llama.cpp per lfm2moe non funziona (bug noto,
# vedi ggml-org/llama.cpp PR #23826), passa a True per usare il fallback
# JSON-in-content invece dei tool_calls OpenAI-style.
USE_JSON_FALLBACK = os.environ.get("USE_JSON_FALLBACK", "0") == "1"

tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Reads the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Writes or overwrites a file with new content",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Executes a bash command and returns stdout+stderr",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to execute"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_file",
            "description": "Executes a Python file and returns stdout+stderr",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the Python file to execute"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edits a file by replacing an exact string with a new one. Use this instead of write_file when you only need to change part of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string", "description": "Exact string to find (must be unique in the file)"},
                    "new_str": {"type": "string", "description": "String to replace it with"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
]


def write_file(path: str, content: str) -> str:
    path = os.path.expanduser(path)
    try:
        with open(path, "w") as f:
            f.write(content)
        return f"File {path} written successfully."
    except FileNotFoundError:
        return f"Error: directory does not exist for path '{path}'."


def read_file(path: str) -> str:
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    try:
        with open(path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: file '{path}' not found."


def run_command(command: str) -> str:
    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, timeout=600
    )
    return result.stdout + result.stderr


def run_file(path: str, **kwargs) -> str:
    path = os.path.expanduser(path)
    try:
        result = subprocess.run(
            ["uv", "run", path], capture_output=True, text=True, timeout=600
        )
        return result.stdout + result.stderr
    except FileNotFoundError:
        return f"Error: file '{path}' not found."


def edit_file(path: str, old_str: str, new_str: str) -> str:
    path = os.path.expanduser(path)
    try:
        with open(path, "r") as f:
            content = f.read()
    except FileNotFoundError:
        return f"Error: file '{path}' not found."

    if old_str not in content:
        return "Error: string not found in file. No changes made."
    if content.count(old_str) > 1:
        return f"Error: string appears {content.count(old_str)} times, must be unique."

    new_content = content.replace(old_str, new_str, 1)
    with open(path, "w") as f:
        f.write(new_content)
    return "File edited successfully."


available_tools = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
    "run_file": run_file,
    "edit_file": edit_file,
}

# USE PROGRAM.MD AS SYSTEM_PROMPT FOR THE AGENT
# Path relativo alla working dir (uv run gira da /workspace, vedi Dockerfile/entrypoint.sh)
SYSTEM_PROMPT = open("program.md").read()

if USE_JSON_FALLBACK:
    SYSTEM_PROMPT += (
        "\n\nIMPORTANT: You do not have native tool calling. To use a tool, "
        "reply with ONLY a single JSON object on its own, no other text, in "
        'the form: {"tool": "<tool_name>", "args": {...}}. '
        "Available tools: read_file(path), write_file(path, content), "
        "run_command(command), run_file(path), edit_file(path, old_str, new_str). "
        "Never wrap the JSON in markdown fences."
    )

MAX_MESSAGES = 40  # avoiding context overflow


def strip_thinking(text):
    if text is None:
        return text
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_json_tool_call(text):
    """Fallback parser: extract a {"tool": ..., "args": {...}} object from
    free-form model output, used when native tool_calls are unavailable."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and "tool" in obj:
        return obj.get("tool"), obj.get("args", {})
    return None


def call_llamacpp(messages):
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 4096,
        "temperature": 0.3,
        "top_p": 0.95,
        "stream": False,
    }
    if not USE_JSON_FALLBACK:
        payload["tools"] = tools

    request = urllib.request.Request(
        LLAMACPP_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLAMACPP_API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def run_agent():
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Read program.md and start the experiment setup."},
    ]

    while True:
        trimmed = (
            [messages[0]] + messages[-MAX_MESSAGES:]
            if len(messages) > MAX_MESSAGES + 1
            else messages
        )

        try:
            response = call_llamacpp(trimmed)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print(f"\n[ERROR] llama.cpp server call failed: {e}")
            messages = messages[:-2] if len(messages) > 3 else messages
            continue

        message = response["choices"][0]["message"]
        content = strip_thinking(message.get("content"))
        tool_calls = message.get("tool_calls")
        json_fallback_call = None

        # Fallback: no native tool_calls but content looks like a JSON tool call
        if not tool_calls and USE_JSON_FALLBACK:
            parsed = parse_json_tool_call(content)
            if parsed:
                json_fallback_call = parsed

        if not tool_calls and not json_fallback_call:
            messages.append({"role": "assistant", "content": content or ""})
            print("\n[AGENT]:", content)
            messages.append(
                {
                    "role": "user",
                    "content": "Do not explain code. Use your tools to take action. What is the next tool call you need to make?",
                }
            )
            continue

        if json_fallback_call:
            # No real tool_call ids in fallback mode: keep it simple, plain
            # user-role turns carrying the tool result back to the model.
            name, args = json_fallback_call
            messages.append({"role": "assistant", "content": content or ""})
            print(f"\n[TOOL] {name}({args})")
            try:
                result = available_tools[name](**args)
            except Exception as e:
                result = f"Error executing tool {name}: {e}"
            result_truncated = result[:3000]
            print(f"[RESULT] {result_truncated}")
            messages.append(
                {
                    "role": "user",
                    "content": f"[tool_result for {name}]\n{result_truncated}",
                }
            )
            continue

        # Native OpenAI-style tool calling: the assistant turn must carry the
        # tool_calls array itself, and each result comes back as its own
        # role="tool" message tagged with the matching tool_call_id.
        messages.append(
            {"role": "assistant", "content": content or "", "tool_calls": tool_calls}
        )

        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            args = tool_call["function"]["arguments"]
            call_id = tool_call.get("id", name)
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    print(f"\n[ERROR] Invalid JSON args: {args}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": f"Error: invalid JSON arguments: {args}",
                        }
                    )
                    continue

            print(f"\n[TOOL] {name}({args})")

            try:
                result = available_tools[name](**args)
            except Exception as e:
                result = f"Error executing tool {name}: {e}"

            result_truncated = result[:3000]
            print(f"[RESULT] {result_truncated}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result_truncated,
                }
            )


if __name__ == "__main__":
    run_agent()