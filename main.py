import json
import os
import re
import signal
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

# FIX (critico): il tool-calling nativo di llama.cpp per lfm2moe ha un bug noto
# (vedi ggml-org/llama.cpp PR #23826) che produce tool_calls con argomenti JSON
# troncati/malformati, specialmente per stringhe lunghe (es. old_str di edit_file).
# Di conseguenza il fallback JSON-in-content va attivato di DEFAULT per questo
# modello, non lasciato opt-in. Puoi comunque forzarlo a "0" via env se in futuro
# usi un modello/server senza questo bug.
USE_JSON_FALLBACK = os.environ.get("USE_JSON_FALLBACK", "1") == "1"

# Soglia oltre la quale un tool result viene troncato. Aumentata rispetto
# all'originale (3000) perche' read_file su file di training reali
# (es. train.py) veniva tagliato a meta', causando poi edit_file falliti
# con "string not found" perche' il modello vedeva solo un frammento del file.
MAX_RESULT_CHARS = 12000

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
    # FIX (alta priorita'): con shell=True, un timeout su subprocess.run
    # uccide la shell ma NON i suoi processi figli (es. un training Python
    # che continua a tenere occupata la GPU). Nel log originale questo
    # spiega probabilmente le sequenze di [RESULT] vuoti dopo un run
    # lungo: la GPU restava occupata da un processo orfano e i run
    # successivi non producevano piu' output utile.
    #
    # Fix: lanciamo il comando nel proprio process group (os.setsid) cosi'
    # possiamo uccidere l'intero gruppo (shell + figli) in caso di timeout,
    # ed emettiamo un messaggio di errore ESPLICITO invece di lasciare il
    # chiamante a fissare un [RESULT] vuoto senza spiegazione.
    try:
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )
        try:
            stdout, stderr = process.communicate(timeout=600)
            return stdout + stderr
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            stdout, stderr = process.communicate()
            return (
                "Error: command timed out after 600s and was killed "
                "(including any child processes, e.g. GPU training jobs). "
                f"Partial output before kill:\n{stdout}{stderr}"
            )
    except Exception as e:
        return f"Error executing command: {e}"


def run_file(path: str) -> str:
    # FIX (media priorita'): rimosso **kwargs. program.md vieta esplicitamente
    # di passare argomenti extra a run_file, ma la firma originale li
    # accettava e ignorava silenziosamente, cosi' il modello non riceveva
    # mai un segnale di errore da cui correggersi quando sbagliava la
    # chiamata (cosa che il prompt stesso prevede possa succedere).
    # Ora una chiamata con argomenti extra solleva TypeError, catturato dal
    # blocco try/except generale in run_agent() e restituito come errore
    # esplicito al modello.
    path = os.path.expanduser(path)
    try:
        result = subprocess.run(
            ["uv", "run", path], capture_output=True, text=True, timeout=600
        )
        return result.stdout + result.stderr
    except FileNotFoundError:
        return f"Error: file '{path}' not found."
    except subprocess.TimeoutExpired:
        return f"Error: '{path}' timed out after 600s."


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
        "Never wrap the JSON in markdown fences. Do not use any other JSON "
        'schema (no "analysis"/"plan"/"commands" keys) — only {"tool": ..., '
        '"args": {...}} is understood.'
    )

MAX_MESSAGES = 40  # avoiding context overflow


def strip_thinking(text):
    if text is None:
        return text
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_json_tool_call(text):
    """Fallback parser: extract a tool call from free-form model output,
    used when native tool_calls are unavailable.

    FIX (critico): il parser originale riconosceva SOLO lo schema
    {"tool": "...", "args": {...}}. Nel log reale il modello produceva
    quasi sempre uno schema diverso ma coerente e strutturato:
    {"analysis": "...", "plan": "...", "commands": [{"command": "..."}]}.
    Quello schema veniva scartato in silenzio (nessun errore, solo il
    generico "use your tools"), quindi il modello non aveva mai un segnale
    per correggersi e ripeteva lo stesso formato per centinaia di migliaia
    di righe di log.

    Ora riconosciamo entrambi gli schemi. Lo schema "commands" viene
    tradotto nella prima call di tipo run_command, cosi' il modello ottiene
    comunque un'azione reale invece di restare bloccato.
    """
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
    if not isinstance(obj, dict):
        return None

    # Schema atteso originale.
    if "tool" in obj:
        return obj.get("tool"), obj.get("args", {})

    # Schema alternativo osservato nei log reali: {"commands": [{"command": "..."}]}.
    # Lo trattiamo come una sequenza di run_command, eseguendo solo il primo
    # per turno (coerente col resto del loop, che processa una tool call a
    # botta) cosi' il modello vede un risultato reale e puo' iterare.
    commands = obj.get("commands")
    if isinstance(commands, list) and commands:
        first = commands[0]
        if isinstance(first, dict) and "command" in first:
            return "run_command", {"command": first["command"]}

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


def trim_messages(messages, max_messages):
    """FIX (alta priorita'): il troncamento originale prendeva le ultime N
    voci di 'messages' con uno slice cieco, senza considerare i confini
    logici tra un turno assistant con tool_calls e i relativi messaggi
    role="tool" che ne riportano i risultati. Se il taglio cadeva in mezzo
    a uno di questi gruppi, la history inviata all'API risultava
    strutturalmente invalida (tool_call orfano di risposta), il che puo'
    causare risposte vuote o comportamento imprevedibile del server -
    coerente con i [RESULT] vuoti osservati nel log originale.

    Qui tronchiamo per turni logici completi: partendo dal fondo,
    includiamo un messaggio assistant insieme a TUTTI i messaggi tool che
    lo seguono immediatamente (la sua risposta), oppure lo saltiamo per
    intero se non ci sta piu' spazio.
    """
    if len(messages) <= max_messages + 1:
        return messages

    system_msg = messages[0]
    rest = messages[1:]

    # Raggruppa i messaggi in blocchi logici: un turno "user" o un turno
    # "assistant" seguito da tutti i "tool" che gli rispondono.
    blocks = []
    i = 0
    while i < len(rest):
        msg = rest[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            block = [msg]
            i += 1
            while i < len(rest) and rest[i].get("role") == "tool":
                block.append(rest[i])
                i += 1
            blocks.append(block)
        else:
            blocks.append([msg])
            i += 1

    # Prendi blocchi dalla fine finche' non superiamo il budget di messaggi.
    kept = []
    count = 0
    for block in reversed(blocks):
        if count + len(block) > max_messages:
            break
        kept = block + kept
        count += len(block)

    return [system_msg] + kept


def run_agent():
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Read program.md and start the experiment setup."},
    ]

    while True:
        trimmed = trim_messages(messages, MAX_MESSAGES)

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
        json_fallback_error = None

        # Fallback: no native tool_calls but content looks like a JSON tool call
        if not tool_calls and USE_JSON_FALLBACK:
            parsed = parse_json_tool_call(content)
            if parsed:
                json_fallback_call = parsed
            elif content and content.strip().startswith("{"):
                # FIX (critico): il testo sembra un tentativo di JSON ma non
                # ha ne' "tool" ne' "commands" riconoscibili. Prima veniva
                # ignorato in silenzio; ora lo segnaliamo esplicitamente al
                # modello cosi' puo' correggere il formato invece di
                # ripetere lo stesso schema sbagliato all'infinito.
                json_fallback_error = (
                    "Your last message looked like JSON but did not match the "
                    'expected tool-call schema {"tool": "<name>", "args": {...}}. '
                    "No action was taken."
                )

        if not tool_calls and not json_fallback_call:
            messages.append({"role": "assistant", "content": content or ""})
            print("\n[AGENT]:", content)
            if json_fallback_error:
                print(f"[ERROR] {json_fallback_error}")
                followup = (
                    json_fallback_error
                    + ' Reply with ONLY {"tool": "<tool_name>", "args": {...}}.'
                )
            else:
                followup = "Do not explain code. Use your tools to take action. What is the next tool call you need to make?"
            messages.append({"role": "user", "content": followup})
            continue

        if json_fallback_call:
            # No real tool_call ids in fallback mode: keep it simple, plain
            # user-role turns carrying the tool result back to the model.
            name, args = json_fallback_call
            messages.append({"role": "assistant", "content": content or ""})
            print(f"\n[TOOL] {name}({args})")
            if name not in available_tools:
                result = f"Error: unknown tool '{name}'."
            else:
                try:
                    result = available_tools[name](**args)
                except Exception as e:
                    result = f"Error executing tool {name}: {e}"
            truncated, was_truncated = _truncate(result)
            print(f"[RESULT] {truncated}")
            content_out = truncated
            if was_truncated:
                content_out += (
                    f"\n[...output truncated, {len(result)} total chars. "
                    "Re-read a narrower range if you need the rest.]"
                )
            messages.append(
                {
                    "role": "user",
                    "content": f"[tool_result for {name}]\n{content_out}",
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
                except json.JSONDecodeError as e:
                    # FIX (alta priorita'): errore generico sostituito con
                    # dettaglio del punto di rottura (posizione/motivo), utile
                    # dato il bug noto lfm2moe che tronca/rompe JSON di
                    # argomenti lunghi (es. old_str di edit_file su file interi).
                    print(f"\n[ERROR] Invalid JSON args: {args}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": (
                                f"Error: invalid JSON arguments ({e.msg} at "
                                f"position {e.pos}). This usually happens when "
                                "old_str/new_str or content is too long. Try a "
                                "shorter, more targeted old_str, or split the "
                                "edit into smaller steps."
                            ),
                        }
                    )
                    continue

            print(f"\n[TOOL] {name}({args})")

            if name not in available_tools:
                result = f"Error: unknown tool '{name}'."
            else:
                try:
                    result = available_tools[name](**args)
                except Exception as e:
                    result = f"Error executing tool {name}: {e}"

            truncated, was_truncated = _truncate(result)
            print(f"[RESULT] {truncated}")
            content_out = truncated
            if was_truncated:
                content_out += (
                    f"\n[...output truncated, {len(result)} total chars. "
                    "Re-read a narrower range if you need the rest.]"
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content_out,
                }
            )


def _truncate(result: str):
    """FIX (media priorita'): il troncamento a 3000 char era silenzioso.
    Su read_file(train.py) questo tagliava il file a meta' senza avviso,
    il modello proponeva poi edit_file con old_str basati su codice che non
    aveva mai visto per intero, causando "string not found in file".
    Ora usiamo una soglia piu' alta e segnaliamo sempre quando si tronca.
    """
    if result is None:
        return "", False
    if len(result) <= MAX_RESULT_CHARS:
        return result, False
    return result[:MAX_RESULT_CHARS], True


if __name__ == "__main__":
    run_agent()