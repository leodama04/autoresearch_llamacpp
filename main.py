import json
import os
import re
import signal
import subprocess
import time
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

# FIX (critico, invariato dal giro precedente): il tool-calling nativo di
# llama.cpp per lfm2moe ha un bug noto (vedi ggml-org/llama.cpp PR #23826)
# che produce tool_calls con argomenti JSON troncati/malformati. Il fallback
# JSON-in-content resta quindi attivo di default per questo modello.
USE_JSON_FALLBACK = os.environ.get("USE_JSON_FALLBACK", "1") == "1"

# Soglia oltre la quale un tool result viene troncato (invariata dal giro precedente).
MAX_RESULT_CHARS = 12000

# Cap sulla dimensione di un singolo messaggio "grezzo" del modello (quando
# NON e' una tool call riconosciuta) prima di accodarlo alla history.
# Invariato dal giro precedente.
MAX_AGENT_CONTENT_CHARS = 4000

# Limite di retry consecutivi sulle chiamate al server llama.cpp, con
# backoff crescente. Invariato dal giro precedente.
MAX_CONSECUTIVE_HTTP_FAILURES = 8
HTTP_RETRY_BACKOFF_BASE_SECONDS = 2

# Firma testuale dell'errore noto "control character ... must be escaped"
# (vedi ggml-org/llama.cpp issue #22072, #22948). Invariato dal giro precedente.
CONTROL_CHAR_ERROR_MARKERS = ("control character", "must be escaped")

# --- Config ricerca (alphaXiv + Cloudflare Browser Rendering) ---
# Chiavi lette da .env (caricato via `docker run --env-file .env`, vedi
# run_docker.sh — main.py stesso non fa parsing di .env, si aspetta che le
# variabili siano gia' nell'ambiente del container).
ALPHAXIV_API_KEY = os.environ.get("ALPHAXIV_API_KEY", "")
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID", "")
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "")
CF_MARKDOWN_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/browser-rendering/markdown"
    if CF_ACCOUNT_ID
    else None
)

# FIX NUOVO (dopo il run del 17/09, job 15655636): write_file e' stato
# chiamato 124 volte su results.tsv, sovrascrivendolo ogni volta e
# cancellando i risultati reali gia' accumulati (in violazione della
# regola "write_file crea solo file NUOVI, mai su file esistenti" - la
# violazione testuale non bastava, serve un blocco a livello di codice).
# Estendiamo la stessa protezione a train.py: e' gia' vietato
# testualmente, ma nello stesso run sono comunque passate 2 write_file
# dirette su train.py, oltre a ~68 riscritture integrali tramite script
# Python incorporato in run_command (una scappatoia distinta, non
# bloccabile qui a livello di funzione - vedi program.md).
RESULTS_TSV_NAME = "results.tsv"
RESULTS_TSV_HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription"
PROTECTED_EXISTING_FILES = {RESULTS_TSV_NAME, "train.py"}


def _validate_results_tsv_content(content: str):
    """Ritorna None se il contenuto rispetta la struttura attesa di
    results.tsv (header esatto + righe a 5 colonne tab-separate), altrimenti
    una stringa di errore da restituire al modello. Usata solo alla PRIMA
    creazione del file (write_file su un results.tsv non ancora esistente):
    una volta creato, ogni scrittura successiva passa comunque dal blocco
    sopra, quindi qui basta assicurarsi che parta bene."""
    lines = content.splitlines()
    if not lines or lines[0].rstrip("\n") != RESULTS_TSV_HEADER:
        return (
            f"Error: results.tsv must start with exactly this header line: "
            f"{RESULTS_TSV_HEADER!r}. Got: {lines[0] if lines else '(empty)'!r}. "
            "Refusing to create it with a different structure."
        )
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 5:
            return (
                f"Error: results.tsv line {line!r} has {len(parts)} "
                "tab-separated field(s), expected exactly 5 (commit, "
                "val_bpb, memory_gb, status, description). Refusing to "
                "write malformed data."
            )
    return None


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
            "description": (
                "Writes a NEW file. Refuses to run if the file already "
                "exists AND is a protected file (results.tsv, train.py) — "
                "use edit_file for targeted changes to those, or printf via "
                "run_command to append rows to results.tsv."
            ),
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
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": (
                "Searches scientific papers on alphaXiv (arXiv-centric academic "
                "search). Returns JSON with title, id, and link for each "
                "result. Use this to find relevant literature BEFORE "
                "experimenting with train.py."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return (default 5)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_paper_content",
            "description": (
                "Fetches the full text of a specific paper from alphaXiv, "
                "given its paper id (e.g. '1706.03762', as returned by "
                "search_papers). Falls back to the abstract if the full "
                "text is unavailable. This is the ONLY reliable way to read "
                "an arXiv paper's content — do not use fetch_url_as_markdown "
                "for arxiv.org URLs, it does not work."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string", "description": "alphaXiv/arXiv paper id, e.g. '1706.03762'"}
                },
                "required": ["paper_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url_as_markdown",
            "description": (
                "Fetches an arbitrary web page and returns it as clean Markdown "
                "(via Cloudflare Browser Rendering). Use this for pages NOT "
                "covered by alphaXiv — blog posts, GitHub READMEs, docs, etc. "
                "NEVER use this for arxiv.org URLs (abstract pages or PDFs) — "
                "it cannot extract content from them and always returns "
                "empty/useless output; use get_paper_content instead for any "
                "arXiv paper."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Absolute URL to fetch (not an arxiv.org URL)"}
                },
                "required": ["url"],
            },
        },
    },
]

# Schema JSON usato per vincolare l'output del modello quando siamo in
# modalita' fallback. Aggiunti i 3 nuovi tool all'enum.
TOOL_CALL_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {
            "type": "string",
            "enum": [
                "read_file",
                "write_file",
                "run_command",
                "run_file",
                "edit_file",
                "search_papers",
                "get_paper_content",
                "fetch_url_as_markdown",
            ],
        },
        "args": {"type": "object"},
    },
    "required": ["tool", "args"],
    "additionalProperties": False,
}


def write_file(path: str, content: str) -> str:
    path_expanded = os.path.expanduser(path)
    basename = os.path.basename(path_expanded)

    # FIX NUOVO: blocco a livello di codice, non solo di prompt. Vedi
    # commento su PROTECTED_EXISTING_FILES sopra per il contesto (run del
    # 17/09: 124 sovrascritture di results.tsv, 2 di train.py).
    if basename in PROTECTED_EXISTING_FILES and os.path.exists(path_expanded):
        if basename == RESULTS_TSV_NAME:
            return (
                "Error: results.tsv already exists. write_file() will NEVER "
                "overwrite it — doing so would destroy every result recorded "
                "so far. To add a new result, use run_command with printf "
                "to APPEND a row, e.g.: printf "
                "'a1b2c3d\\t0.993200\\t44.2\\tkeep\\tyour description\\n' "
                ">> results.tsv"
            )
        return (
            f"Error: write_file() is never allowed on '{basename}' once it "
            "exists, not even to 'fix' or 'recreate' it — this includes "
            "rewriting it via a Python script run through run_command, which "
            "carries the exact same risk. Use edit_file() for targeted "
            "changes instead."
        )

    if basename == RESULTS_TSV_NAME:
        validation_error = _validate_results_tsv_content(content)
        if validation_error:
            return validation_error

    try:
        with open(path_expanded, "w") as f:
            f.write(content)
        return f"File {path_expanded} written successfully."
    except FileNotFoundError:
        return f"Error: directory does not exist for path '{path_expanded}'."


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


def search_papers(query: str, limit: int = 5) -> str:
    """Cerca paper scientifici su alphaXiv (CLI alphaxiv-py). Ritorna JSON
    con titolo/id/link per ogni risultato.
    """
    if not ALPHAXIV_API_KEY:
        return (
            "Error: ALPHAXIV_API_KEY not set. Add it to .env and make sure "
            "run_docker.sh passes it with --env-file."
        )
    try:
        # Confermato funzionante (99,8% successo nel run del 17/09): solo
        # --json, nessun --limit (non e' un flag valido per questo
        # sottocomando — vedi diagnostica CLI del 15/09).
        result = subprocess.run(
            ["alphaxiv", "search", "papers", query, "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            return f"Error: alphaxiv search failed: {result.stderr[:500]}"

        output = result.stdout or ""
        if not output.strip():
            return "No results."

        try:
            data = json.loads(output)
        except json.JSONDecodeError:
            return output

        if isinstance(data, list):
            data = data[:limit]
        elif isinstance(data, dict):
            for key in ("results", "papers", "data", "items"):
                if isinstance(data.get(key), list):
                    data[key] = data[key][:limit]
                    break

        return json.dumps(data)
    except FileNotFoundError:
        return (
            "Error: 'alphaxiv' CLI not found. Is alphaxiv-py installed? "
            "Run 'uv add alphaxiv-py' locally and rebuild/redeploy."
        )
    except subprocess.TimeoutExpired:
        return "Error: alphaxiv search timed out after 60s."
    except Exception as e:
        return f"Error searching alphaXiv: {e}"


def get_paper_content(paper_id: str) -> str:
    """Legge il testo di un paper alphaXiv dato l'id (es. '1706.03762').

    FIX (17/09): sintassi corretta confermata via `alphaxiv paper --help`
    (diagnostica CLI del pre-flight check). Non e' 'alphaxiv paper <id>
    --json' (quella sintassi ha fallito 7/7 e poi 438/438 volte con "No
    such command"): i sottocomandi reali sono 'alphaxiv paper text <id>'
    (testo integrale estratto dal PDF) e 'alphaxiv paper abstract <id>'
    (solo l'abstract). Proviamo prima 'text' (piu' completo), e se non
    produce output usiamo 'abstract' come fallback — l'estrazione del testo
    da PDF puo' fallire per singoli paper anche quando l'abstract e'
    comunque disponibile. Nessuno dei due sottocomandi ha un flag --json
    confermato negli --help visti finora, quindi ritorniamo l'output
    testuale cosi' com'e' (va bene: il chiamante vuole solo leggere testo,
    non parsare struttura).
    """
    if not ALPHAXIV_API_KEY:
        return (
            "Error: ALPHAXIV_API_KEY not set. Add it to .env and make sure "
            "run_docker.sh passes it with --env-file."
        )

    last_error = None
    for subcommand in ("text", "abstract"):
        try:
            result = subprocess.run(
                ["alphaxiv", "paper", subcommand, paper_id],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout
            last_error = result.stderr[:500] or f"empty output from '{subcommand}'"
        except FileNotFoundError:
            return (
                "Error: 'alphaxiv' CLI not found. Is alphaxiv-py installed? "
                "Run 'uv add alphaxiv-py' locally and rebuild/redeploy."
            )
        except subprocess.TimeoutExpired:
            last_error = f"'{subcommand}' timed out after 60s"
        except Exception as e:
            last_error = str(e)

    return (
        f"Error: alphaxiv paper fetch failed for id '{paper_id}' (tried "
        f"'text' then 'abstract'): {last_error}"
    )


def fetch_url_as_markdown(url: str) -> str:
    """Scarica una pagina web e la restituisce in Markdown pulito, tramite
    la Browser Rendering API di Cloudflare. Per pagine NON coperte da
    alphaXiv (blog, README GitHub, documentazione).

    FIX (17/09): bloccato esplicitamente per arxiv.org. Nel run del 17/09,
    tutte le 112 chiamate su questo dominio (pagine /abs/ e PDF diretti)
    hanno restituito contenuto vuoto o solo '---' — Cloudflare non riesce
    a estrarre testo leggibile ne' dalle pagine /abs/ (probabilmente troppo
    dinamiche) ne' dai PDF (nessun DOM testuale da convertire). Blocchiamo
    qui a livello di codice, con un messaggio che reindirizza a
    get_paper_content, invece di continuare a sprecare chiamate su un
    dominio per cui questo tool non funziona mai.
    """
    if "arxiv.org" in url.lower():
        return (
            "Error: fetch_url_as_markdown does not work for arxiv.org URLs "
            "(Cloudflare cannot extract readable content from arXiv's "
            "abstract pages or PDFs — this always returns empty output). "
            "Use get_paper_content(paper_id) instead, with just the paper "
            "id (e.g. '1706.03762' extracted from the URL)."
        )
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        return (
            "Error: CF_ACCOUNT_ID / CF_API_TOKEN not set. Add them to .env "
            "and make sure run_docker.sh passes them with --env-file."
        )
    try:
        request = urllib.request.Request(
            CF_MARKDOWN_URL,
            data=json.dumps({"url": url}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {CF_API_TOKEN}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
        if not data.get("success"):
            return f"Error: Cloudflare API returned failure: {data.get('errors')}"
        return data.get("result", "")
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        return f"Error: HTTP {e.code} fetching {url}. {body}"
    except Exception as e:
        return f"Error fetching {url}: {e}"


available_tools = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
    "run_file": run_file,
    "edit_file": edit_file,
    "search_papers": search_papers,
    "get_paper_content": get_paper_content,
    "fetch_url_as_markdown": fetch_url_as_markdown,
}

# USE PROGRAM.MD AS SYSTEM_PROMPT FOR THE AGENT
SYSTEM_PROMPT = open("program.md").read()

if USE_JSON_FALLBACK:
    SYSTEM_PROMPT += (
        "\n\nIMPORTANT: You do not have native tool calling. To use a tool, "
        "reply with ONLY a single JSON object on its own, no other text, in "
        'the form: {"tool": "<tool_name>", "args": {...}}. '
        "Available tools: read_file(path), write_file(path, content), "
        "run_command(command), run_file(path), edit_file(path, old_str, new_str), "
        "search_papers(query, limit), get_paper_content(paper_id), "
        "fetch_url_as_markdown(url). "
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
    """Fallback parser: invariato dal giro precedente."""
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

    if "tool" in obj:
        return obj.get("tool"), obj.get("args", {})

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
    else:
        payload["response_format"] = {
            "type": "json_object",
            "schema": TOOL_CALL_JSON_SCHEMA,
        }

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


def print_startup_diagnostics():
    """Invariato dal giro precedente, con l'aggiunta dello stato delle
    chiavi di ricerca (senza mai stampare i valori delle chiavi stesse)."""
    print(f"[CONFIG] USE_JSON_FALLBACK={USE_JSON_FALLBACK}")
    print(f"[CONFIG] LLAMACPP_URL={LLAMACPP_URL}")
    print(f"[CONFIG] MODEL_NAME={MODEL_NAME}")
    print(f"[CONFIG] ALPHAXIV_API_KEY set: {bool(ALPHAXIV_API_KEY)}")
    print(f"[CONFIG] CF_ACCOUNT_ID set: {bool(CF_ACCOUNT_ID)}")
    print(f"[CONFIG] CF_API_TOKEN set: {bool(CF_API_TOKEN)}")

    props_url = f"http://{LLAMACPP_HOST}:{LLAMACPP_PORT}/props"
    try:
        request = urllib.request.Request(
            props_url,
            headers={"Authorization": f"Bearer {LLAMACPP_API_KEY}"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        interesting_keys = ("build_info", "model_path", "n_ctx", "default_generation_settings")
        summary = {k: data[k] for k in interesting_keys if k in data}
        print(f"[CONFIG] llama.cpp /props: {json.dumps(summary, indent=2)[:1500]}")
    except Exception as e:
        print(
            f"[CONFIG] Could not fetch server /props for diagnostics: {e}. "
            "Controlla manualmente 'llama-server --version' o llamacpp-server.log "
            "per la build in uso (utile per issue note tipo ggml-org/llama.cpp "
            "#22072, #22948 sul parsing dei tool call)."
        )


def trim_messages(messages, max_messages):
    """Tronca per turni logici completi. Invariato dal giro precedente."""
    if len(messages) <= max_messages + 1:
        return messages

    system_msg = messages[0]
    rest = messages[1:]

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

    kept = []
    count = 0
    for block in reversed(blocks):
        if count + len(block) > max_messages:
            break
        kept = block + kept
        count += len(block)

    return [system_msg] + kept


def _truncate(result: str, limit: int = MAX_RESULT_CHARS):
    if result is None:
        return "", False
    if len(result) <= limit:
        return result, False
    return result[:limit], True


def run_agent():
    print_startup_diagnostics()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Read program.md and start the experiment setup."},
    ]
    consecutive_http_failures = 0

    while True:
        trimmed = trim_messages(messages, MAX_MESSAGES)

        try:
            response = call_llamacpp(trimmed)
            consecutive_http_failures = 0
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            consecutive_http_failures += 1

            body = ""
            if isinstance(e, urllib.error.HTTPError):
                try:
                    body = e.read().decode("utf-8", errors="replace")[:2000]
                except Exception:
                    body = "<could not read response body>"
            print(
                f"\n[ERROR] llama.cpp server call failed "
                f"(consecutive failure {consecutive_http_failures}/"
                f"{MAX_CONSECUTIVE_HTTP_FAILURES}): {e}"
                + (f"\n[ERROR] Response body: {body}" if body else "")
            )

            if consecutive_http_failures >= MAX_CONSECUTIVE_HTTP_FAILURES:
                print(
                    f"\n[FATAL] {consecutive_http_failures} chiamate consecutive "
                    "al server llama.cpp sono fallite. Interrompo il loop invece "
                    "di continuare a martellare il server all'infinito. "
                    "Controlla llamacpp-server.log e il corpo dell'errore sopra "
                    "per la causa (context troppo lungo? server crashato?)."
                )
                raise SystemExit(1)

            body_lower = body.lower()
            is_control_char_error = all(
                marker in body_lower for marker in CONTROL_CHAR_ERROR_MARKERS
            )
            if is_control_char_error:
                print(
                    "[HINT] Rilevato l'errore noto 'control character must be "
                    "escaped' — inietto un suggerimento correttivo invece di "
                    "troncare la history alla cieca."
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "SYSTEM NOTICE: your last tool call was rejected by "
                            "the server because a JSON string argument contained "
                            "a literal line break or control character instead of "
                            "an escaped one. When an argument spans multiple "
                            "lines (code for edit_file/write_file, or a "
                            "multi-line shell command for run_command), you MUST "
                            "escape line breaks as \\n (backslash + the letter "
                            "n) and tabs as \\t — never a real line break or tab "
                            "character. Retry the same action now with "
                            "correctly escaped arguments."
                        ),
                    }
                )
            else:
                messages = messages[:-2] if len(messages) > 3 else messages

            time.sleep(HTTP_RETRY_BACKOFF_BASE_SECONDS * consecutive_http_failures)
            continue

        message = response["choices"][0]["message"]
        content = strip_thinking(message.get("content"))
        tool_calls = message.get("tool_calls")
        json_fallback_call = None
        json_fallback_error = None

        if content and len(content) > MAX_AGENT_CONTENT_CHARS:
            print(
                f"\n[WARN] Model output truncated: {len(content)} chars "
                f"exceeds cap of {MAX_AGENT_CONTENT_CHARS} (possible "
                "repetition/degeneration)."
            )
            content = content[:MAX_AGENT_CONTENT_CHARS] + "\n[...truncated by harness...]"

        if not tool_calls and USE_JSON_FALLBACK:
            parsed = parse_json_tool_call(content)
            if parsed:
                json_fallback_call = parsed
            elif content and content.strip().startswith("{"):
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
                    print(f"\n[ERROR] Invalid JSON args: {args}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": (
                                f"Error: invalid JSON arguments ({e.msg} at "
                                f"position {e.pos}). This usually happens when "
                                "old_str/new_str or content is too long, or "
                                "contains an unescaped line break. Escape line "
                                "breaks as \\n. Try a shorter, more targeted "
                                "old_str, or split the edit into smaller steps."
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


if __name__ == "__main__":
    run_agent()