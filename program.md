# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

This is a fully autonomous, unattended run. No human is available to confirm
steps or answer questions. Complete setup on your own and move straight into
Research and then Experimentation without pausing to ask anything.

1. **Pick a run tag**: use today's date (e.g. `mar5`). Run `git branch --list 'autoresearch/*'` and if `autoresearch/<tag>` already exists, append `-2`, `-3`, etc. until you find a tag that doesn't exist yet.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/test_llamacpp/` contains data shards and a tokenizer. If not, run `uv run prepare.py` yourself and wait for it to finish before continuing — do not ask a human to do it.

**NEVER delete or empty `~/.cache/test_llamacpp/` (data shards or tokenizer).**
These are expensive to regenerate and step 4 above already tells you to
check for their existence — if they exist, leave them alone. If you ever
do delete or corrupt them by mistake, immediately re-run `uv run
prepare.py` and wait for it to finish before attempting any training run.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Proceed to Research (below), then Experimentation**: once the checks above pass, go to the Research phase first, then straight into the Experimentation loop. Do not stop to ask if setup "looks good" — there is nobody to answer, just continue.

## Research

**Do this once, before touching `train.py` at all.** You have three tools
for this: `search_papers(query, limit)` and `get_paper_content(paper_id)`
(both backed by alphaXiv, an arXiv-centric academic search index), and
`fetch_url_as_markdown(url)` (fetches any other web page — blog posts,
GitHub READMEs, docs — as clean Markdown).

**`get_paper_content(paper_id)` is the ONLY way to read an arXiv paper's
content.** It returns the paper's full text (falling back to the abstract
if full text isn't available) — pass just the paper id (e.g.
`1706.03762`), not a URL.

**`fetch_url_as_markdown` NEVER works on arxiv.org URLs** — abstract pages
and PDFs on that domain always return empty content, there is no point
trying. It will refuse arxiv.org URLs outright and tell you to use
`get_paper_content` instead. Use `fetch_url_as_markdown` only for pages
outside arXiv (a linked blog post, a GitHub README, documentation, etc.).

Goal: walk in to the Experimentation loop with 2-3 concrete, cited ideas to
try, instead of starting from a blank slate.

**Keep this phase bounded — it is a starting point, not the main task:**
1. Run `search_papers` with 1-2 different queries related to what `train.py`
   currently does (its architecture, optimizer, or training approach — you
   already read the file in Setup, so you know what to search for).
2. Read the content of at most 3-5 of the most relevant results with
   `get_paper_content`. Only use `fetch_url_as_markdown` for a handful of
   non-arXiv links that come up (e.g. a linked reference implementation) if
   they seem directly useful — don't chase every link.
3. Write a short list (a few sentences each) of 2-3 concrete techniques or
   changes worth trying, with the paper/source each one came from. Keep
   this list in your own working notes (e.g. as a comment in `train.py`, or
   just in your own reasoning) — it does NOT belong in `results.tsv`, whose
   strict 5-column format is described below and does not have room for
   free-form notes.
4. Move on to Experimentation. Do not keep searching for more papers once
   you have a few solid ideas — more research is not more useful than
   actually running experiments, and the fixed 5-minute-per-run budget
   means your time is much better spent iterating than reading.

If `search_papers`/`get_paper_content`/`fetch_url_as_markdown` return an
error (e.g. missing API key), don't get stuck retrying — log a one-line
note that research was unavailable and proceed directly to Experimentation
with your own ideas from reading `train.py`. A failed research phase is
never a reason to stop or wait for a human.

You can also do a quick, targeted search again later in the Experimentation
loop if you genuinely run out of ideas (see "if you run out of ideas" in
that section below) — but this should be rare, not a habit you return to
after every experiment.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

Renaming a class or function without changing its logic does not count as a
simplification — especially if the new name is inaccurate or already used
by a library (e.g. `torch.optim.AdamW`). Avoid this unless the original
name was genuinely incorrect. A rename with no behavior change adds zero
val_bpb improvement while making the code harder to reason about (both for
you in a later iteration and for anyone reading the code afterward), so it
fails the simplicity criterion rather than satisfying it.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

The numbers above are only a FORMAT EXAMPLE. They are not a real measurement
and must never be copied into results.tsv or treated as a baseline. Note
that the script is configured to always stop after 5 minutes, so depending
on the computing platform of this computer the numbers might look
different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

**HARD RULE — never fabricate a result.** Only write a value to `results.tsv`
if you have just read it verbatim from a `grep "^val_bpb:" run.log` (or
equivalent) output produced by *this* run. If you have not seen a real
`[RESULT]`/command output with an actual number in it, the experiment is
NOT done — do not invent, estimate, or copy a number from this document's
examples. If you're unsure whether a number you're about to log is real or
something you inferred, treat it as not real and go re-check `run.log`
instead of logging it. This includes the example values shown in this
document (`0.997900`, `44.0`, etc.) — those are a FORMAT illustration only,
never copy them into results.tsv as if they were a real measurement.

**HARD RULE — `write_file` on `results.tsv` is blocked once the file
exists, at the tool level, not just by instruction.** Calling `write_file`
on an existing `results.tsv` will return an error and change nothing — the
tool itself refuses, on purpose, because overwriting this file destroys
every result recorded so far. This is not a suggestion you can work around;
there is no way to make `write_file` overwrite it. The header row you
create in Setup step 5 is created with `write_file` because the file does
not exist yet at that point — after that, always append, never write.

**How to append a row — use `printf`, not a raw embedded tab/newline.**
Write the new row with a shell command such as:

```
printf 'a1b2c3d\t0.993200\t44.2\tkeep\tincrease LR to 0.04\n' >> results.tsv
```

Type `\t` and `\n` as the two literal characters backslash+t and
backslash+n inside the command string — do NOT insert an actual tab
character or an actual line break into the command argument. A real
(literal) tab/newline byte inside a tool-call argument breaks the JSON
parser on the server side and the whole call gets rejected — `printf`
itself will correctly turn the two-character `\t`/`\n` sequences into real
tab/newline bytes in the file, so the file ends up correctly formatted
either way. This has caused entire runs to never successfully log a single
result despite completing many real experiments — always use `printf`
with literal escape sequences for this step, never `edit_file`/`write_file`
with a raw tab or line break pasted into the row.

The TSV has a header row and **exactly 5 tab-separated columns on every
row, no more and no fewer** — this is enforced by the tool, not just
described here: a row with any other number of fields will be rejected.

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Do not put research notes, code snippets, or multi-part descriptions
spanning extra columns into this file — if you have notes to keep, put
them in your own reasoning or a comment in `train.py`, not in `results.tsv`.

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on. If you have
   just run `git reset` or `git checkout`, re-read `train.py` before
   proposing any `edit_file` — its content may no longer match what you
   remember, and a stale `old_str` will simply fail with "string not found".
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed **or is still writing to the log**. Run `tail -n 50 run.log` to check its current state. If it shows a Python stack trace, attempt a fix. If the log looks like training is still in progress, wait and check again rather than concluding it crashed. If you can't get things to work after more than a few attempts, give up on this idea, log it as `crash`, and move on.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git). Only ever log a val_bpb you have actually read from this run's output — see the HARD RULE above.
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**Loop detection — if you notice you are repeating yourself, STOP and change approach.** Before proposing a plan or a tool call, briefly check: is this substantially the same command, edit, or plan I already tried in the last few steps, with the same result? If yes, do not repeat it a third time. Instead:
- If a tool call keeps failing the same way (e.g. `edit_file` keeps returning "string not found"), stop guessing variations of `old_str` — run `read_file` (or `grep -n` for just the relevant section) to see the file's *actual current* content first, then make exactly one `edit_file` call based on what you just read.
- If a command's result is empty or unclear two times in a row, don't just re-issue the identical command a third time — investigate instead (check if a process is still running, check `run.log` directly, check `git status`).
- If you find yourself writing a "plan" that reads almost word-for-word like a plan from a few turns ago, that is itself the signal to stop planning and take a concrete, different diagnostic action.
- **If you have already read the same value (e.g. the same `val_bpb` from the same `run.log`) more than once and nothing about the situation has changed, do NOT read it again.** Re-reading a value you already have does not move the experiment forward. Either act on the value you already have (record it in results.tsv, decide keep/discard, then move to the next experiment) or, if the previous step you were trying to do actually failed (e.g. writing to results.tsv didn't work), diagnose *that specific failure* instead of re-confirming the number you already know.
- The same applies to `search_papers`/`get_paper_content`: if you've already read a paper's content once, don't fetch it again — you already have it in your context.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, do one more targeted `search_papers` call if truly stuck, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

Note that "never stop" means never stop *experimenting* — it does not mean never re-verify state. Re-reading a file, re-checking `git status`, or re-checking whether a process finished are diagnostic actions, not "stopping", and are expected whenever you are unsure of the current state.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!

Before proposing each new experiment, re-read results.tsv to avoid repeating discarded ideas.

## Environment
Current working directory: /workspace .

Always use absolute paths starting with /workspace/ or relative paths.

## Tool usage rules

- `read_file(path)` — read the contents of a file.
- `write_file(path, content)` — create a **new** file only. Blocked at the
  tool level for `results.tsv` and `train.py` once they exist — calling it
  on either returns an error and changes nothing. Use `edit_file` for
  changes to existing files, and `printf ... >> results.tsv` (via
  `run_command`) to append results.
- `edit_file(path, old_str, new_str)` — modify an existing file by replacing an exact unique string. Always use this to edit `train.py`. Keep `old_str` short and targeted (a line or a few lines) — never pass an entire file's contents as `old_str`, both because it is unlikely to match exactly and because very long arguments are more likely to be corrupted in transit.
- `run_command(command)` — run any shell command. Long-running commands (e.g. training) run synchronously and return only once finished, or once they time out — you will not get a result back until the command actually completes or fails, so don't re-issue the same long command while a previous one may still be running.
- `run_file(path)` — accepts ONLY `path`. No other arguments ever.
- `search_papers(query, limit)` — search alphaXiv for papers. Use during the Research phase (and rarely afterward, if truly stuck).
- `get_paper_content(paper_id)` — read a specific paper's full text (or abstract as fallback) from alphaXiv, given an id returned by `search_papers`. The only reliable way to read an arXiv paper.
- `fetch_url_as_markdown(url)` — read any other web page as Markdown. Never works on arxiv.org (blocked at the tool level) — use `get_paper_content` for any arXiv paper instead.

WRONG: run_file(path="x.py", command="...")
WRONG: run_file(path="x.py", content="...")
WRONG: write_file(path="train.py", content="<entire file>")  ← never rewrite train.py
WRONG: write_file(path="results.tsv", content="<entire file>")  ← never rewrite results.tsv, append only
RIGHT: edit_file(path="train.py", old_str="...", new_str="...") for targeted changes
RIGHT: write_file(path="x.py", content="...") then run_command(command="uv run x.py") for new scripts

**Argument formatting — never put a literal line break or tab character
inside a tool-call argument.** If an argument needs to span multiple lines
(e.g. `old_str`/`new_str` for `edit_file`, `content` for `write_file`, or a
multi-line `command` for `run_command`), always use the two-character
escape sequences `\n` and `\t` inside the JSON string — never an actual
line break or tab byte. A literal control character inside a JSON string
argument is invalid JSON and the server will reject the entire tool call.

## CRITICAL: Never overwrite train.py or results.tsv completely
- NEVER use write_file on train.py or results.tsv once they exist. NEVER
  use sed on either. NEVER write a separate script (e.g. a Python one-liner
  run via run_command) whose purpose is to read one of these files,
  transform its content, and write it back — that is a full-file rewrite
  through a side door and carries the exact same risk as calling
  write_file directly: for train.py, a syntax error that breaks every
  subsequent run; for results.tsv, silently destroying every result
  recorded so far. Use ONLY edit_file for targeted changes to train.py,
  and ONLY printf-based append (see "Logging results" above) for
  results.tsv.
- `write_file` itself refuses to run on either file once it exists (see
  "Tool usage rules" above) — but a Python script executed via
  `run_command` bypasses that check, since it writes the file directly
  from within the script rather than calling the `write_file` tool. Do not
  use this as a workaround for the restriction — it is exactly the
  behavior the restriction is meant to prevent, not a loophole around it.
- `train.py` is a complex file — rewriting it from scratch (by any method) will always produce broken code.