# Running this graph in LangGraph Studio (interactive node/edge inspector)

This folder contains a standalone version of the multi-agent graph that
LangGraph Studio can load and visualize.

## 1. Install the CLI (one-time)

```bash
pip install -U "langgraph-cli[inmem]"
```

(Use your project's venv — e.g. `source ~/Desktop/pp/.venv/bin/activate` first,
or run `~/Desktop/pp/.venv/bin/pip install -U "langgraph-cli[inmem]"`.)

## 2. Set up your .env

```bash
cp .env.example .env
# then edit .env and paste in your real ANTHROPIC_API_KEY (and LANGSMITH_API_KEY if you want)
```

## 3. Start the dev server

From *this* directory (the one with `langgraph.json`):

```bash
langgraph dev
```

You should see output like:

```
🚀 API: http://127.0.0.1:2024
🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
📚 API Docs: http://127.0.0.1:2024/docs
```

Open the **Studio UI** link in your browser (Chrome recommended — Safari
blocks localhost connections; add `--tunnel` to the command above if you hit
that).

## 4. Use it interactively

- The full graph (Supervisor → Researcher/Coder → Supervisor) renders visually.
- Type a message into the input panel and click **Submit** to run it.
- Click any node in the graph to see its **exact input state and output
  state** for that run.
- Use the history panel to **time-travel**: rewind to any prior node, edit
  the state there, and re-run from that point forward.
- If you also set `LANGSMITH_API_KEY`/`LANGSMITH_PROJECT` in `.env`, these
  runs show up in your LangSmith project too, alongside notebook runs.

## Notes

- This dev server runs **in-memory** (no Docker needed) — fine for local
  iteration; for production deployment, see LangGraph Platform.
- The graph code (`graph.py`) is identical in logic to the notebook version,
  including the `HumanMessage` fix for the Supervisor (worker replies are
  forwarded as user-role turns, not assistant turns, to avoid the
  "assistant message prefill" error).
- If you edit `graph.py` while `langgraph dev` is running, it hot-reloads
  automatically.
