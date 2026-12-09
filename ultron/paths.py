"""Where ULTRON's files are."""
from pathlib import Path

DATA = Path("C:/ULTRON_DATA")
CHECKPOINTS = DATA / "checkpoints"
CHAT_MODEL = CHECKPOINTS / "micro_chat_v5" / "best"      # the current chat model
MEMORY = DATA / "memory" / "ultron.db"
WORKSPACE = DATA / "workspace"                           # the only folder ULTRON's file tools can touch
SANDBOX = DATA / "sandbox"                               # where code is run
AUDIT = DATA / "audit" / "actions.jsonl"                 # everything ULTRON did
TODO = DATA / "memory" / "todo.db"
ENCYCLOPEDIA = DATA / "knowledge" / "simplewiki.db"     # offline encyclopedia (scripts/build_encyclopedia.py)
