"""Where ULTRON's files are."""
from pathlib import Path

DATA = Path("C:/ULTRON_DATA")
CHECKPOINTS = DATA / "checkpoints"
CHAT_MODEL = CHECKPOINTS / "micro_chat_v8" / "best"      # the current chat model (v8 passed its marks 2026-12-11)
MEMORY = DATA / "memory" / "ultron.db"
WORKSPACE = DATA / "workspace"                           # the only folder ULTRON's file tools can touch
SANDBOX = DATA / "sandbox"                               # where code is run
AUDIT = DATA / "audit" / "actions.jsonl"                 # everything ULTRON did
PERMISSIONS = DATA / "permissions.json"                  # the user's own rules (Permissions page)
SETTINGS = DATA / "settings.json"                        # the Settings page
TODO = DATA / "memory" / "todo.db"
ENCYCLOPEDIA = DATA / "knowledge" / "simplewiki.db"     # offline encyclopedia (scripts/build_encyclopedia.py)
WHISPER = DATA / "models" / "whisper"                    # speech-to-text models, one folder per size
VOICES = DATA / "voices"                                 # Piper voices (.onnx + .onnx.json)
PIPER = DATA / "envs" / "piper" / "Scripts" / "python.exe"  # Piper runs in its own environment (GPL), never imported
WAKE_WORD = DATA / "models" / "wake_word" / "best.pt"    # ULTRON's own "Hey ULTRON" model
LIBRISPEECH = DATA / "datasets" / "librispeech" / "LibriSpeech"
OBJECTS = DATA / "models" / "objects" / "v1.pt"           # ULTRON's own network for naming 10 everyday things (Phase 11)
TEXT_READER = DATA / "models" / "text_reader" / "v2.pt"   # ULTRON's own text reader (Phase 11); the first one is v1.pt
