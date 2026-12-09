"""Hand-written samples, one per text type, used by tests and the tokenizer report."""

SAMPLES = {
    "english": "ULTRON is learning to read. It doesn't understand everything yet, but it's improving.",
    "question": "Where did you put the files that I asked you to save yesterday?",
    "command": "Open VS Code, create a folder named projects, and then run the tests.",
    "passive": "The report was written by the team after the results had been checked twice.",
    "conditional": "If the build fails again, roll back the change and tell me what went wrong.",
    "list": "Steps:\n1. Install Python.\n2. Create a virtual environment.\n3. Run `pip install -r requirements.txt`.\n",
    "numbers": "In 1969, 3 astronauts flew 384,400 km; pi = 3.14159, -42, 1e-9, 0x1F, 007.",
    "punctuation": "Wait... what?! (Really.) \"Quoted\" -- 'single' [brackets] {braces} <angle> #tag @user & 50%; a/b\\c",
    "python": "class Model(nn.Module):\n    def forward(self, x: Tensor) -> Tensor:\n        return self.w @ x  # matmul\n",
    "javascript": "const sum = arr.reduce((acc, x) => acc + x, 0);\nconsole.log(`sum=${sum}`);\n",
    "c": "#include <stdio.h>\nint main(void) {\n\tprintf(\"%d\\n\", 42);\n\treturn 0;\n}\n",
    "json": '{"name": "ULTRON", "version": [0, 2, 0], "enabled": true, "ratio": null}',
    "powershell": "Get-ChildItem -Path C:\\Users -Filter *.log -Recurse | Remove-Item -WhatIf",
    "whitespace": "  leading\ttabs\t\tand   gaps  \n\n\nblank lines   \n trailing   ",
    "unicode": "Café naïve résumé – 你好世界 – नमस्ते – Привет – 🤖🚀 – ∑∫√∞",
    "long_word": "Pneumonoultramicroscopicsilicovolcanoconiosis" * 3,
    "empty": "",
}
