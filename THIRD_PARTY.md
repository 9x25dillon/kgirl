# Third-party material

kgirl is licensed under Apache-2.0. The items below come from other projects, or need care before reuse.

| Files | Source | Terms |
|---|---|---|
| `legacy/root/generate.py`, `legacy/scripts/workflows/generate.py` | DeepSeek inference example | MIT, copyright 2023 DeepSeek: [LICENSES/DeepSeek-MIT.txt](LICENSES/DeepSeek-MIT.txt) |
| `docs/flash1214/working_form/artifacts/chat_template.jinja` | Ported from the DeepSeek-V4.1 model repository | The publisher's README reports MIT; not verified with the original publisher |
| `context-relay/skills/mcp-builder-hardened/` | Agent skill with its own license file | Apache-2.0: [LICENSE.txt](context-relay/skills/mcp-builder-hardened/LICENSE.txt) |
| `src/kgirl/fboy/sobinlex.py`, `src/kgirl/fboy/sobinlex_catalog.py` | Python rewrite of designs from [SoBinLex-AI](https://github.com/StevenLeakeOfficial/SoBinLex-AI) | MIT, copyright 2026 Bilawal Sidhu: [LICENSES/SoBinLex-MIT.txt](LICENSES/SoBinLex-MIT.txt). No data, models or interface code were copied |
| `research/qwen4_council_experimental/` | Snapshot of work done inside a clone of [QwenLM/Qwen4](https://github.com/QwenLM/Qwen4) | **Not confirmed.** Check the upstream terms before reusing it |
| `research/CN118374327A.pdf` and the NSF 25-509 PDF in `research/` | Published patent and funding notice | Included for reference. Not covered by this project's license |

Some older files, such as `Sfpud.py` and `sydv.py` in `legacy/`, carry their own MIT notice. That notice applies to those files.

Model weights are not included. Models you download through Ollama or Hugging Face have their own licenses.
