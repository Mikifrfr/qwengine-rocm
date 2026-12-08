# third_party

This tree intentionally does **not** duplicate the 100,709-LOC vendor payload. `cmake/Dependencies.cmake`
resolves `QWR_THIRD_PARTY` to, in order:

1. `qwengine-rocm/third_party/` — if a local vendored tree is ever dropped here (must contain
   `cpp-httplib/httplib.h`), or
2. `../ext/qwengine/third_party/` — the audited, pinned payload from the source project:

| lib | files | used by |
|---|---|---|
| `cpp-httplib` | 2 | `src/serve` |
| `llama-jinja` | 19 | `src/text/jinja.cpp` (chat templates) |
| `nlohmann/json` | 2 | serve/meta/flags |
| `spdlog` | 115 | logging |
| `utf8proc` | 4 | tokenizer/unicode |

Override with `-DQWR_THIRD_PARTY=<path>`. Nothing here is modified; the only adaptation is
include-path wiring in `cmake/Dependencies.cmake` and `src/text/CMakeLists.txt`.
