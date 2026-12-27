# Privacy and local-first architecture

- **Local-first.** Models, conversations, settings, logs and performance samples stay
  on this machine. There is no telemetry, analytics, crash reporting or automatic
  update check.
- **Explicit internet features.** Only these actions contact the network:
  Hugging Face model/repository search, file browsing and model downloads (these contact
  `huggingface.co` and the file CDN); your prompts are sent only to the server address
  you configure (default `127.0.0.1:8080`); and links or the local endpoint open in your
  browser when you ask for them. Nothing else makes network requests.
- **Loopback by default.** The inference host defaults to `127.0.0.1`. Binding to a
  non-loopback address requires confirmation and shows a warning, because
  `llama-server` has no built-in authentication: anyone who can reach the address can
  send prompts to your loaded model. Only expose it on trusted networks.
- **Encrypted secrets.** The optional Hugging Face token is encrypted with the Windows
  Data Protection API (DPAPI, current-user scope) and stored in `secrets.dat`. It is
  never written to settings, logs or the database, and the UI only reports whether a
  token is saved. A corrupt or unreadable secrets file fails closed (secrets are
  treated as missing) and the file is kept for inspection.
- **Log redaction.** Application logs are written as JSON lines with a rotating file
  handler; a redaction filter masks anything resembling a Bearer token, `hf_…` token or
  API key before it reaches disk or the console.
- **No arbitrary command execution.** Only the selected backend executable is launched,
  with arguments built from validated settings and probed flags. Extra arguments are
  split without a shell, must be a single line, are rejected if they contain newlines
  or NUL bytes, and may not repeat flags managed by Locano settings. Unsupported flags
  are rejected before launch.
- **Download safety.** Repository file paths are validated against path traversal,
  destinations must remain inside the chosen download folder, free disk space is
  checked, and the finished file is verified for size (and SHA-256 when the repository
  publishes LFS metadata) before being moved into place and added to the library.
- **Sanitised Markdown.** Raw HTML from models is escaped, unsafe link schemes are
  neutralised, and remote images are never fetched (shown as `[image: alt text]`).
  Display math is shown as an escaped, labelled “Math · source” block instead of being
  executed or typeset.
- **Local data is readable by your Windows account.** `studio.db`, `settings.json` and
  logs are not encrypted. Protect your Windows account and the data folder like any
  other local application data, and do not share logs or databases containing private
  conversations.

See [`SECURITY.md`](../SECURITY.md) for reporting vulnerabilities and handling sensitive
information.
