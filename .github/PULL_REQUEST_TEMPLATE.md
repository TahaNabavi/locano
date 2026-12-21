## Summary

<!-- What does this pull request change, and why? Keep it focused. -->

## Related issues

<!-- e.g. Fixes #123, Relates to #456. Write "None" if there is no related issue. -->

## Type of change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (existing behaviour, data or configuration changes)
- [ ] Documentation only
- [ ] Tests only
- [ ] Refactor or maintenance (no intended behaviour change)
- [ ] CI, packaging or build change

## What changed

<!--
A short list of the implementation changes. Note any new settings, files, dependencies,
data migrations or user-visible UI changes.
-->

-

## How it was tested

<!--
List the exact commands you ran and their real results. Do not claim checks you did not
run. Include the pytest summary line and, for UI changes, what you verified manually
in the real (non-offscreen) application on Windows.
-->

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m compileall -q local_ai_studio tools tests run.py
.venv\Scripts\python.exe tools\check_icons.py
```

## Screenshots (UI changes only)

<!--
Include real screenshots captured from the running application before and after the
change. Remove personal paths, usernames, tokens and private conversations. Do not
include mock-ups or placeholder images. Write "Not applicable" for non-UI changes.
-->

## Checklist

- [ ] My change is focused and consistent with the existing architecture and code style.
- [ ] I added or updated tests for behaviour changes, and the full test suite passes locally.
- [ ] I updated documentation (`README.md`, `CHANGELOG.md`, `docs/`) where behaviour, settings or commands changed.
- [ ] I ran `python tools\check_icons.py` if I touched UI icon names.
- [ ] I did not modify or delete existing tests just to make the change pass.
- [ ] I verified packaging with `packaging\build.ps1` if packaging, build inputs or dependencies changed.
- [ ] My changes keep the UI thread unblocked and do not add network requests or remote content loading without documenting them.
- [ ] I did not commit secrets, tokens, `.env` files, local model weights, virtual environments, logs, runtime data or build outputs.
- [ ] I did not rename legacy internal `local_ai_studio` / `LocalAIStudio` identifiers (package, data directory, environment variables, registry value) unless this pull request is specifically the agreed migration.
- [ ] I agree my contributions are licensed under the repository's [MIT License](https://github.com/TahaNabavi/locano/blob/main/LICENSE).
