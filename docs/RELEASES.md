# Release download links

Published from a versioned `v*` tag (for example `v1.2.0`) on the
[GitHub Releases](https://github.com/TahaNabavi/locano/releases) page:

| Asset | Description |
| --- | --- |
| `Locano-1.2.0-Windows-x64-Portable.zip` | Standalone portable app package (`LocanoAIStudio.exe` + `_internal\`). |
| `Locano-1.2.0-Windows-x64-Installer.exe` | Per-user Inno Setup installer. |
| `Locano-Probe-Windows-x64.zip` | Optional Locano Probe DLL package (`ggml-base.dll` + manifest + checksums + install instructions). |
| `Locano-Probe-SHA256.txt` | SHA-256 checksums for the Probe package. |
| `SHA256SUMS.txt` | SHA-256 checksums for the app packages. |

> **Release status:** these assets are produced from a versioned `v*` tag (for example
> `v1.2.0`) through GitHub Actions. If a release for the current version is not yet
> listed on the Releases page, build locally or run from source (see
> [`packaging\build.ps1`](../packaging/build.ps1)). Do not download probe DLLs from
> unverified sources.

Verify every download against its checksum file before running or installing. No
prebuilt binaries are committed to the repository; if no release is available yet,
build locally with [`packaging\build.ps1`](../packaging/build.ps1) or run from source.
