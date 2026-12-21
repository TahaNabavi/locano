# Locano branding assets

These files are the ready-to-use Locano brand mark for documentation, the GitHub
repository and community posts. The application itself continues to load its icons from
`assets/icon.png` and `assets/icon.ico`, which remain the canonical packaging inputs.

| File | Size | Description |
| --- | --- | --- |
| `logo.png` | 1024×1024 PNG | Locano "L + spark" mark centred on the dark `#0B0D12` brand background |
| `logo-transparent.png` | 1024×1024 PNG, transparent | Locano mark on a transparent background |
| `icon.ico` | 432 KB, multi-size ICO | Exact copy of `assets/icon.ico` (sizes 16–256 px) |

## Provenance

- **Original artwork:** `assets/icon.png` (1254×1254 transparent PNG, Locano "L + spark"
  mark) and `assets/icon.ico` (9 sizes from 16 to 256 px), plus the banner artwork in
  `assets/banner.webp` (3840×2160 WebP). These existing Locano assets were reused; no
  new artwork was drawn.
- **How the files here were produced:**
  - `logo-transparent.png` — `assets/icon.png` scaled to 1024×1024 with Qt's smooth
    scaling (aspect ratio kept).
  - `logo.png` — the same scaled mark composited at 960×960, centred on a 1024×1024
    canvas filled with `#0B0D12`.
  - `icon.ico` — copied unchanged from `assets/icon.ico`.
- **Banner:** `docs/images/banner.webp` is an unchanged copy of `assets/banner.webp` used
  at the top of the README.

## Important notes

- Keep `assets/icon.png` and `assets/icon.ico` in place. `packaging/local_ai_studio.spec`
  and `packaging/build.ps1` reference them directly for the Windows executable.
- `tools/make_icon.py` draws an older rounded-tile, orbit-ring icon. The build script
  only runs it if `assets/icon.ico` is missing. Do not run it over the shipped Locano
  icon unless you intentionally want to replace the branding.
- The brand palette used across the app and these assets: background `#0B0D12`, sidebar
  `#10131B`, surfaces `#141923`, accent `#8B7CFF` (lavender/violet), success `#39C98A`.
- Please do not use the Locano name or logo to imply endorsement of a modified build.
