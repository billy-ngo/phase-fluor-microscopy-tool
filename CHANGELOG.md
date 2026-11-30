# Changelog

Each version is tagged in the repository (`v1.0`, …) and listed under
[Releases](https://github.com/billy-ngo/phase-fluor-microscopy-tool/releases).

## 1.2 — 2026-11-30

- **Update check:** on start the app asks PyPI, in the background, whether a
  newer version exists, and offers to install it. Installed with pip, a yes
  closes the app, runs `pip install --upgrade` and starts it again; in a
  downloaded folder it opens the download page. Nothing is installed without
  a yes, and no network means no message. `--no-update` skips the check,
  `--update` installs a newer version from the command line.

## 1.1.1 — 2026-11-30

- After `pip install microscopy-timelapse-tool`, the app starts with the
  command `timelapse`. `microscopy-timelapse-tool` still works. The app itself
  is unchanged.

## 1.1 — 2026-11-30

- **Install with pip:** `pip install microscopy-timelapse-tool`, then start
  the app with `microscopy-timelapse-tool`.
- **High-quality text** (Export tab): the channel labels, timer and scale
  bar of the exported video are drawn at the video's final size instead of
  being enlarged with the image. The video is enlarged with sharp pixels until
  it is at least 1080 px tall or 1920 px wide, so the text is equally fine for
  a small crop and for the whole field. Image pixels are unchanged.
- **Video Layout** (Export tab): the panels of the exported video can be put
  in a row or a column instead of the 2×2 grid, which leaves no black square
  when fewer than four are shown, and their order can be chosen.
- `Preview export` shows the chosen layout and the text as it will be drawn.
- Settings files record the three new settings. A file saved by version 1.0
  loads as before (grid, standard order, text enlarged with the image).
- With the new options off, the exported frames are the same as in 1.0.
- **Crop shape:** choosing a `Shape` now switches to Crop region mode (in the
  other modes a drag drew the background box instead). A box of a fixed shape
  stops at the edge of the image instead of being cut to another shape, when
  it is drawn, resized, typed or changed to a new shape.
- Shorter on-screen descriptions and tooltips; the long text in the Example
  Set box is gone (the README describes the export). Unused code removed.

## 1.0 — 2026-11-23

First public release.
