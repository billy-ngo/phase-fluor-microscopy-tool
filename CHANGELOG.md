# Changelog

Each version is tagged in the repository (`v1.0`, …) and listed under
[Releases](https://github.com/billy-ngo/phase-fluor-microscopy-tool/releases).

## 1.1 — 2026-11-30

- **Install with pip:** `pip install microscopy-timelapse-tool`, then start
  the app with `microscopy-timelapse-tool`.
- **High-quality text** (next to Size): the channel labels, timer and scale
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

## 1.0 — 2026-11-23

First public release.
