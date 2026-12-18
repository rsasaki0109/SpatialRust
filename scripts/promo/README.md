# EasyImageProcessing promo video

These files rebuild the vertical promo video (1080×1920, about 50 s, no audio) for
the phone image playground at
<https://rsasaki0109.github.io/SpatialRust/image/?live>.

```sh
scripts/promo/make_promo.sh            # writes target/promo/promo.mp4
scripts/promo/make_promo.sh out.mp4    # or any other path
```

The script:

1. Builds the playground the same way `.github/workflows/docs.yml` does and
   copies it, with the rest of `docs/site`, to `target/promo/site`.
2. Downloads the TUM RGB-D `freiburg1_xyz` RGB clip once and turns its first
   24 s into `camera.y4m`.
3. Serves the site locally and runs `record.mjs`. Chromium plays the clip as a
   fake camera, `stage.html` shows the playground in a phone frame with
   captions, and the script taps LIVE, the category tabs and the operation
   chips, then drags the before/after divider and a slider.
4. Encodes the screencast frames with ffmpeg (H.264, 30 fps).

Requirements: Rust with the `wasm32-unknown-unknown` target, a
`wasm-bindgen-cli` that matches the workspace's `wasm-bindgen` version,
ffmpeg, python3, and node with Playwright and Chromium.

## After a UI change

- Selectors live in `record.mjs`: `#live`, `#groups button[data-group=…]`,
  `#chips button[data-op=…]`, `#view` and `#params input[type=range]`. The
  `op(group, id, caption, description, holdMs)` calls set the order of the
  scenes.
- The title and closing text, including the operation count, live in
  `stage.html`.
- `qr.png` encodes the `?live` URL. To regenerate it:
  `python3 -c "import qrcode; qrcode.make('https://rsasaki0109.github.io/SpatialRust/image/?live', border=2, box_size=12).save('scripts/promo/qr.png')"`

## Credit

The camera footage is TUM RGB-D `freiburg1_xyz` (Sturm et al., IROS 2012),
licensed CC BY 4.0. The video credits it on screen, so keep that line in
`stage.html`. The footage is downloaded at build time and is not committed.
