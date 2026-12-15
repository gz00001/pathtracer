# path tracer

A progressive path tracer that runs in the browser on WebGPU. It refines a Cornell box (or an OBJ you drop in) sample by sample, denoises the result, and keeps the WGSL source open in a live editor beside the image.

**Live:** https://pathtracer-47k.pages.dev

[![The path tracer after 1,024 samples per pixel: a Cornell box with a mirror sphere and a glass sphere, render controls below, and the WGSL tracer source open in the editor on the right](docs/screenshot.jpg)](https://pathtracer-47k.pages.dev)

<sub>Cornell box with a mirror and a glass sphere at 1,024 spp, 16 bounces, full resolution, denoised. The BVH over its 10,252 triangles was built on the GPU in 91 dispatches.</sub>

## What's in it

- **Tracer** – a WGSL compute shader with next-event estimation on emissive triangles, Russian roulette, a firefly clamp, diffuse, metal and glass materials, and thin-lens depth of field. Samples accumulate until you move the camera or change a setting.
- **BVH built on the GPU** – a linear BVH (Karras 2012) built entirely in compute passes:
  1. scene bounds with ordered-uint atomics and a workgroup reduction
  2. 30-bit Morton codes
  3. bitonic sort of (code, index) pairs, with stages of j ≤ 256 done in shared memory
  4. the parallel hierarchy from the sorted codes (duplicate codes fall back to the index)
  5. bottom-up refit using level-stamped ready flags

  A CPU binned-SAH builder is kept as a switchable fallback. Both produce the same node layout, and they render pixel-identical images.
- **Denoiser** – SVGF-style spatial filter: demodulate albedo, estimate variance, then five à-trous passes (step 1 → 16) with normal, depth and variance-scaled luminance edge-stopping.
- **Live shader editor** – four tabs (trace, build, denoise, display). Edits compile asynchronously; if a shader fails, the errors are marked in the gutter and the last working pipeline keeps running. Edits persist in `localStorage`; **Revert** restores the shipped source.
- **Scenes** – Cornell box, glass/metal spheres, a 48k-triangle torus knot, or your own `.obj` (+ `.mtl`).

## Running it

It's plain ES modules with no build step. Serve the folder over HTTP (WebGPU needs a secure context, and `localhost` counts):

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

You need a browser with WebGPU: current Chrome/Edge, Safari 26+, or Firefox with WebGPU enabled.

## Files

| file | what |
| --- | --- |
| `index.html` | page, styles, controls |
| `app.js` | WebGPU setup, pipelines, GPU BVH build orchestration, frame loop, UI |
| `shaders.js` | WGSL for the tracer, BVH builder, denoiser and display pass |
| `bvh.js` | CPU binned-SAH builder |
| `scene.js` | Cornell box, built-in scenes, OBJ/MTL parsing |
| `editor.js` | the highlighting code editor |

## License

MIT
