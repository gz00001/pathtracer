# path tracer

A progressive path tracer that runs in the browser on WebGPU. It refines a scene sample by sample (a detailed flight helmet under a photographed sky, a material study, a Cornell box, or a glTF/OBJ model you drop in), denoises the result, and keeps the WGSL source open in a live editor beside the image.

**Live:** https://pathtracer-47k.pages.dev

[![The path tracer after 256 samples per pixel: a leather flight helmet with goggles on a wooden stand, on a concrete floor in front of brick buildings lit by an HDR sky, with render controls below and the WGSL tracer source open in the editor on the right](docs/screenshot.jpg)](https://pathtracer-47k.pages.dev)

<sub>The Flight Helmet (94,724 triangles, 18 textures) lit only by an importance-sampled HDR environment, at 256 spp, 12 bounces, full resolution, denoised, AgX tone map. Its BVH was built on the GPU in 115 dispatches.</sub>

## What's in it

- **Physically based materials** – the glTF metallic-roughness model: GGX microfacets with height-correlated Smith shadowing, visible-normal sampling (Heitz 2018), Schlick Fresnel, a Lambert base under the dielectric coat, and the `KHR_materials_transmission`, `ior`, `specular`, `volume` and `emissive_strength` extensions. Glass can be smooth or frosted, thin-walled or solid, with Beer–Lambert absorption inside.
- **Image-based lighting** – equirectangular `.hdr` environments, importance-sampled with a marginal/conditional CDF, plus an analytic sun and sky (Preetham) with an adjustable sun. Direct light from the environment and from emissive triangles is combined with BSDF sampling by multiple importance sampling (power heuristic).
- **Textures** – base colour, metallic-roughness, normal and emissive maps in one texture array, with tangent-space normal mapping and alpha mask/blend handled during traversal.
- **Tracer** – a WGSL compute shader with next-event estimation, Russian roulette, an optional firefly clamp and thin-lens depth of field. Samples accumulate until you move the camera or change a setting.
- **BVH built on the GPU** – a linear BVH (Karras 2012) built entirely in compute passes:
  1. scene bounds with ordered-uint atomics and a workgroup reduction
  2. 30-bit Morton codes
  3. bitonic sort of (code, index) pairs, with stages of j ≤ 256 done in shared memory
  4. the parallel hierarchy from the sorted codes (duplicate codes fall back to the index)
  5. bottom-up refit using level-stamped ready flags

  A CPU binned-SAH builder is kept as a switchable fallback. Both produce the same node layout, and they render pixel-identical images.
- **Denoiser and post** – SVGF-style spatial filter: demodulate albedo, estimate variance, then five à-trous passes (step 1 → 16) with normal, depth and variance-scaled luminance edge-stopping. Then a wide, energy-conserving bloom and a choice of tone maps: AgX, an ACES fit, Khronos PBR Neutral, or linear.
- **Live shader editor** – four tabs (tracer, BVH build, post, display). Edits compile asynchronously; if a shader fails, the errors are marked in the gutter and the last working pipeline keeps running. Edits persist in `localStorage`; **Revert** restores the shipped source.
- **Scenes** – the Flight Helmet (glTF, 95k triangles, 18 textures), a material study (gold, lacquer and tinted glass from mirror-smooth to rough), the Cornell box, glass and metal spheres, a torus knot, or your own `.glb`/`.gltf` (with its `.bin` and images) or `.obj` (with `.mtl` and textures). Drop an `.hdr` to light any of them.

**Save PNG** downloads the picture as shown, at the render resolution (set **Resolution** to 100% first for the sharpest file).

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
| `scene.js` | built-in scenes, procedural concrete, OBJ/MTL parsing |
| `gltf.js` | glTF 2.0 / GLB loader (meshes, node transforms, PBR materials, textures) |
| `env.js` | Radiance `.hdr` reader, sun-and-sky model, environment CDFs |
| `editor.js` | the highlighting code editor |
| `assets/` | the Flight Helmet and four HDR environments |

## Credits

- [Flight Helmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet) by Gary Hsu, © Microsoft, CC0 1.0, from the Khronos glTF sample assets. Its textures are re-encoded here at 1024 px to keep the download small.
- HDR environments San Giuseppe Bridge, Venice Sunset, Spruit Sunrise and Quarry 01 from [Poly Haven](https://polyhaven.com/hdris), CC0.

## License

MIT for the code. The assets keep their own licences above.
