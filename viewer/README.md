# 4EVER WebGL Viewer

A standalone Three.js viewer for `.4ever` exports (written by `export_4ever.py`)
of dynamic scenes: FasterHTGS4D models (4D Gaussians) and FEVER4D models (4D
ellipsoids). The file header names the primitive; static `.4ever` files
(FasterHTGS, FEVER) belong to the 3D viewer and are refused. The per-primitive
view-dependent color comes from one of six appearance models, selected by the
file header: SH, SV (spherical Voronoi), NASG, NASGabor, Neural (a small shared
residual MLP), or SB (spherical beta), exactly as in the reference renderers.

## Rendering

Every 4D primitive is first **sliced at the current time** in a slice pass (a
fragment shader over one texel per primitive writing float render targets,
rerun only when the time changes): the 4D rotation from the two isoclinic
quaternions, the conditional 3D covariance as the cancellation-free Schur
complement `C C^T` (the rows of `R S` projected onto the complement of the
temporal row), and the conditional mean, exactly like the reference renderers.
The vertex stage then emits one silhouette quad per primitive (Gumhold,
"Splatting Illuminated Ellipsoids with Depth Correction", VMV 2003) built from
the Cholesky factor of the conditional covariance; in that parameter space the
primitive's bounding ellipsoid is the unit sphere, and perspective-correct
interpolation hands the fragment stage the parameter-space ray of its pixel.
The primitive selects its slice and render shaders (`shaders/gaussian/` or
`shaders/ellipsoid/`) once when a file loads; every other pass is shared.

**4D Gaussians (FasterHTGS4D).** The slice multiplies the opacity by the
temporal marginal. The resulting 3D Gaussians are evaluated
**perspective-correctly at their maximum along each pixel ray**: the quad
bounds the alpha-cutoff ellipsoid, so the ray's closest approach (the maximum
of the Gaussian along the ray), its alpha, and its view depth are a cross
product and a few dot products. Near/far visibility is decided per pixel by the
depth of that maximum.

**4D ellipsoids (FEVER4D).** The slice shrinks the conditional covariance by
`k = 1 - dt^2 / Sigma_tt` (the slice of the 4D ellipsoid at the current time;
cut off once `k <= 0.01`). Every pixel ray is then intersected exactly with the
resulting 3D ellipsoids: the entry and exit points, the segment's world length
delta, and `alpha = 1 - exp(-density * delta)` are a cross product and a few
dot products. Rays grazing the boundary (squared distance >= 0.99) are skipped,
and the segment is clipped to the near/far planes.

Ellipsoid models trained with the **Epanechnikov density falloff** (header
flags bit 8) have the density `1 - r^2` in the unit ball instead: along the
chord it is `(1 - q)(1 - w^2)`, with `q` the ray's squared distance to the
center and `w` in [-1, 1] the normalized chord position, so a segment
`[w0, w1]` has the optical depth `density (1 - q)(w1 - w0 - (w1^3 - w0^3) / 3)`
times the chord's half length. The stored opacity then converts with `4/3`
instead of `2`, the time slice scales the peak density by the slice factor `k`,
and the overlap modes' first-event depth inverts this cubic in closed form.

The **anti-aliasing filter** of the reference renderers is applied per
primitive and frame: an isotropic 3D filter whose variance follows the pixel
footprint at the primitive's depth (at the viewer's output resolution, also
with the Supersampling (2×2) option) dilates the covariance. A Gaussian's
opacity is scaled by the view-dependent density loss
`sqrt(det(S) v^T S^-1 v / det(S') v^T S'^-1 v)` (S' the dilated covariance, v
the view direction), an ellipsoid's density by the determinant ratio
`sqrt(det(S) / det(S'))`.

### Transparency: chosen from the render mode

The header carries the render mode the model was trained with. The
time-conditioned primitives change with every frame of playback, so every
render mode uses stochastic transparency; the render mode only changes how a
surviving fragment is placed in depth.

4D Gaussians (FasterHTGS4D):

| Render mode | Reference renderer | Viewer |
|---|---|---|
| 0 | global sort | stochastic transparency in primitive order (center depths) |
| 1 | hybrid transparency | stochastic transparency: core in per-pixel order, tail behind it |
| 2 | hybrid transparency w/ global sort for the tail | stochastic transparency: core in per-pixel order, tail behind it |
| 3 | like 2 w/ the tail sorted per tile | stochastic transparency: core in per-pixel order, tail behind it |

4D ellipsoids (FEVER4D):

| Render mode | Reference renderer | Viewer |
|---|---|---|
| 0 | global sort w/o overlap | stochastic transparency, whole segments in primitive order (center depths) |
| 1 | hybrid transparency w/o overlap | stochastic transparency, whole segments |
| 2 | hybrid transparency w/ overlap | stochastic transparency, overlap-exact |
| 3 | like 2 w/ global sort for the tail | stochastic transparency, overlap-exact |
| 4 | like 3 w/ the tail sorted per tile | stochastic transparency, overlap-exact |

**Stochastic transparency** (per-pixel orders) runs in its **alpha-corrected**
form (Enderton et al., "Stochastic Transparency", IEEE TVCG 2011) whenever float
render targets are available: per sample, a first pass draws
eight survival decisions per fragment (probability alpha) and keeps the
per-pixel minimum of each draw's `depth / far` (MIN blending, two float
targets; fragments without any surviving draw are discarded); a second
pass adds every fragment's `alpha * color * vis` and `alpha * vis`, with `vis`
the fraction of the eight depth samples not in front of it, plus its optical
depth `-ln(1 - alpha)`; a resolve normalizes the color sum and scales it by
the exact coverage `1 - exp(-sum)`. Every fragment contributes to every sample,
which removes most of the noise: one sample matches the reference about as well
as hundreds of plain samples, at about three times the cost of a plain sample.
The eight draws of a fragment are stratified, `u_k = fract(u_0 + k / 8)` with
one random `u_0`: each draw stays uniform and independent across fragments, so
every depth sample is still an unbiased stochastic-transparency sample, but a
fragment's survivals spread evenly over the eight samples, which lowers the
variance of the visibility estimate (+1 to +3 dB for one sample on the 3D test
models, +0.3 to +0.7 dB on the 4D ones).
For the ellipsoids' overlap render modes a segment's visibility per depth
sample is the probability that its own first scattering event precedes that
sample, and the depth samples are drawn from the distribution of the first
event within the segment (exponential for constant density). This visibility
estimate for overlapping segments is this viewer's own extension of the
alpha-corrected scheme, which the paper defines for surface fragments only.
The alpha correction targets are 16-bit float (a fragment then matches its own
depth sample within one half-float step); **High quality** in the GUI (also
native resolution on high-DPI displays) switches to 32-bit float targets (twice
the bandwidth) where `EXT_float_blend` allows blending them.
PSNR against 1024 plain samples, 32-bit / 16-bit targets, at 1 and 256 samples:
FasterHTGS4D coffee_martini mode 0 32.25 / 32.26 and 42.26 / 41.98 dB, FEVER4D
sear_steak overlap 38.76 / 38.65 and 46.74 / 46.61 dB.
On an iPhone, 16-bit targets were 5% (720p) to 10% (1080p) faster.
Without float targets (or with **Alpha correction** off in the GUI) the plain
form is used: every sample renders each fragment opaquely with probability
alpha into a depth-tested target, writing its view depth (a Gaussian's at its
maximum; log-mapped to [0, 1]), so the nearest survivor wins.
For the ellipsoids' overlap render modes the survivor's depth is sampled within
its segment from the distribution of the first scattering event, so
overlapping ellipsoids converge to exact volume rendering of the summed
densities; without overlap the segment midpoint orders whole fragments.
A running mean over the samples (ping-ponged float targets) refines the image.
For plain samples it converges to the exact per-pixel sorted compositing. For
alpha-corrected samples it does not quite: each sample is a ratio of two noisy
sums, and the mean of such ratios converges to its expectation, not to the
exact image (see "Differences to the papers" below for measurements).
The image refines progressively while the view is still (GUI: **Samples /
frame**, **Max samples**) and restarts whenever a setting changes.
When the camera moves or the time steps,
**Temporal reuse** (on by default, needs 32-bit float targets; off restarts
the accumulation as before) reprojects the running mean instead of discarding
it (Windisch et al., "SteadySplats: Resampling of Low-Variance Gaussians for
High-Fidelity Stochastic Rendering", arXiv 2610.05576). Every sample also
writes a motion target: the view depth of the plain sample's survivor, or the
median of the eight depth samples of an alpha-corrected one, plus the world
displacement of the primitive's conditional mean since the previous frame's
slice (alpha-corrected: visibility-weighted over the pixel's fragments).
A fullscreen pass (`shaders/temporal.frag`) reprojects each pixel into the
previous frame, reads the history with a 4x4 Catmull-Rom filter, and continues
the self-normalized estimator: with `D` the per-pixel weight sum (stored in the
mean's alpha channel), `D' = delta * D + 1` and `C' = mix(C, sample, 1 / D')`.
While still, `delta = 1` (the plain running mean); while moving, the history is
capped at `D <= 1 / (1 - deltaBar)`, the steady state of an exponential moving
average with new-sample weight `1 - deltaBar` (`deltaBar` = 0.4 for
alpha-corrected, 0.7 for plain samples: the low-noise alpha-corrected samples
gain most from a short history, which limits the blur of the resampled history). Instead of clamping
the history color, soft rejection lowers `delta` to `deltaBar / m`, with `m`
the L-inf distance in YCoCg between the history and the mean of the current
3x3 samples, normalized by `max(gamma * std, (0.01, 0.005, 0.005))` and
`gamma` shrinking from 4 (still) to 1 (4 or more pixels of motion). History
reprojected from outside the viewport is dropped.
Where the viewer departs from the exact per-pixel order to follow the
hybrid-transparency approximations of the reference renderers depends on the
primitive (see the next section).

### Hybrid transparency vs. the viewer

**4D Gaussians.** In the hybrid transparency render modes (1 to 3) the
reference renderer blends a per-pixel **core** of the 16 nearest fragments with
`alpha >= 0.05` exactly and in order; every other fragment (alpha below 0.05,
or beyond the 16th core fragment) goes into the **tail**, which is blended
**behind** the core: order-independently (weighted average) in mode 1, in the
global sort order in mode 2, sorted per tile in mode 3. A faint fragment in
front of a surface is therefore hidden behind that surface during training, so
the optimization never has to clean it up, and the trained models rely on it:
composited in the exact per-pixel order, a FasterHTGS4D mode 2 model of N3DV
coffee_martini shows colorful speckles on the moving person (31.04 dB against
its mode 2 test render).

The alpha-corrected path therefore reproduces the split (`HYBRID_CORE`, set
for Gaussian models of modes 1 to 3): only core fragments (`alpha >= 0.05`)
write depth samples, the accumulation pass keeps the tail apart (its optical
depth and alpha sum in the optical target, its alpha-weighted colors in a third
target), and the resolve composites `C_core + T_core * C_tail` with
`T_core = exp(-sum of core optical depths)` exact and the tail as the
order-independent alpha-corrected estimate
`(sum alpha c / sum alpha) * (1 - exp(-sum of tail optical depths))`.
Approximations: the tail's order in modes 2 and 3 and the 16-fragment core
limit, which only matters where more than 16 core fragments overlap, i.e.,
where the transmittance is already close to zero. The same coffee_martini view
then converges to 34.91 dB against the mode 2 render, the agreement level of
global-sort models (dropping the tail instead falls to 16.37 dB: the trained
surfaces are largely made of tail fragments). The plain stochastic path keeps
the exact per-pixel order.
The depth-sample pass only draws each primitive's core: its quad circumscribes
the `alpha >= 0.05` ellipsoid, and primitives below that opacity are skipped.
Pixels without a core depth sample give temporal reuse the tail's mean depth.
On an iPhone (FasterHTGS4D N3DV flame_steak, mode 2, 16-bit targets) an
alpha-corrected sample takes 22.2 / 39.5 ms at 720p / 1080p, against
29.6 / 55.8 ms with full quads, 36.8 / 70.9 ms in the exact per-pixel order,
and 17.8 / 32.9 ms for a plain sample.

**4D ellipsoids.** In the hybrid transparency render modes (1 to 4) the
reference renderer blends a per-pixel **core** of the 16 nearest fragments
exactly (sequentially by midpoint in mode 1, overlap-exact in modes 2 to 4);
every fragment beyond the 16th goes into the **tail**, which is blended behind
the core: order-independently (weighted average) in modes 1 and 2, in the
global sort order in mode 3, sorted per tile in mode 4. Unlike for Gaussians,
the core takes every fragment by depth rank (no higher alpha threshold), so the
viewer composites ellipsoids in the exact per-pixel order, which only differs
where more than 16 fragments overlap before a pixel saturates: a FEVER4D mode 3
model of N3DV coffee_martini converges to 35.69 dB against its mode 3 test
render, the agreement level of global-sort models.

**Emulation idea (not implemented):** reproducing the ellipsoids' tail needs
the 16 nearest fragments per pixel, i.e., a depth-ranked k-buffer or 16
depth-peeling passes, which does not fit the stochastic pipeline cheaply. Worth
revisiting only if a model shows visible differences; the Gaussians'
alpha-threshold core admits a much cheaper core/tail split in the
alpha-corrected path (see above).

Models trained with the global sort (mode 0) are composited in the order of
their primitives' center depths, ellipsoids as whole segments (`CENTER_ORDER`:
the center depth is the depth sample of every fragment of a primitive, and the
plain pass keeps the quad's vertex depth, which is the center depth, instead of
writing a fragment depth, so the depth test stays early); near/far visibility
stays per fragment. Mode 0 models of the same scene converge to 37.23 dB
(FasterHTGS4D) and 37.29 dB (FEVER4D) against their mode 0 renders (30.87 and
32.48 dB in the exact per-pixel order).

## Time

A video-player bar at the bottom controls the time the slice pass conditions
on: play/pause, previous/next frame, a scrubber, the time and frame readout,
the playback rate (0.25×–2×), and looping (else playback stops at the end).
Keys: space (play/pause), ←/→ (one frame), Home/End. Model time is normalized
to [0, 1] over the capture's time range, stored in the header with its frame
rate. A pinned test view follows the time to the test view of the same camera
with the nearest timestamp, which keeps its PPISP parameters in sync. URL:
`?time=<seconds>`.

## Differences to the papers

Kept here so the deviations can be revisited.

### Enderton et al., "Stochastic Transparency" (IEEE TVCG 2011)

- **Stochastic depth samples:** the paper draws `S` coverage-mask samples per
  fragment with MSAA (alpha-to-coverage, random masks with `round(alpha * S)`
  bits set) into a multisampled depth buffer. The viewer has no MSAA path: it
  makes eight survival draws per fragment, stratified as
  `u_k = fract(u_0 + k / 8)` (similar in effect to the paper's masks with a
  fixed bit count), and keeps eight per-pixel minimum depths in two RGBA32F
  targets with MIN blending. Fragments without any surviving draw are
  discarded in that pass.
- **Visibility and resolve:** as in the paper, `vis` is the fraction of the
  depth samples at or behind the fragment (its own draw included; a `1e-6`
  epsilon in log-mapped depth absorbs recomputation differences between the
  two passes), and the resolve is
  `(sum alpha c vis / sum alpha vis) * (1 - prod(1 - alpha))`, with the
  coverage taken exactly from the summed optical depth.
- **Progressive accumulation (not in the paper):** the viewer averages
  resolved samples over many frames. Every resolve is a ratio estimator, so
  the average converges to the expectation of the ratio, not to the exact
  composite. Measured at 640x360 against a 4096-sample plain image of the same
  view (a 1024-sample plain image as the noise reference):
  FasterHTGS4D sear_steak: alpha-corrected 54.34 dB at 256 samples, 54.41 dB
  at 1024 (plain 1024: 52.57 dB), mean shift -0.07/255: harmless at practical
  sample counts. FEVER4D sear_steak (overlap mode): alpha-corrected 50.45 dB at
  256 samples, 50.55 dB at 1024, below the plain 1024-sample image (53.36 dB),
  mean shift -0.07/255; the overlap visibility is biased (see below), less
  visibly on this mostly static test model.
- **Overlapping segments (not in the paper):** the paper handles surface
  fragments only. For the ellipsoids' overlap render modes the viewer samples
  each survivor's depth from the distribution of its first scattering event
  and uses, per depth sample, the probability that the segment's own first
  event precedes it as `vis`. This extension is biased inside the ratio
  estimator (see the measurements above; entry-depth and midpoint variants were
  biased too). Options: fix the visibility term, or switch the
  accumulation to plain samples after some number of samples, since the plain
  overlap estimator is exact.
- **No unbiased fallback during accumulation (possible future improvement):**
  alpha correction stays on for the whole accumulation. Switching to plain
  samples after `N` alpha-corrected ones would remove the bias floor, provided
  each alpha-corrected sample enters the weight sum `D` with the weight `w` of
  the plain samples it is worth (roughly 100 to 300), else the image visibly
  degrades at the switch. The bias then fades as `N w / (N w + M)` after `M`
  plain samples, so this only pays off where the floor is low: for the
  overlap modes (about 36 dB for FEVER garden, which plain samples pass after
  roughly 200 samples), not for floors of 46 dB and above, which plain samples
  only reach after thousands of samples. Measure the equal-time crossover
  before choosing `N` and `w`.
- **No opaque pass:** the paper composites stochastic transparency over opaque
  geometry; the viewer's scenes are fully transparent primitives over the
  background.
- **Cost:** two geometry passes plus a resolve, about three times a plain
  sample. Untested option: four depth samples in one RGBA32F target instead of
  eight in two (the stratified draws may keep most of the quality).

### Windisch et al., "SteadySplats" (arXiv 2610.05576)

- **Base estimator:** the paper starts from one plain stochastic sample per
  pixel (StochasticSplats-style) on a model trained with its color variance
  loss. The viewer defaults to alpha-corrected samples, which already reach
  more than the paper's full pipeline at one sample, also on models trained
  without that loss.
- **Color variance loss (training side):** available in FEVER4D as
  `TRAINING.LOSS.LAMBDA_COLOR_VARIANCE` (render modes 0, 3, and 4) and used by
  the 4EVER paper configs; not implemented in FasterHTGS4D.
- **K-buffer spatial resampling: not implemented.** It needs one sampled
  primitive per pixel (the plain path only, not the alpha-corrected default);
  WebGL2 has no compute shaders or atomics, so its scatter step would become
  two gather passes plus about six persistent RGBA32F K-buffer textures; and
  its weight approximation relies on few occluders per sample, which the
  variance loss provides (FasterHTGS4D models lack it).
- **Spatio-temporal blue noise: not implemented** (it would ship a
  128x128x64 noise texture); the stratified draws of the alpha-corrected path
  take its place there, and the plain path keeps white-noise PCG hashes.
- **Temporal recursion:** the paper uses the steady-state EMA with a fixed
  history weight 0.7. The viewer keeps the full self-normalized recursion
  `D' = delta * D + 1` with `delta = 1` while nothing moves (the exact running
  mean) and caps `D` at the EMA steady state while moving; the history weight
  is 0.7 for plain and 0.4 for alpha-corrected samples (0.5 and above lost on
  fast motion).
- **Reprojection depth:** the paper reprojects with the depth of the sampled
  fragment; alpha-corrected samples have none, so the viewer uses the median
  of the eight depth samples (better than their mean or minimum in tests). One
  depth per pixel limits the gain under parallax where a pixel mixes surfaces
  at different depths.
- **Dynamic scenes (not in the paper):** the paper handles static scenes only.
  The viewer adds per-primitive displacements of the conditional mean since the
  previous frame's slice (alpha-corrected: visibility-weighted per pixel) to
  the camera reprojection.
- **As in the paper:** Catmull-Rom history reads, soft rejection with YCoCg
  3x3 moments of the current samples, `gamma` from 4 (still) to 1 (4 or more
  pixels of motion), `e_min = (0.01, 0.005, 0.005)`, and dropping history
  reprojected from outside the viewport or within 2 pixels of its border.

## Color model

Per primitive, mirroring the reference renderers:

```
residual = the appearance model's view-dependent residual(dir)   # dir = normalize(position − camera)
color    = color_activation(base_activation(base) + residual)
```

The appearance position is the spatial (unconditioned) mean, as in the
reference renderers, so colors depend only on the camera, not on the time.

Every activation of the reference implementation is supported: color
activations relu / softplus(β10) / sigmoid(4x) / satexp / hardsigmoid / none
(codes 0–5), the identity and exp(3x) base activations (header flags bit 5),
and residual activations none / tanh / softplus(β10) for every model. The 0.5
gray shift of the shifted color activations is pre-baked into the stored base
with the identity base and applied in the shader with the exp base.

Everything view-independent is precomputed at export time, so the shader work
is only the direction-dependent part of each model: SH quantized to Spark's
packed 7/8/6-bit-per-level layout, SV sites with exp'd temperatures and
activated colors, NASG / NASGabor lobes with baked frames, shapes,
normalization constants, and weights, for Neural the view-independent share of
the first MLP layer baked into a per-primitive `h0_static` (or the full layout
when that does not pay off), and SB lobes with unit axes, sharpnesses
`4 · exp(b)`, and activated colors. The residual runs in a **capture pass**
(`shaders/capture.frag`, one texel per primitive) that reruns only when the
camera moves; the render pass reads the color cache. A startup probe compares
the capture output of 64 primitives with a CPU reference (`utils.js`) and falls
back to vertex-stage capture on drivers with broken fragment-stage integer
fetches.

The **Shading** control mirrors the reference renderer's debug switches: Full,
Base color only (residual skipped), Residual only (`|full − base-only|`). URL
equivalents: `?residual=0` / `?base=0`.

## PPISP

Models trained with [PPISP](https://research.nvidia.com/labs/sil/projects/ppisp/)
render raw radiance that PPISP post-processes per image. The viewer reproduces
exposure, color correction, and the camera response curve in a screen-space
pass (`shaders/ppisp.frag`) without the vignetting, a lens artifact PPISP
factors out of the radiance. The exporter bakes two response curves, the median
camera's for novel views and the one of the camera the test views come from
(e.g., N3DV cam00), the exposure and color parameters of every test view (the
controller's prediction, or the frame's own fitted parameters for cameras
added by `TRAINING.FIT_UNSEEN_CAMERA_PPISP`), and the median exposure and color
parameters as the default. A pinned test view uses the test camera's response
curve with its own parameters, every other view the median camera's curve with
the defaults. With stochastic transparency the pass runs on the accumulated
mean. Files with an unbounded color activation (relu, softplus, none) keep
radiance above 1 in an RGBA16F color cache and blend/sample target (selectable:
RGBA16F exact, RGBA8 fast). The **PPISP** toggle disables the pass; the
benchmark excludes it.

## Baked test cameras + benchmark

The exporter bakes the **test-set viewpoints** (c2w in the checkpoint's world
space + native intrinsics + timestamp). The
viewer starts on test view 0, offers a **Test view** slider (`?view=N`), and the
**Benchmark** button (collapsed **Benchmark** folder) times every test view with
its exact pose and native intrinsics at a fixed viewport (default 1280×720;
other presets crop/extend the field of view like the 720p reference): an
untimed warmup pass over the whole set, then per view one warmup render and the
configured timed renders, each ending in a 1×1 readback. A timed render is a
full frame: the capture pass,
the slice pass at the view's timestamp, the configured **Samples / frame** plus
their accumulation, and the present.
Files without baked cameras fall back to a seeded random orbit of 16 views.

## .4ever format

See the docstring of `export_4ever.py` for the exact binary layout. A 20-byte
prefix (little-endian) precedes the header:

| Offset | Size | Field | Value |
|---|---|---|---|
| 0 | 8 | magic | `4EVER` followed by three zero bytes |
| 8 | 4 | version | u32, 1 |
| 12 | 4 | primitive | u32, 0 = Gaussian (FasterHTGS4D), 1 = ellipsoid (FEVER4D) |
| 16 | 4 | temporal | u32, 1 = dynamic scene (0 = static scene, shown by the 3D viewer of FasterHTGS and FEVER) |

The header that follows is the same for both primitives (flags bit 8 marks the
ellipsoids' Epanechnikov falloff). The file holds ready-to-upload texture
payloads:

- `splatData` RGBA32UI, 16 B/primitive: base rgb8 (range-coded) + opacity a8,
  spatial mean fp16, left isoclinic quaternion 24-bit folded-octahedral,
  spatial log-scales 3×8-bit (`shaders/splat_decode.glsl`);
- `motionData` RG32UI, 8 B/primitive: right isoclinic quaternion 24-bit,
  temporal log-scale 8-bit, temporal mean as a range-coded 16-bit code;
- the per-primitive residual parameter textures of one appearance model and,
  for Neural, the fp16 MLP weights;
- the render mode, the near/far planes, the time range and frame rate,
  the test cameras, and the PPISP block (the response curves of the median
  camera and of the test views' camera, the default parameters, and the
  parameters per test view).

## Export

```bash
# run from the NeRFICG root so the relative DATASET.PATH in training_config.yaml
# resolves and the test cameras can be baked; <Method> is FasterHTGS4D or FEVER4D,
# and the file goes to output/<Method>/<run>/scene.4ever
python src/Methods/<Method>/viewer/export_4ever.py output/<Method>/<run>
```

## Running

```bash
python3 -m http.server 8000   # from this directory
# http://localhost:8000/                          gallery from models.json
# http://localhost:8000/?model=<path or url>      any dynamic .4ever file, e.g. models/coffee_martini.4ever
```

Gallery entries come from `models.json`. An entry has a `name`, a `group` (one
gallery section per group), and either a `variants` map from a label to a file
URL or a single `url`:

```json
{
    "defaultVariant": "Gaussians, ours",
    "models": [
        {
            "name": "Flame Steak", "group": "Neural 3D Video",
            "variants": {
                "Gaussians, ours": "models/flame_steak_gaussians.4ever",
                "Epanechnikov, ours": "models/flame_steak_epanechnikov.4ever"
            }
        }
    ]
}
```

A section whose entries carry two or more variant labels filters its cards by
these labels, plus "All" for one card per file; `defaultVariant` preselects a
label (else the section's first), and files without a label show under every
filter. The panel title is the card's name with its variant label (or the file
name of a `?model=` link), and the **Model info** folder shows the primitive
(Gaussian, or ellipsoid with its density falloff), the render mode, and the
file's appearance model. A file that fails to load, e.g., a static scene, shows
its error above the gallery. A variant may also be given as `{"url": ...,
"subtitle": ...}` (and a `url` entry may carry a `subtitle`): the subtitle is a
second line on its card, e.g., the primitive count and download size. An
entry's `speed` (`0.25`, `0.5`, `1`, or `2`) sets the start playback rate, as
`?speed=` does for direct links. The gitignored `models/` folder is a
convenient place for local exports.

`landing/` holds the landing page of the hosted viewers
(https://fhahlbohm.github.io/4ever/viewer/), which links the 3D and the 4D
viewer: on the site it sits next to them in `3d/` and `4d/` and uses
`4d/styles.css`.

## URL parameters

| Parameter | Values | Effect |
|---|---|---|
| `model` | dynamic `.4ever` path or URL | load that file directly, skipping the gallery |
| `view` | test view index | start on that baked test viewpoint |
| `time` | seconds | start at that time |
| `speed` | `0.25`, `0.5`, `1`, `2` | start at that playback rate |
| `residual` | `0` | start in "Base color only" shading |
| `base` | `0` | start in "Residual only" shading |
