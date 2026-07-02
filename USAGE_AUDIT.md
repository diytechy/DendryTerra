# DendryTerra Usage Audit — WI-3.1

**Date:** 2026-07-01  
**Auditor:** Claude (Sonnet 4.6) — read-only analysis, no code modified  
**Scope:** DendryTerra (`C:\Projects\DendryTerra`) + consumer CHIMERA (`C:\Projects\CHIMERA`)  
**Purpose:** Input to full refactor. Do NOT implement any changes from this document in the current session.

---

## 1. CHIMERA DENDRY Sampler Inventory

There is exactly **one** DENDRY-type sampler instance in production CHIMERA:

```
continentalDendryRiversPrecise  (math/samplers/rivers.yml, line 178)
```

Exposed as the thin wrapper `continentalDendryRivers` (EXPRESSION, just passes `x,y,z` through).

### Full config (source of truth: rivers.yml, lines 178-204)

| Parameter | Value | Notes |
|---|---|---|
| `type` | DENDRY | |
| `n` | 3 | resolution levels |
| `max` | `*dendryRiverMax` → **1.52** | elevation quantization ceiling |
| `curvature` | 2 | max curvature |
| `default-riverwidth` | 30 | world units |
| `default-borderwidth` | 75 | world units |
| `cachepixels` | `*PerspectiveMultiplier` | **see §4** |
| `sampler` | `riverElevationInput(round(x/4)*4, round(z/4)*4)` | control function, snapped to 4-unit grid |
| `riverwidth` | `continentalRiverWidth(round(x/4)*4, round(z/4)*4)` | snapped |
| `borderwidth` | `riverBoundaryDistance(round(x/4)*4, round(z/4)*4)` | snapped |
| `branches` | `RiverBranchingProbability(round(x/4)*4, round(z/4)*4)` | snapped |
| `return` | *(not set)* | uses Java default → `PIXEL_RIVER` |

The `return` field is absent from the YAML, so it takes the `DendryTemplate` Java default (line 46 of `DendryTemplate.java`):

```java
private @Meta DendryReturnType returnType = DendryReturnType.PIXEL_RIVER;
```

**The production sampler runs as `PIXEL_RIVER`.**

### `cachepixels` anchor — `*PerspectiveMultiplier`

This alias is injected by `.scripts/resolve_samplers.py` (`inject_dendry_defaults`, line 889). The anchor `&PerspectiveMultiplier` is **not** defined in any CHIMERA yml file found in this audit — it is defined externally in the NoiseTool config (the NoiseTool render pipeline document outside the pack repo). The anchor value is confirmed to be a runtime-configurable render scale and is **not a hard-coded constant**. The value seen in test/archive configs ranges from **1.0** (world-accurate) to **5.1** (NoiseTool preview zoom). For production Minecraft use, the render pipeline uses `cachepixels=1.0`.

> **Peter flag:** The anchor definition lives outside this repo. Confirm the production deployed value is 1.0 before the refactor baseline is locked.

---

## 2. Return Types Actually Used by CHIMERA

All callers go through `continentalDendryRivers(x, Y, z)`. The Y argument selects a sub-mode in `DendrySampler.getSample(seed, x, y, z)` (lines 554–586). Callers and their active sub-modes:

| Caller (rivers.yml) | Y value | Sub-mode dispatched |
|---|---|---|
| `continentalRiverDist` | 0.0 | `y == 0.0` → falls through to `getSample(seed,x,z)` → **PIXEL_RIVER** distance |
| `continentalRiverDistFarGrid` | -2.0 | `-2 ≤ y < 0` → `evaluateWithBigChunkFarDistance` → **PIXEL_RIVER_FAR** |
| `continentalRiverDistSparseNormalized` | -3.0 | `y ≤ -3` → `evaluateWithBigChunkFarDistNorm` → **PIXEL_RIVER_FAR_NORM** |
| `continentalRiverElev` | 1.0 | `0 < y < 2` → `evaluateWithBigChunkElevation` → **PIXEL_RIVER_CTRL** |
| `continentalRiverLevel` | 2.0 | `2 ≤ y < 3` → `evaluateWithBigChunkLevel` → returns level nibble |
| `continentalRiverBlockDist2Uplift` | 3.0 | `y ≥ 3` → `evaluateWithBigChunkDistChange` → returns dist-to-change nibble |
| `maxRiverWidthAtLevel` | NaN x/z | `isNaN(x)` → `pow(riverWidthFalloff, y)` → **width falloff probe** |

### Summary: active return type paths (all accessed via PIXEL_RIVER instance through the y sidechannel)

- **PIXEL_RIVER** (distance, [-1 .. 1]) — primary river distance field
- **PIXEL_RIVER_CTRL** (elevation) — river elevation for terrain carving
- **PIXEL_RIVER_FAR** (raw far-distance in world units) — biome pipeline sparse grid
- **PIXEL_RIVER_FAR_NORM** (normalized far distance [-1..∞]) — sparse normalized version
- **Level nibble** (via `evaluateWithBigChunkLevel`) — river branch level (0-15)
- **Dist-change nibble** (via `evaluateWithBigChunkDistChange`) — distance to next elevation step
- **Width falloff probe** (NaN sidechannel) — level-scaled river width for `maxRiverWidthAtLevel`

### Return types confirmed DEAD (never referenced by CHIMERA or any non-archive yml)

| Return Type | Status | Evidence |
|---|---|---|
| `DISTANCE` | **DEAD** | No yml configures `return: DISTANCE`; BenchmarkRunner uses it with a tiny test gridsize (64 units), not CHIMERA |
| `WEIGHTED` | **DEAD** | No yml reference anywhere |
| `ELEVATION` | **DEAD** | No yml reference anywhere |
| `PIXEL_ELEVATION` | **DEAD** | No yml reference; archive-only in NoiseToolSettings.yml comment |
| `PIXEL_LEVEL` | **DEAD** | No yml reference in production pack |
| `PIXEL_DEBUG` | **DEAD** | Debug only; controlled by `debug` parameter |
| `PIXEL_RIVER_LEGACY` | **DEAD** | No yml reference; BenchmarkRunner only, explicitly labeled "legacy" |
| `PIXEL_RIVER_FAR2` | **DEAD in CHIMERA** | Not referenced in any yml. BenchmarkRunner exercises it. **Medium confidence dead** — it is a more-accurate variant of FAR that was never wired into the pack. |

> **Ambiguity flag (PIXEL_RIVER_FAR2):** It is in the BenchmarkRunner `createFarTestCases` suite and has a comparison baseline, suggesting it was seriously considered. It shares all cache infrastructure with PIXEL_RIVER_FAR. Safe to delete from production perspective, but the benchmark covers it for completeness. Flag for Peter.

---

## 3. Reachability Trace Through Java Source

### Always-live path (PIXEL_RIVER + BigChunk caches)

```
DendryAddon.java               — registers DENDRY type
DendryTemplate.java            — parses config, constructs DendrySampler
DendrySampler.java
  ├─ getSample(seed,x,y,z)     — entry point; y-sidechannel dispatch
  ├─ getSample(seed,x,z)       — 2D variant (y=0 falls through here)
  │
  ├─ [BigChunk path — ALL active modes]
  │   ├─ getOrEnsureBigChunk()
  │   ├─ [needFar=true] computeFarCachePhases()
  │   │     ├─ collectSegmentsForBigChunkFar()   — queries SegmentListCache
  │   │     │     └─ computeAllSegmentsForCell() — on cache miss
  │   │     │           └─ generateAllSegments()
  │   │     │                 ├─ generateAsterism()
  │   │     │                 ├─ pruneSegmentsToCell()
  │   │     │                 └─ CleanAndNetworkPointsV2() × n levels
  │   │     └─ computeFarCache()               — fills BigChunk.farDistance/farNormal
  │   └─ [needBlocks=true] computeMainBlockPhases()
  │         ├─ collectSegmentsForBigChunkFar()  — same as above
  │         ├─ pruneSegmentsForBigChunk()
  │         ├─ sort by level desc
  │         └─ sampleSegmentAlongSpline() × segment — fills BigChunk.blockDistance/blockElevation/blockLevelDistChange
  │
  ├─ evaluateWithBigChunkDistance()   — PIXEL_RIVER / y=0
  ├─ evaluateWithBigChunkElevation()  — y∈(0,2)
  ├─ evaluateWithBigChunkLevel()      — y∈[2,3)
  ├─ evaluateWithBigChunkDistChange() — y≥3
  ├─ evaluateWithBigChunkFarDistance()    — y∈(-2,0)
  └─ evaluateWithBigChunkFarDistNorm()    — y≤-3
```

### Support classes — live

- `BigChunk.java` — flat byte-array chunk storage; fully live
- `BigChunkCache.java` — LRU cache for BigChunk; fully live
- `SegmentListCache.java` — LRU cache for SegmentList (cell-level segment generation results); fully live
- `SegmentList.java` — segment list abstraction; fully live
- `SegmentListConfig.java` — config wrapper; live
- `SegmentIdx.java` — segment index record; live
- `ConstellationShape.java` — enum (SQUARE/HEXAGON/RHOMBUS); live (SQUARE is used by CHIMERA default)
- `UnconnectedPoints.java` — used within CleanAndNetworkPointsV2; live
- `math/MathUtils.java`, `NetworkPoint.java`, `Point2D.java`, `Point3D.java`, `PointType.java`, `Segment3D.java`, `SegmentIdx.java`, `Vec2D.java` — all live

### Paths/code that are DEAD in production (never reached via PIXEL_RIVER)

| Code | Dead Because |
|---|---|
| `evaluateWithPixelCache()` (line 3601) | Only called when `usesPixelCache()` is true, which requires `PIXEL_ELEVATION`, `PIXEL_LEVEL`, `PIXEL_DEBUG`, or `PIXEL_RIVER_LEGACY` — none of which CHIMERA uses |
| `CellPixelData` inner class (line 242) | Only instantiated from `evaluateWithPixelCache` path |
| `PixelData` inner class (line 218) | Same |
| `pixelCache` HashMap (line 322) | Allocated only for PIXEL_ELEVATION/PIXEL_LEVEL; null for PIXEL_RIVER |
| `sampleSegmentsToPixelCache()` | Only called from `evaluateWithPixelCache` |
| `lookupPixelValue()` | Only called from `evaluateWithPixelCache` |
| `evaluateRiverDistance()` (line 3656) | Only called from pixel-cache path |
| `findNearestSegmentPixel()` | Only called from `evaluateRiverDistance` |
| `getRiverWidth()` / `getBorderWidth()` (legacy helpers) | Only used in `evaluateRiverDistance` |
| `evaluate()` (line 589) | Only called when none of the BigChunk or pixelCache conditions match — i.e., DISTANCE / WEIGHTED / ELEVATION types only |
| `computeResult()` (line 3054) | Only called from `evaluate()`; dead in production |
| `findNearestSegment()` | Only called from `computeResult` |
| `findNearestSegmentWeighted()` | Only called from `computeResult` |
| `evaluateWithBigChunkFarDistance2()` (line 4235) | PIXEL_RIVER_FAR2 — not wired in CHIMERA yml |
| `bypassReturnValue()` cases for dead types | Code exists but never reached |

### DendryBenchmark.java / DendryBenchmarkRunner.java

Standalone benchmark tooling. Not reachable at runtime via Terra plugin path. These files exercise:
- `DISTANCE`, `PIXEL_LEVEL`, `PIXEL_RIVER`, `PIXEL_RIVER_LEGACY`, `PIXEL_RIVER_CTRL`, `PIXEL_RIVER_FAR`, `PIXEL_RIVER_FAR2`
- All use `cachepixels=0.0` (disabled) or `cachepixels=1.0` with tiny test gridsize (64 units)

---

## 4. `cachepixels` — Default, Flow, and Coupling Points

### Default

`DendryTemplate.java` line 147:
```java
private @Meta double cachepixels = 1.0;
```

CHIMERA sets it via `*PerspectiveMultiplier`. In NoiseTool preview mode this can be larger (5.1, 25.0 seen in archive files). **For production Minecraft, assume 1.0.**

### How `cachepixels` flows

`cachepixels` enters `DendrySampler` constructor, stored as `this.cachepixels` (line 361). It is converted to grid coordinates as `cachepixelsGrid = cachepixels / gridsize` at every use site.

### Coupling points: where `cachepixels` directly shapes the sampler math

**Coupling point 1 — BigChunk physical size (CRITICAL)**
```java
// DendrySampler.java line 3760-3762
private double getBigChunkSizeGrid() {
    double cachepixelsGrid = cachepixels / gridsize;
    return cachepixelsGrid * 256;
}
```
A BigChunk is always 256 blocks × 256 blocks. Each block covers exactly `cachepixels` world units. Doubling `cachepixels` doubles the chunk's world footprint: the chunk coordinate boundaries (`gridToChunkCoord`, `chunkToGridCoord`) shift, so the same world coordinate maps to a *different chunk key and a different block offset* at different `cachepixels` values. The cached output for any given coordinate changes because the block index changes. **This is the root of the invariant violation.**

**Coupling point 2 — Block index lookup (ALL readback paths)**
```java
// DendrySampler.java lines 3711-3712, 3724-3725, 3740-3741, 3749-3750
double cpg = cachepixels / gridsize;
int bx = clampBlock(gridToBlockIndex(gridX, chunk.gridOriginX, cpg));
```
`gridToBlockIndex` divides offset by `cpg`. A larger `cachepixels` → larger `cpg` → smaller `bx/by` → reads a different (coarser-grained) block. The readback result is quantization-coupled to `cachepixels`.

**Coupling point 3 — Far-cache quantization (PIXEL_RIVER_FAR / FAR_NORM / FAR2)**
```java
// DendrySampler.java line 4122
double invCpg = gridsize / cachepixels;  // = 1/cachepixelsGrid
// line 4162
int quantized = (int) Math.min(255.0, Math.sqrt(distSq) * invCpg);
// line 4227 readback
return Math.min(distU8 * cachepixels, MaxRepDist);
```
The far-distance UInt8 encodes `worldDist / cachepixels`. Readback multiplies by `cachepixels`. Output = `round(worldDist / cachepixels) * cachepixels`. With `cachepixels=1.0` the quantization step is 1 world unit; with `cachepixels=2.0` it is 2 world units. The river-edge position (where FAR distance crosses the river-width threshold) can shift by up to `cachepixels` world units.

**Coupling point 4 — Block rasterization sample density**
```java
// DendrySampler.java lines 4356-4358
double cachepixelsGrid = cachepixels / gridsize;
int numSamples = (int) Math.ceil((segmentLength / cachepixelsGrid) * 2.11);
// line 4367
double evalDistThreshold = 0.7 * cachepixelsGrid;
```
More samples are taken for smaller `cachepixels`. With `cachepixels=2.0`, each segment gets half as many sample points along the spline, and the per-sample evaluation threshold (`evalDistThreshold`) doubles — meaning the decision of which block a sample "belongs to" changes.

**Coupling point 5 — Cone sweep step size (projectConeToBoxes)**
```java
// DendrySampler.java lines 4691, 4719-4721
double cachepixelsGrid = cachepixels / gridsize;
int maxSteps = (int) Math.max(0, 1 + Math.ceil(maxDistPrune / cachepixelsGrid));
for (int step = 0; step <= maxSteps; step++) {
    double distanceGrid = step * cachepixelsGrid;
```
The outward cone sweep steps in units of `cachepixels`. Doubling `cachepixels` halves the number of projection steps, producing a coarser fill pattern and potentially missing blocks near the river edge.

**Coupling point 6 — Far-cache readback (FAR_NORM)**
```java
// DendrySampler.java lines 4284-4286
double worldDist = distU8 * cachepixels;
```
Same quantization coupling as point 3; directly affects the normalized output value passed to CHIMERA's `herp()` chains.

### What would need to decouple (for refactor goal: identical output at any `cachepixels`)

1. **Separate block resolution from world coverage.** The BigChunk currently defines its world footprint as `cachepixels * 256`. The refactor should define the chunk's world footprint independently (e.g., a constant fraction of `gridsize`), and then define the block resolution as `chunkWorldSize / 256`. `cachepixels` would become a *quality hint* rather than a *coordinate system parameter*.

2. **Fix quantization at readback.** Far-distance and block-distance readback should de-quantize using the actual storage step size (`chunkWorldSize / 256` for blocks, `chunkWorldSize / 64 / 4` for far), not `cachepixels`. Currently these are the same; after the split they diverge.

3. **Normalize sample density independently.** `numSamples` in `sampleSegmentAlongSpline` and the `evalDistThreshold` should be derived from the block resolution (block size in world units), not from `cachepixels`.

4. **Cone sweep step size.** Same: derive from block size, not from `cachepixels`.

5. After decoupling, `cachepixels` (or its replacement) can be an alias for "block size" configured purely for preview-tool render-scale without changing any block addresses or quantization.

---

## 5. Deletion Candidates

### High-confidence dead code (safe to delete)

| Item | Confidence | Reasoning |
|---|---|---|
| `DendryReturnType.DISTANCE` | **High** | Only BenchmarkRunner, never CHIMERA. No yml sets `return: DISTANCE`. |
| `DendryReturnType.WEIGHTED` | **High** | Zero references outside Java source. |
| `DendryReturnType.ELEVATION` | **High** | Zero references outside Java source. |
| `DendryReturnType.PIXEL_ELEVATION` | **High** | Zero pack yml references. Archive/NoiseTool notes only. |
| `DendryReturnType.PIXEL_LEVEL` | **High** | Zero pack yml references. BenchmarkRunner case 6 exercises it but with trivially wrong gridsize. |
| `DendryReturnType.PIXEL_DEBUG` | **High** | Debug only; controlled by the `debug` JVM parameter. Zero yml. |
| `DendryReturnType.PIXEL_RIVER_LEGACY` | **High** | Explicitly labeled legacy; BenchmarkRunner only; no yml. |
| `CellPixelData` inner class | **High** | Exclusively used by the dead pixel-cache path. |
| `PixelData` inner class | **High** | Same. |
| `pixelCache` HashMap + `pixelCacheLock` | **High** | Null for PIXEL_RIVER; never accessed in production. |
| `evaluateWithPixelCache()` | **High** | Only reachable via dead return types. |
| `sampleSegmentsToPixelCache()` | **High** | Same. |
| `lookupPixelValue()` | **High** | Same. |
| `evaluateRiverDistance()` | **High** | Same. |
| `findNearestSegmentPixel()` | **High** | Same. |
| Legacy `getRiverWidth()` / `getBorderWidth()` helpers | **High** | Only used by `evaluateRiverDistance`. |
| `evaluate()` (line 589) | **High** | Only reached for DISTANCE/WEIGHTED/ELEVATION; dead in production. |
| `computeResult()` (line 3054) | **High** | Only called from `evaluate()`; dead. |
| `findNearestSegment()` | **High** | Only called from `computeResult`. |
| `findNearestSegmentWeighted()` | **High** | Same. |
| `NearestSegmentResult` inner class | **High** | Only used by findNearestSegment family. |
| `pixelCacheHits`, `pixelCacheMisses` AtomicLongs | **High** | Dead path instrumentation. |
| `getPixelCacheStats()`, `resetPixelCacheStats()` | **High** | Called from BenchmarkRunner only; pixel cache is null in production. |
| `warnUnusedParams()` checks for non-BigChunk params | **Medium** | Useful dev warning, but dead-type parameters generate noise on startup; prune alongside dead types. |
| `usesPixelCache()` (line 3182) | **High** | Returns false in production; can be deleted with pixel cache path. |

### Medium-confidence (review before deleting)

| Item | Confidence | Reasoning |
|---|---|---|
| `DendryReturnType.PIXEL_RIVER_FAR2` | **Medium** | Not in CHIMERA yml. BenchmarkRunner explicitly tests it and compares it to PIXEL_RIVER. Was a serious candidate. Only risk: future CHIMERA update might adopt it. |
| `evaluateWithBigChunkFarDistance2()` | **Medium** | Dead in production; live in BenchmarkRunner. Safe to delete if FAR2 type is deleted. |
| `ConstellationShape.HEXAGON` / `RHOMBUS` | **Medium** | CHIMERA uses the default (SQUARE). These are valid configs that a different consumer could use. Flag for Peter. |
| `DendryBenchmarkRunner.java` (class) | **Medium** | Not part of the Terra plugin runtime; standalone tool. Useful for parity regression. Keep if benchmark CSV is still needed, otherwise delete. |
| `DendryBenchmark.java` (class) | **Medium** | Same. |
| `bypassReturnValue()` cases for dead types | **Low** | These are inside the bypass codepath (`n < 0`) and are trivially cheap. Delete alongside their types. |

### Low-confidence / do not delete without investigation

| Item | Confidence | Reasoning |
|---|---|---|
| `useParallel` / parallel stream paths | **Low** | CHIMERA config does not set `use-parallel`; Java default is `false`. However, the parallel path is a performance option that may be re-evaluated. Keep. |
| `debug` parameter and region debug logging | **Low** | Active development tooling, not dead in the dev workflow. Keep. |
| `maxSegmentsPerLevel` cap | **Low** | CHIMERA does not set this explicitly, so it uses the default (500). Functional cap, not dead. Keep. |

---

## 6. Benchmark Assets and Dead-Path Coverage

### `DendryBenchmarkRunner.java` + `C:\Projects\CHIMERA\benchmark_CHIMERA.csv`

**CHIMERA benchmark CSV:** This is the output of the Terra benchmark tool run over the full biome distribution. It measures per-biome sampler costs (µs/column). The DENDRY sampler is indirectly exercised here because river biomes (ALPINE_ASCENDANCY_RIVER, ARID_PALE_GARDEN_RIVER, etc.) require it. However, the CSV stores biome distribution and average sampler cost, not raw DENDRY output values. It is **not** a pixel-accurate parity baseline for DENDRY output.

**DendryBenchmarkRunner.java:** Exercises multiple return types:
- Cases 1–5: `DISTANCE` (dead in production)
- Case 6: `PIXEL_LEVEL` (dead in production)  
- Case 7: `PIXEL_RIVER` (LIVE in production)
- Case 8: `PIXEL_RIVER_LEGACY` (dead in production)
- Case 9: `PIXEL_RIVER_CTRL` (LIVE in production, via y=1.0 sidechannel)
- `createFarTestCases`: `PIXEL_RIVER`, `PIXEL_RIVER_FAR` (LIVE), `PIXEL_RIVER_FAR2` (dead in CHIMERA)

**Parity baseline recommendation for refactor:**
- Cases 7 (PIXEL_RIVER) and the FAR test (PIXEL_RIVER_FAR) in `createFarTestCases` exercise the two live cache paths.
- Case 9 (PIXEL_RIVER_CTRL) exercises the elevation-readback path.
- The benchmark does NOT verify correctness of output values, only performance ranges.
- A parity baseline should capture actual sampled output grids at known seeds and positions using `PIXEL_RIVER`, `PIXEL_RIVER_FAR`, and `PIXEL_RIVER_FAR_NORM` before refactoring. This is not currently done.

> **Peter flag:** The benchmark runner exercises some dead paths (DISTANCE, LEGACY) but does cover the two live cache paths. It does not save output values, so it cannot confirm the refactor preserves identical output. Consider adding an output-value dump before starting the refactor.

---

## 7. Rough Code Volume Estimate

Approximate line counts from DendrySampler.java (4,950 lines total):

| Category | Approx lines | Status |
|---|---|---|
| BigChunk infrastructure (getOrEnsure, computeFar, computeMain, sampleSegment, projectCone, collectSegments, pruneSegments, applyBoxUpdate, farDistNorm) | ~1,800 | **Live** |
| Segment generation (generateAllSegments, generateAsterism, CleanAndNetworkPointsV2, constellation stitching, point generation, slope computation) | ~1,600 | **Live** |
| Legacy pixel cache (evaluateWithPixelCache, CellPixelData, PixelData, sampleSegmentsToPixelCache, lookupPixelValue, evaluateRiverDistance, findNearestSegmentPixel) | ~450 | **Dead** |
| evaluate() / computeResult() / findNearestSegment* (non-BigChunk path) | ~150 | **Dead** |
| Support utilities (clip, prune, propagate, copyPoint, intersect) | ~400 | **Live** |
| Constructor, config, warnUnused, bypass | ~160 | **Live** |
| Debug/timing instrumentation | ~100 | **Live (dev)** |
| Benchmark classes (2 files) | ~700 | **Standalone** |

**Rough estimate:** ~600 lines are dead in the main `DendrySampler.java` (12% of the file). With benchmark classes excluded from the plugin JAR, total dead code is closer to **~1,300 lines** across the codebase (~20% of all non-test source).

---

## 8. Ambiguous / Risky Items Flagged for Peter

1. **`*PerspectiveMultiplier` anchor value:** The anchor is not defined in any CHIMERA yml; it lives in the external NoiseTool config. Confirm the production-deployed value before locking the refactor baseline. If it is not 1.0, the "identical output at cachepixels=1.0 vs 2.0" requirement needs to specify which value is canonical.

2. **`PIXEL_RIVER_FAR2`:** Implemented, benchmarked, but never wired into CHIMERA. It is a candidate for deletion, but it offers better sub-cell accuracy than FAR. If there are future plans to use it (e.g., replacing PIXEL_RIVER_FAR in the biome pipeline), it should be kept.

3. **`ConstellationShape` variants (HEXAGON, RHOMBUS):** Only SQUARE is exercised. No known consumer uses the others. Safe to prune but no measurable benefit — they are a handful of lines in an enum.

4. **`useParallel` flag:** Set to `false` in `DendryTemplate` default; CHIMERA config does not override it. The parallel stream paths are live code that is not exercised under the current CHIMERA config. This is a latent performance option, not dead code.

5. **`debugRegion` JVM-flag paths:** These `System.out.println` calls scatter through the hot path but are guarded by `static final boolean DEBUG_REGION = Boolean.getBoolean(...)`, which the JIT will constant-fold to false. They are effectively zero-cost in production.

6. **`DendryBenchmarkRunner` as parity guard:** It currently measures performance, not correctness. Before the refactor modifies any math, a separate parity test (output-value comparison at fixed seed + coordinate set) is needed to validate that the refactor does not change results.

---

*End of WI-3.1 Usage Audit.*
