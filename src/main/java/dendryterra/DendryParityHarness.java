package dendryterra;

import com.dfsek.seismic.type.sampler.Sampler;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * Parity-snapshot harness for the WI-3.2 behavior-preserving refactor.
 *
 * <p>Instantiates {@link DendrySampler} with the exact production configuration used by
 * CHIMERA's {@code continentalDendryRiversPrecise} sampler (math/samplers/rivers.yml) and
 * samples a deterministic grid of (x, z) points across EVERY live sub-mode exercised in
 * production via the y-value sidechannel:
 *
 * <pre>
 *   y =  0   -> PIXEL_RIVER distance          (continentalRiverDist)
 *   y =  1   -> PIXEL_RIVER_CTRL elevation     (continentalRiverElev)
 *   y =  2   -> level nibble                   (continentalRiverLevel)
 *   y =  3   -> dist-to-change nibble          (continentalRiverBlockDist2Uplift)
 *   y = -2   -> FAR2 (y<=-2, y>-3)             (continentalRiverDistSparseFarGrid)
 *   y = -3   -> FAR_NORM (y<=-3)               (continentalRiverDistSparseNormalized)
 *   x=z=NaN  -> width falloff probe            (maxRiverWidthAtLevel)
 * </pre>
 *
 * <p>Every sample is taken at BOTH {@code cachepixels=1.0} and {@code cachepixels=2.0}, using a
 * separate sampler instance per cachepixels value (each has its own caches).
 *
 * <p>Output is written as CSV with each sampled value encoded as the raw IEEE-754 long bits
 * ({@link Double#doubleToRawLongBits}) so the baseline captures NaN / Infinity / signed-zero
 * exactly and comparison is bit-for-bit.
 *
 * <p>Run: {@code ./gradlew parity} (writes parity/baseline.csv), or
 * {@code ./gradlew parity -Pparityout=parity/after.csv} to write a comparison snapshot.
 *
 * <p><b>PerspectiveMultiplier assumption:</b> the audit flags {@code cachepixels} in production
 * as the externally-defined {@code *PerspectiveMultiplier} anchor. This harness assumes the
 * production-deployed value is <b>1.0</b> and additionally exercises 2.0 to cover the coupled
 * far/main quantization paths. Peter must confirm 1.0 is canonical.
 */
public final class DendryParityHarness {

    // ── Production config (source of truth: CHIMERA math/samplers/rivers.yml lines 178-204) ──
    // Values set explicitly in rivers.yml:
    private static final int    N                   = 3;      // n: 3
    private static final double MAX                 = 1.52;   // max: *dendryRiverMax = 1.52
    private static final double CURVATURE           = 2.0;    // curvature: 2
    private static final double DEFAULT_RIVERWIDTH  = 30.0;   // default-riverwidth: 30
    private static final double DEFAULT_BORDERWIDTH = 75.0;   // default-borderwidth: 75

    // Values taken from DendryTemplate defaults (NOT overridden in rivers.yml):
    private static final double EPSILON             = 0.0;    // epsilon default
    private static final double SLOPE               = 0.1;    // slope default
    private static final double GRIDSIZE            = 2000.0; // gridsize default
    private static final long   SALT                = 0L;     // salt default (fixed seed input)
    private static final double DEFAULT_BRANCHES    = 1.0;    // default-branches default
    private static final boolean USE_PARALLEL       = false;  // use-parallel default
    private static final boolean DEBUG_TIMING       = false;  // debug-timing default
    private static final int    PARALLEL_THRESHOLD  = 100;    // parallel-threshold default
    private static final int    CONSTELLATION_SCALE = 1;      // constellation-scale default
    private static final ConstellationShape SHAPE   = ConstellationShape.SQUARE; // default
    private static final double TANGENT_ANGLE_DEG   = 39.0;   // tangent-angle default (degrees)
    private static final double SLOPE_WHEN_STRAIGHT = 10.0;   // slope-when-straight default
    private static final double LOWEST_SLOPE_CUTOFF = -1.0;   // lowest-slope-cutoff default
    private static final int    DEBUG               = 0;      // debug default
    private static final double RIVER_WIDTH_FALLOFF = 0.65;   // river-width-falloff default
    private static final double MAX_DIST            = 250.0;  // max-dist default
    private static final int    MAX_SEGMENTS_LEVEL  = 500;    // max-segments-per-level default
    private static final double HEIGHT_CHANGE_MAX   = 15.0;   // height-change-max-distance default

    // Fixed world seed passed to getSample (deterministic).
    private static final long WORLD_SEED = 1234567L;

    /** The cachepixels values to snapshot (production 1.0, plus 2.0 to cover coupled paths). */
    private static final double[] CACHEPIXELS_VALUES = { 1.0, 2.0 };

    /**
     * Deterministic stub sub-sampler. Production uses EXPRESSION samplers snapped to a 4-unit
     * grid; those are external to this addon, so we substitute a fixed, reproducible function of
     * (x, z). Only requirement for parity: identical stubs before and after the refactor.
     * A smooth-ish but non-trivial hash keeps values inside a plausible band around {@code base}.
     */
    private static final class StubSampler implements Sampler {
        private final double base;
        private final double amplitude;
        private final long   saltBits;

        StubSampler(double base, double amplitude, long saltBits) {
            this.base = base;
            this.amplitude = amplitude;
            this.saltBits = saltBits;
        }

        private double noise(double x, double z) {
            // Snap to the 4-unit grid to mirror the production round(x/4)*4 snapping.
            double sx = Math.rint(x / 4.0) * 4.0;
            double sz = Math.rint(z / 4.0) * 4.0;
            double v = Math.sin(sx * 0.001731 + saltBits * 0.7)
                     * Math.cos(sz * 0.002137 + saltBits * 1.3)
                     + 0.5 * Math.sin((sx + sz) * 0.000911 + saltBits);
            // v in roughly [-1.5, 1.5]; normalize to [-1, 1].
            double n = Math.max(-1.0, Math.min(1.0, v / 1.5));
            return base + amplitude * n;
        }

        @Override
        public double getSample(long seed, double x, double z) {
            return noise(x, z);
        }

        @Override
        public double getSample(long seed, double x, double y, double z) {
            return noise(x, z);
        }
    }

    private static DendrySampler buildSampler(double cachepixels) {
        // Deterministic stubs. Bases chosen near the production defaults so segment generation
        // exercises realistic magnitudes. control ~ river elevation input; riverwidth ~ 30;
        // borderwidth ~ 75; branches ~ probability in [0, 1].
        Sampler controlSampler    = new StubSampler(0.5, 0.5, 11L);
        Sampler riverwidthSampler = new StubSampler(DEFAULT_RIVERWIDTH, 10.0, 23L);
        Sampler borderwidthSampler = new StubSampler(DEFAULT_BORDERWIDTH, 20.0, 37L);
        Sampler branchesSampler   = new StubSampler(0.5, 0.5, 53L);

        return new DendrySampler(
            N, EPSILON, SLOPE, GRIDSIZE,
            DendryReturnType.PIXEL_RIVER, controlSampler, SALT,
            branchesSampler, DEFAULT_BRANCHES,
            CURVATURE,
            USE_PARALLEL,
            DEBUG_TIMING, PARALLEL_THRESHOLD,
            CONSTELLATION_SCALE, SHAPE,
            Math.toRadians(TANGENT_ANGLE_DEG),
            cachepixels,
            SLOPE_WHEN_STRAIGHT, LOWEST_SLOPE_CUTOFF,
            DEBUG,
            riverwidthSampler, DEFAULT_RIVERWIDTH,
            borderwidthSampler, DEFAULT_BORDERWIDTH,
            RIVER_WIDTH_FALLOFF,
            MAX, MAX_DIST,
            MAX_SEGMENTS_LEVEL,
            HEIGHT_CHANGE_MAX
        );
    }

    /** Live y-sidechannel sub-modes exercised by production. */
    private static final double[] Y_SUBMODES = { 0.0, 1.0, 2.0, 3.0, -2.0, -3.0 };

    public static void main(String[] args) throws IOException {
        String out = "parity/baseline.csv";
        if (args.length > 0 && args[0] != null && !args[0].isBlank()) {
            out = args[0];
        }

        // Deterministic grid of world-coordinate sample points. A span crossing multiple
        // BigChunk boundaries at both cachepixels values, sampled densely enough to catch
        // per-block quantization differences. 40x40 = 1600 points x 6 y-modes x 2 cachepixels
        // = 19,200 grid samples, plus the NaN width probe.
        List<Double> coords = new ArrayList<>();
        for (int i = 0; i < 40; i++) {
            // Non-uniform-ish but fully deterministic: base stride 137, offset so we straddle
            // chunk boundaries (256 * cachepixels world units) and the 4-unit snap grid.
            coords.add(-3000.0 + i * 137.0);
        }

        Path outPath = Paths.get(out);
        if (outPath.getParent() != null) {
            Files.createDirectories(outPath.getParent());
        }

        long rows = 0;
        try (BufferedWriter w = Files.newBufferedWriter(outPath, StandardCharsets.UTF_8)) {
            // Header. rawbits = Double.doubleToRawLongBits(value); value = human-readable decimal.
            w.write("cachepixels,submode,x,z,y,rawbits,value");
            w.newLine();

            for (double cp : CACHEPIXELS_VALUES) {
                DendrySampler sampler = buildSampler(cp);

                // Grid sub-modes.
                for (double y : Y_SUBMODES) {
                    for (double x : coords) {
                        for (double z : coords) {
                            double v = sampler.getSample(WORLD_SEED, x, y, z);
                            writeRow(w, cp, "GRID", x, z, y, v);
                            rows++;
                        }
                    }
                }

                // NaN width-falloff probe: x = z = NaN, y = level. Sweep levels 0..15.
                double nan = Double.NaN;
                for (int level = 0; level <= 15; level++) {
                    double v = sampler.getSample(WORLD_SEED, nan, (double) level, nan);
                    writeRow(w, cp, "NANWIDTH", nan, nan, (double) level, v);
                    rows++;
                }
            }
        }

        System.out.println("Parity snapshot written to " + outPath.toAbsolutePath());
        System.out.println("Rows: " + rows);
        System.out.println("cachepixels values: " + java.util.Arrays.toString(CACHEPIXELS_VALUES));
        System.out.println("PerspectiveMultiplier assumption: production cachepixels = 1.0 (UNCONFIRMED - Peter to verify)");
    }

    private static void writeRow(BufferedWriter w, double cp, String submode,
                                 double x, double z, double y, double value) throws IOException {
        long bits = Double.doubleToRawLongBits(value);
        // Encode coordinates via raw bits too so NaN coords round-trip unambiguously.
        w.write(fmt(cp) + "," + submode + ","
                + fmt(x) + "," + fmt(z) + "," + fmt(y) + ","
                + Long.toHexString(bits) + "," + value);
        w.newLine();
    }

    private static String fmt(double d) {
        if (Double.isNaN(d)) return "NaN";
        if (d == Double.POSITIVE_INFINITY) return "Inf";
        if (d == Double.NEGATIVE_INFINITY) return "-Inf";
        return Double.toString(d);
    }

    private DendryParityHarness() {}
}
