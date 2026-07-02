package dendryterra;

/**
 * Enum representing the different return value types for the Dendry sampler.
 *
 * <p>All live return types resolve through the chunked BigChunk cache. Every value below is
 * reachable in production either directly (via the {@code return:} config) or through the
 * y-value sidechannel on a {@link #PIXEL_RIVER} instance (see {@code DendrySampler.getSample}).
 */
public enum DendryReturnType {

    /**
     * Optimized river detection mode using chunked caching system.
     * Each chunk is 256x256 blocks, where each block stores normalized elevation and distance.
     * Uses bigchunk cache (20 MB) and segment list cache (20 MB) for performance.
     * Returns de-quantized distance as a double value.
     *
     * <p>This is the production default. Its y-value sidechannel additionally reaches
     * PIXEL_RIVER_CTRL (0&lt;y&lt;2), the level nibble (2&le;y&lt;3), the dist-to-change nibble
     * (y&ge;3), PIXEL_RIVER_FAR (-2&lt;y&lt;0), PIXEL_RIVER_FAR2 (-3&lt;y&le;-2), and
     * PIXEL_RIVER_FAR_NORM (y&le;-3). x/z = NaN returns the river-width falloff for level y.
     */
    PIXEL_RIVER,

    /**
     * Optimized elevation/control function mode using chunked caching system.
     * Uses the same bigchunk cache as PIXEL_RIVER but returns elevation instead of distance.
     * Elevation is quantized to UInt8 based on the 'max' parameter (0 = 0.0, 255 = max).
     * Returns de-quantized elevation as a double value.
     */
    PIXEL_RIVER_CTRL,

    /**
     * Reports approximate far distance to the nearest river segment centerline in world units.
     * Uses a 4x4 directional distance cache per BigChunk (reduced from 8x8 for better fidelity).
     * The return value is quantized to multiples of cachepixels (distU8 * cachepixels).
     * Returns maxDist when no segment is within range.
     * Also accessible via PIXEL_RIVER with y in (-2, 0).
     */
    PIXEL_RIVER_FAR,

    /**
     * Reports far distance to the nearest river segment with normal-based offset compensation.
     * Uses the same 4x4 distance+normal cache per BigChunk for sub-cell accuracy by projecting
     * the query offset from the cell center onto the stored perpendicular normal direction.
     * Also accessible via PIXEL_RIVER with y in [-3, -2).
     *
     * <p>NOTE (WI-3.2): This IS reachable in production — CHIMERA's
     * {@code continentalRiverDistSparseFarGrid} sampler queries y = -2.0, which dispatches here
     * (not to PIXEL_RIVER_FAR). Its long-term fate is an open decision for the owner; kept for now.
     */
    PIXEL_RIVER_FAR2,

    /**
     * Reports approximate far distance normalized to the same [-1, 1] scale as PIXEL_RIVER.
     * Uses the 4x4 far cache distance and approximates river width by sampling the
     * river-width sampler at the query location (level 0, no falloff applied).
     * Returns -1 at the estimated river center, 0 at the estimated flow edge,
     * and values &gt; 1 for distances beyond the border-width from the flow edge.
     * Also accessible via PIXEL_RIVER with y &lt;= -3.
     */
    PIXEL_RIVER_FAR_NORM
}
