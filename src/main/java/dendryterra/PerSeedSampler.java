package dendryterra;

import com.dfsek.seismic.type.sampler.Sampler;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;


/**
 * Gives every world seed its own {@link DendrySampler} instance.
 * <p>
 * DendrySampler keeps its segment, BigChunk and pixel caches per instance, keyed by cell only, and
 * reads the seed for its child samplers from a field that each {@code getSample} call overwrites.
 * One instance serving two seeds (two worlds on one pack, or any caller evaluating another seed)
 * therefore mixed the seeds: cells computed for one seed were reused for the other, and concurrent
 * callers could overwrite each other's seed mid-computation. Routing each seed to its own instance
 * makes every cache and the captured seed per-seed by construction, without changing the sampler.
 * <p>
 * <b>Memory.</b> At most {@code dendry.maxSeeds} (system property, default 4) seeds keep an instance;
 * the least recently used one is dropped when another seed arrives, and {@link #release(long)} drops
 * a seed explicitly (e.g. when its world unloads). An instance's caches are bounded at about 50 MB
 * (pixel cache 20 MB + BigChunk cache 20 MB + segment-list cache 10 MB), so one DENDRY sampler holds
 * at most about {@code maxSeeds x 50 MB}, 200 MB with the defaults; a pack with several DENDRY samplers
 * multiplies that. A dropped seed that comes back gets a fresh instance that recomputes the same values
 * (the caches only memoize).
 * <p>
 * The common case (one world, one seed) costs one volatile read and a long comparison per call.
 * <p>
 * <b>Invariant.</b> {@code last}, when non-null, is an entry the map holds. Every write to the map and to
 * {@code last} happens under the map's lock, and eviction and release clear {@code last} when it names the
 * dropped seed, so a dropped instance can never be republished to the fast path by a concurrent caller.
 */
public final class PerSeedSampler implements Sampler {
    private final Supplier<DendrySampler> factory;
    private final int maxSeeds;
    private final LinkedHashMap<Long, DendrySampler> bySeed; // access order; guarded by itself
    private volatile Entry last; // read lock-free; written only under bySeed's lock

    private record Entry(long seed, DendrySampler sampler) {}

    public PerSeedSampler(Supplier<DendrySampler> factory) {
        this(factory, Math.max(1, Integer.getInteger("dendry.maxSeeds", 4)));
    }

    PerSeedSampler(Supplier<DendrySampler> factory, int maxSeeds) {
        this.factory = factory;
        this.maxSeeds = maxSeeds;
        this.bySeed = new LinkedHashMap<>(8, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Long, DendrySampler> eldest) {
                if(size() <= PerSeedSampler.this.maxSeeds) return false;
                clearLastIf(eldest.getKey()); // runs inside put, so under the lock
                return true;
            }
        };
    }

    /** The instance for {@code seed}, created on first use (and again after it was dropped). */
    public DendrySampler forSeed(long seed) {
        Entry e = last;
        if(e != null && e.seed == seed) return e.sampler;
        synchronized(bySeed) {
            DendrySampler s = bySeed.get(seed);
            if(s == null) {
                s = factory.get();
                bySeed.put(seed, s);
            }
            last = new Entry(seed, s);
            return s;
        }
    }

    /** Drop the instance (and its caches) for {@code seed}, e.g. when the world using it unloads. */
    public void release(long seed) {
        synchronized(bySeed) {
            bySeed.remove(seed);
            clearLastIf(seed);
        }
    }

    /** Drop the fast-path entry if it names {@code seed}; callers hold bySeed's lock. */
    private void clearLastIf(long seed) {
        Entry e = last;
        if(e != null && e.seed == seed) last = null;
    }

    /** Number of seeds currently holding an instance (diagnostics). */
    public int seedCount() {
        synchronized(bySeed) {
            return bySeed.size();
        }
    }

    @Override
    public double getSample(long seed, double x, double y) {
        return forSeed(seed).getSample(seed, x, y);
    }

    @Override
    public double getSample(long seed, double x, double y, double z) {
        return forSeed(seed).getSample(seed, x, y, z);
    }
}
