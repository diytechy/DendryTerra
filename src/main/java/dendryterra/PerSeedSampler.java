package dendryterra;

import com.dfsek.seismic.type.sampler.Sampler;

import java.util.concurrent.ConcurrentHashMap;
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
 * The common case (one world, one seed) costs one volatile read and a long comparison per call.
 */
public final class PerSeedSampler implements Sampler {
    private final Supplier<DendrySampler> factory;
    private final ConcurrentHashMap<Long, DendrySampler> bySeed = new ConcurrentHashMap<>();
    private volatile Entry last;

    private record Entry(long seed, DendrySampler sampler) {}

    public PerSeedSampler(Supplier<DendrySampler> factory) {
        this.factory = factory;
    }

    /** The instance for {@code seed}, created on first use. */
    public DendrySampler forSeed(long seed) {
        Entry e = last;
        if(e != null && e.seed == seed) return e.sampler;
        DendrySampler s = bySeed.computeIfAbsent(seed, k -> factory.get());
        last = new Entry(seed, s);
        return s;
    }

    /** Number of seeds seen so far (diagnostics). */
    public int seedCount() {
        return bySeed.size();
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
