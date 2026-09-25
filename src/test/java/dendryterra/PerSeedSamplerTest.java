package dendryterra;

import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;


/** Seed isolation with a bounded number of per-seed instances. */
public class PerSeedSamplerTest {
    @Test
    public void keepsAtMostMaxSeedsLeastRecentlyUsedFirst() {
        AtomicInteger created = new AtomicInteger();
        PerSeedSampler s = new PerSeedSampler(() -> {
            created.incrementAndGet();
            return PixelCacheConcurrencyTest.sampler(DendryReturnType.PIXEL_LEVEL);
        }, 2);
        DendrySampler one = s.forSeed(1);
        s.forSeed(2);
        assertSame(one, s.forSeed(1)); // 1 is now most recent
        s.forSeed(3);                  // evicts 2
        assertEquals(2, s.seedCount());
        assertSame(one, s.forSeed(1));
        s.forSeed(2);                  // recreated, evicts 3
        assertEquals(4, created.get());
        assertEquals(2, s.seedCount());
    }

    @Test
    public void releaseDropsASeedAndARecreatedInstanceGivesTheSameValues() {
        PerSeedSampler s = new PerSeedSampler(() -> PixelCacheConcurrencyTest.sampler(DendryReturnType.PIXEL_ELEVATION), 4);
        double[] before = new double[64];
        for(int i = 0; i < before.length; i++) before[i] = s.getSample(7, i * 3.5, i * 1.25);
        DendrySampler first = s.forSeed(7);
        s.release(7);
        assertEquals(0, s.seedCount());
        assertNotSame(first, s.forSeed(7));
        for(int i = 0; i < before.length; i++) assertEquals(before[i], s.getSample(7, i * 3.5, i * 1.25), 0.0);
    }

    /**
     * A released (or evicted) instance must never stay reachable through the fast path: after any race
     * between forSeed and release, a later forSeed must hold its seed in the bounded map again. The window
     * is a few instructions wide, so this is a regression guard, not a reliable reproducer (400k rounds did
     * not hit it before the fix); the fix is correct by construction (every write to {@code last} is locked).
     */
    @Test
    public void releaseRacingForSeedNeverLeavesAReleasedInstanceOnTheFastPath() throws Exception {
        DendrySampler shared = PixelCacheConcurrencyTest.sampler(DendryReturnType.PIXEL_LEVEL);
        PerSeedSampler s = new PerSeedSampler(() -> shared, 4); // cheap factory: the race is in the bookkeeping
        java.util.concurrent.CyclicBarrier start = new java.util.concurrent.CyclicBarrier(2);
        java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(2);
        try {
            for(int round = 0; round < 20_000; round++) {
                s.forSeed(2); // move the fast path off seed 1 so forSeed(1) takes the locked path
                java.util.concurrent.Future<?> get = pool.submit(() -> { start.await(); return s.forSeed(1); });
                java.util.concurrent.Future<?> rel = pool.submit(() -> { start.await(); s.release(1); return null; });
                get.get();
                rel.get();
                s.forSeed(1);
                assertEquals(2, s.seedCount(), "round " + round + ": seed 1 served from the fast path but not held");
            }
        } finally {
            pool.shutdownNow();
        }
    }
}
