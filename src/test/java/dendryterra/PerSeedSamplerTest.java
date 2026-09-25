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
}
