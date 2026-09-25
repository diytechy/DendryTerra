package dendryterra;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.assertEquals;


/**
 * Same-seed concurrency of the pixel-cache return types: many threads sampling the same, not yet
 * cached cells at once must get exactly the values a single thread gets.
 */
public class PixelCacheConcurrencyTest {
    static final int THREADS = 8;

    static DendrySampler sampler(DendryReturnType type) {
        return new DendrySampler(
            2, 0.0, 0.005, 64.0,
            type, null, 12345,
            null, 2,
            0.5,
            false, // useParallel off: the concurrency comes from the callers
            false, 100,
            1, ConstellationShape.SQUARE,
            Math.toRadians(45),
            1.0,       // cachepixels on
            0.1, 0.01,
            0,
            null, 16.0,
            null, 20.0,
            0.7,
            2.0, 50.0,
            500,
            15.0);
    }

    /** Points over 4x4 grid cells, each cell sampled at many points. */
    static List<double[]> points() {
        List<double[]> p = new ArrayList<>();
        for(int x = 0; x < 256; x += 5) for(int z = 0; z < 256; z += 5) p.add(new double[]{ x + 0.25, z + 0.75 });
        return p;
    }

    static void check(DendryReturnType type) throws Exception {
        List<double[]> pts = points();
        long seed = 99;
        DendrySampler single = sampler(type);
        double[] ref = new double[pts.size()];
        for(int i = 0; i < pts.size(); i++) ref[i] = single.getSample(seed, pts.get(i)[0], pts.get(i)[1]);

        for(int trial = 0; trial < 3; trial++) {
            DendrySampler shared = sampler(type);
            ExecutorService ex = Executors.newFixedThreadPool(THREADS);
            CountDownLatch go = new CountDownLatch(1);
            List<Future<double[]>> fs = new ArrayList<>();
            for(int t = 0; t < THREADS; t++) {
                long shuffle = trial * 100L + t;
                fs.add(ex.submit(() -> {
                    List<Integer> order = new ArrayList<>();
                    for(int i = 0; i < pts.size(); i++) order.add(i);
                    Collections.shuffle(order, new Random(shuffle));
                    double[] out = new double[pts.size()];
                    go.await();
                    for(int i : order) out[i] = shared.getSample(seed, pts.get(i)[0], pts.get(i)[1]);
                    return out;
                }));
            }
            go.countDown();
            for(Future<double[]> f : fs) {
                double[] got = f.get();
                int bad = 0;
                String first = null;
                for(int i = 0; i < ref.length; i++) {
                    if(Double.compare(ref[i], got[i]) != 0) {
                        bad++;
                        if(first == null) first = "at " + pts.get(i)[0] + "," + pts.get(i)[1] + ": " + ref[i] + " vs " + got[i];
                    }
                }
                assertEquals(0, bad, type + " trial " + trial + ": " + bad + " of " + ref.length + " samples differ, " + first);
            }
            ex.shutdown();
        }
    }

    @Test
    public void pixelElevation() throws Exception {
        check(DendryReturnType.PIXEL_ELEVATION);
    }

    @Test
    public void pixelLevel() throws Exception {
        check(DendryReturnType.PIXEL_LEVEL);
    }

    @Test
    public void pixelDebug() throws Exception {
        check(DendryReturnType.PIXEL_DEBUG);
    }

    @Test
    public void pixelRiverLegacy() throws Exception {
        check(DendryReturnType.PIXEL_RIVER_LEGACY);
    }
}
