package spirenet.demo;

/** Clock for the spectator window. Does not change the recorder's 1/60 s tick. */
final class FramePacer {
    private static final long SECOND = 1_000_000_000L;
    private int rate;
    private int hz, cap;
    private long previous, started, cpuStart, busy;
    private int samples, missed, heavy, light;
    private double debt, smooth;
    int ticks = 1;
    float animation = 1f / 60;
    double cpuMs, workMs;

    FramePacer(int rate) {
        this.rate = rate;
        refresh(60);
    }

    int cap() { return cap; }
    int hz() { return hz; }

    void speed(int value) {
        if (value == rate) return;
        rate = value;
        change(ceiling());
    }

    void freeze() {
        // Do not accumulate time or count a pause as render-thread overload.
        previous = started = 0;
        debt = 0;
        heavy = light = ticks = 0;
        smooth = 1.0 / cap;
        animation = 0;
    }

    // Stay within the monitor's refresh rate. Do not draw the same logic
    // state hundreds of times on a high refresh display at 1x.
    private int ceiling() { return Math.min(hz, 60 * rate); }

    void refresh(int value) {
        if (value < 24 || value > 1000) value = 60;
        if (hz == value) return;
        hz = value;
        change(ceiling());
    }

    private void change(int next) {
        cap = next;
        heavy = light = 0;
        started = previous = 0;
        debt = 0;
        smooth = 1.0 / cap;
    }

    void begin(long now, boolean playing) {
        if (!playing) {
            previous = started = 0;
            heavy = light = 0;
            debt = 0;
            smooth = 1.0 / cap;
            ticks = 1;
            animation = 1f / 60;
            return;
        }
        double period = 1.0 / cap;
        double dt = previous == 0 ? period : (now - previous) / (double) SECOND;
        previous = now;
        // A loading screen or a modal border drag must never cause a burst
        // of actions on the first visible frame afterwards.
        if (dt <= 0 || dt > 2.5 * period) {
            dt = period;
            debt = 0;
        }
        debt += dt * 60 * rate;
        int maxSteps = (int) Math.ceil(60.0 * rate / cap) + 1;
        ticks = Math.max(0, Math.min(maxSteps, (int) Math.round(debt)));
        debt = Math.min(0.5, debt - ticks);
        // Spine updates once per draw. Blend short timing jitter without
        // letting one stalled frame skip a whole attack.
        smooth += 0.18 * (Math.min(dt, period * 1.4) - smooth);
        animation = (float) (smooth * rate);
    }

    // CPU time includes the rest of the render thread, work time is the
    // update+draw interval before LWJGL waits for its cap / vertical sync.
    void observe(long now, long cpuNow, long work, long interval) {
        if (started == 0) {
            started = now;
            cpuStart = cpuNow;
            busy = 0;
            samples = missed = 0;
            return;
        }
        long period = SECOND / cap;
        if (interval > 0 && interval < Math.max(100_000_000L, 3 * period)) {
            samples++;
            busy += Math.min(work, 2 * period);
            if (interval > 1.45 * period) missed++;
        }
        if (now - started < SECOND) return;
        started = 0;
        if (samples < 10) return;
        double cpu = cpuStart >= 0 && cpuNow > cpuStart ? (cpuNow - cpuStart) / (double) samples : 0;
        double cost = Math.max(cpu, (double) busy / samples);
        cpuMs = cpu / 1e6;
        workMs = (double) busy / samples / 1e6;
        // Require sustained pressure. One large GC or room load cannot
        // trigger a downgrade. Recover only with headroom at the next cap.
        int floor = Math.min(30, ceiling());
        int lower = Math.max(floor, (int) Math.round(hz / (Math.round((double) hz / cap) + 1.0)));
        int higher = Math.min(ceiling(), (int) Math.round(hz / (double) Math.max(1, Math.round((float) hz / cap) - 1)));
        boolean overloaded = cost > period * 0.90 || missed * 5 > samples;
        heavy = overloaded ? heavy + 1 : 0;
        light = !overloaded && missed * 20 <= samples && cost * higher < 0.75 * SECOND ? light + 1 : 0;
        if (heavy >= 2 && lower < cap) change(lower);
        else if (light >= 4 && higher > cap) change(higher);
    }
}
