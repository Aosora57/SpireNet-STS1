package spirenet.demo;

/** No game, GL context, clock or input devices required. */
public class FramePacerTest {
    private static final long SEC = 1000000000L;

    private static void check(boolean pass, String reason) {
        if (!pass) throw new AssertionError(reason);
    }

    private static void clock(int hz, int rate) {
        FramePacer p = new FramePacer(rate);
        p.refresh(hz);
        check(p.cap() == Math.min(hz, 60 * rate), "refresh cap");
        long total = 0;
        double animation = 0;
        for (int i = 0; i < 10 * p.cap(); i++) {
            long jitter = (i % 2 == 0 ? 1 : -1) * 250000L;
            p.begin(SEC + i * SEC / p.cap() + jitter, true);
            total += p.ticks;
            animation += p.animation;
        }
        check(Math.abs(total - 600 * rate) <= 1, "logical speed at " + hz + " Hz");
        check(Math.abs(animation - 10 * rate) < 0.02, "animation drift");
        p.begin(15 * SEC, true);
        check(p.ticks <= Math.ceil(60.0 * rate / p.cap()) + 1, "catch-up burst");
        p.begin(16 * SEC, false);
        check(p.ticks == 1, "normal menu update");
    }

    public static void main(String[] args) {
        Playback c = new Playback(3, null);
        c.keys(16, false, true, SEC);
        c.keys(16, true, true, SEC);
        check(!c.paused(), "background shortcuts and held keys ignored");
        c.keys(0, true, true, SEC);
        c.keys(16, true, true, SEC);
        c.keys(16, true, true, 2 * SEC);
        check(c.paused(), "held F5 must not resume");
        c.keys(1, true, true, 3 * SEC);
        check(c.paused() && c.rate == 1, "changing speed preserves pause");
        c.keys(32, true, true, 70 * SEC);
        check(c.phase == Playback.STEP, "step released");
        c.reply(false, 71 * SEC);
        check(c.paused(), "pause again on next decision");
        c.keys(16, true, true, 72 * SEC);
        c.reply(true, 73 * SEC);
        check(!c.paused(), "reward pause off by default");
        c.keys(64, true, true, 74 * SEC);
        c.reply(false, 75 * SEC);
        check(!c.paused(), "other decisions are not rewards");
        c.reply(true, 76 * SEC);
        check(c.paused(), "pause at reward");
        FramePacer resume = new FramePacer(3);
        resume.begin(SEC, true);
        resume.freeze();
        check(resume.ticks == 0 && resume.animation == 0, "frozen logic and animation");
        resume.speed(2);
        resume.begin(90 * SEC, true);
        check(resume.ticks == 2, "no backlog after pause");
        for (int hz : new int[]{30, 59, 60, 75, 90, 120, 144, 165, 240})
            for (int rate = 1; rate <= 4; rate++) clock(hz, rate);
        FramePacer p = new FramePacer(3);
        long t = SEC, cpu = 0;
        for (int i = 0; i < 150; i++) {
            t += 16666667;
            cpu += 15500000;
            p.observe(t, cpu, 1000000, 16666667);
        }
        check(p.cap() == 30, "sustained thread saturation");
        for (int i = 0; i < 250; i++) {
            t += SEC / p.cap();
            cpu += 3000000;
            p.observe(t, cpu, 3000000, SEC / p.cap());
        }
        check(p.cap() == 60, "load recovery");
        p.refresh(144);
        check(p.cap() == 144, "monitor change");
        for (int i = 0; i < 350; i++) {
            t += 7000000;
            p.observe(t, -1, 6600000, 7000000);
        }
        check(p.cap() == 72, "work time fallback");
        p.refresh(0);
        check(p.cap() == 60, "unknown monitor");
        System.out.println("36 rate/refresh combinations and load transitions passed");
    }
}
