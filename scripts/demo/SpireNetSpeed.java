package spirenet.demo;

import com.badlogic.gdx.Gdx;
import com.evacipated.cardcrawl.modthespire.lib.SpireInstrumentPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePrefixPatch;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.helpers.input.InputHelper;
import java.util.Arrays;
import java.util.Locale;
import javassist.CannotCompileException;
import javassist.expr.ExprEditor;
import javassist.expr.MethodCall;
import org.lwjgl.opengl.Display;

/**
 * Demo extension of stsrecorder. Keep the recorder's fixed 1/60 s ticks and
 * all update hooks. Draw once after 1-4 updates, only during a live game.
 */
@SpirePatch(clz = CardCrawlGame.class, method = "render")
public final class SpireNetSpeed {
    private static final int RATE = Integer.parseInt(
        System.getenv().getOrDefault("SPIRENET_DEMO_RATE", "1"));
    private static int sceneW, sceneH, windowW, windowH, x, y, w, h;
    private static final long[] frames = new long[300];
    private static int count, slow;
    private static long previous, elapsed;

    // The game creates its camera and BaseMod render target once. Only scale
    // the final viewport, never recreate gameplay objects during a resize.
    @SpirePrefixPatch
    public static void beforeRender() {
        int width = Gdx.graphics.getBackBufferWidth();
        int height = Gdx.graphics.getBackBufferHeight();
        if (width <= 0 || height <= 0) return;
        if (sceneW == 0) {
            sceneW = width;
            sceneH = height;
            if (!Display.isFullscreen()) Display.setResizable(true);
            System.out.println("[SpireNetSpeed] rate=" + RATE
                + " canvas=" + sceneW + "x" + sceneH
                + " resizable=" + Display.isResizable()
                + " language=" + Settings.language
                + " delta=" + Gdx.graphics.getDeltaTime());
        }
        if (width != windowW || height != windowH) {
            fit(width, height);
        }
        Gdx.gl.glViewport(x, y, w, h);
        recordFrame();
    }

    static void fit(int width, int height) {
        windowW = width;
        windowH = height;
        double scale = Math.min((double) width / sceneW, (double) height / sceneH);
        w = Math.max(1, (int) Math.round(sceneW * scale));
        h = Math.max(1, (int) Math.round(sceneH * scale));
        x = (width - w) / 2;
        y = (height - h) / 2;
    }

    // LWJGL input starts in the upper left, OpenGL in the lower left.
    public static int pointerX(int px) {
        return w == 0 ? px : (int) Math.floor((px - x) * (double) sceneW / w);
    }

    public static int pointerY(int py) {
        return h == 0 ? py : (int) Math.floor((py - (windowH - h - y)) * (double) sceneH / h);
    }

    @SpirePatch(clz = InputHelper.class, method = "updateFirst")
    public static class Pointer {
        @SpireInstrumentPatch
        public static ExprEditor Instrument() {
            return new ExprEditor() {
                @Override
                public void edit(MethodCall call) throws CannotCompileException {
                    if (!call.getClassName().equals("com.badlogic.gdx.Input")
                            || !call.getSignature().equals("()I")) return;
                    String name = call.getMethodName();
                    if (name.equals("getX"))
                        call.replace("{ $_ = spirenet.demo.SpireNetSpeed.pointerX($proceed($$)); }");
                    else if (name.equals("getY"))
                        call.replace("{ $_ = spirenet.demo.SpireNetSpeed.pointerY($proceed($$)); }");
                }
            };
        }
    }

    // The recorder fixes Gdx delta to 1/60 even when rendering stalls.
    // Measure actual intervals on the render thread without per-frame I/O.
    private static void recordFrame() {
        if (CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY) {
            previous = elapsed = 0;
            count = slow = 0;
            return;
        }
        long now = System.nanoTime();
        if (previous == 0) {
            previous = now;
            return;
        }
        long dt = now - previous;
        previous = now;
        frames[count++] = dt;
        elapsed += dt;
        if (dt > 33333333L) slow++;
        if (count < frames.length) return;
        Arrays.sort(frames);
        System.out.printf(Locale.ROOT,
            "[SpireNetFrames] window=%dx%d viewport=%dx%d active=%s fps=%.1f p95_ms=%.1f max_ms=%.1f over33ms=%d/%d%n",
            windowW, windowH, w, h, Display.isActive(), count * 1e9 / elapsed,
            frames[count * 95 / 100 - 1] / 1e6, frames[count - 1] / 1e6, slow, count);
        count = slow = 0;
        elapsed = 0;
    }

    public static int ticks() {
        if (CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY) return 1;
        return RATE >= 1 && RATE <= 4 ? RATE : 1;
    }

    @SpireInstrumentPatch
    public static ExprEditor Instrument() {
        return new ExprEditor() {
            @Override
            public void edit(MethodCall call) throws CannotCompileException {
                if (call.getClassName().equals("com.megacrit.cardcrawl.core.CardCrawlGame")
                        && call.getMethodName().equals("update") && call.getSignature().equals("()V")) {
                    call.replace("{ int n = spirenet.demo.SpireNetSpeed.ticks();"
                        + " $proceed($$);"
                        + " for (int i = 1; i < n && spirenet.demo.SpireNetSpeed.ticks() > 1; i++)"
                        + " { $proceed($$); } }");
                }
            }
        };
    }
}
