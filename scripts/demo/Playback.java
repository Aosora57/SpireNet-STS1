package spirenet.demo;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/** Render thread owns these controls. Python reads one complete snapshot per change. */
final class Playback {
    static final int RUN = 0, PAUSE = 1, STEP = 2;
    private final Path folder;
    private int held, revision;
    private long frozenSince, frozenNanos, nextPreview;
    private String preview = "";
    private boolean initialized;
    int rate, phase;
    boolean rewards;

    Playback(int initial, Path folder) {
        this.folder = folder;
        rate = initial;
    }

    boolean paused() { return phase == PAUSE; }

    // Bits 0..6 are F1..F7. A held key, including a key held across a focus
    // change, must not generate repeated commands.
    void keys(int mask, boolean active, boolean playing, long now) {
        int pressed = mask & ~held;
        held = mask;
        if (!active || !playing) pressed = 0;
        int before = phase;
        if (!playing) phase = RUN;
        if (pressed == 0 && initialized && before == phase) return;
        for (int i = 0; i < 4; i++) if ((pressed & (1 << i)) != 0) rate = i + 1;
        if ((pressed & 16) != 0) phase = paused() ? RUN : PAUSE;
        else if ((pressed & 32) != 0) phase = STEP;
        if ((pressed & 64) != 0) rewards = !rewards;
        publish(before, now);
    }

    // CommunicationMod publishes one stable state after an accepted command.
    // Stop immediately, even if the current draw budget contains more ticks.
    void reply(boolean cardReward, long now) {
        if (paused() || !(phase == STEP || (rewards && cardReward))) return;
        int before = phase;
        phase = PAUSE;
        publish(before, now);
    }

    private void publish(int before, long now) {
        if (before == PAUSE && !paused()) frozenNanos += Math.max(0, now - frozenSince);
        if (before != PAUSE && paused()) frozenSince = now;
        initialized = true;
        preview = "";
        nextPreview = 0;
        String state = rate + " " + phase + " " + frozenNanos + " " + (++revision);
        if (folder != null) {
            Path tmp = folder.resolve("playback.tmp");
            try {
                Files.write(tmp, state.getBytes(StandardCharsets.US_ASCII));
                Files.move(tmp, folder.resolve("playback.state"),
                    StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (IOException e) {
                // Retry on the next draw if Windows held the old file open.
                initialized = false;
                if (revision == 1 || revision % 120 == 0)
                    System.out.println("[SpireNetControl] write failed " + e);
                return;
            }
        }
        System.out.println("[SpireNetControl] rate=" + rate + " phase=" + phase
            + " autoReward=" + rewards + " revision=" + revision + " pausedMs=" + frozenNanos / 1000000);
    }

    String title(long now) {
        if (paused() && folder != null && preview.isEmpty() && now >= nextPreview) {
            nextPreview = now + 100_000_000L;
            Path file = folder.resolve("next.txt");
            try {
                if (Files.isRegularFile(file)) {
                    String text = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
                    String prefix = revision + " ";
                    if (text.startsWith(prefix)) preview = text.substring(prefix.length());
                }
            } catch (IOException retryOnNextPoll) { /* A preview is optional. */ }
        }
        String mode = paused() ? "已暂停" : phase == STEP ? "单步中" : "播放中";
        return "Slay the Spire  |  SpireNet  " + rate + "×  " + mode
            + (preview.isEmpty() ? "" : "  |  AI 下一步  " + preview)
            + "  |  F1–F4 倍速   F5 " + (paused() ? "继续" : "暂停")
            + "   F6 单步   F7 选牌暂停" + (rewards ? "开" : "关");
    }
}
