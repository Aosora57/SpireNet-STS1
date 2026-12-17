"""Run a headless Java/Python pipe round trip in a temporary directory. Never loads the game."""

import json
import socket
import subprocess
import tempfile
import secrets
from pathlib import Path
from unittest.mock import patch
from replay import ROOT, TOOL, SANDBOX
from oracle import launch

JAVA = r"""
import java.io.*;
import java.util.Properties;
public class RelayProbe {
    public static void main(String[] args) throws Exception {
        Properties props=new Properties();
        try (InputStream in=new FileInputStream(args[0])){props.load(in);}
        Process child=new ProcessBuilder(props.getProperty("command").split("\\s+")).redirectError(ProcessBuilder.Redirect.INHERIT).start();
        try {
            BufferedReader reader=new BufferedReader(new InputStreamReader(child.getInputStream()));
            PrintWriter writer=new PrintWriter(child.getOutputStream(),true);
            if (!"ready".equals(reader.readLine())) throw new IOException("not ready");
            writer.println("{\"probe\":1}");
            if (!"state".equals(reader.readLine())) throw new IOException("incorrect command");
            writer.close();
        } finally {child.destroy();}
    }
}
"""


def main():
    if launch.TRUTH_ROOT.resolve() != SANDBOX.resolve():
        raise RuntimeError("unexpected path")
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp, socket.socket() as listen:
        work = Path(tmp)
        listen.bind(("127.0.0.1", 0))
        listen.listen(1)
        listen.settimeout(12)
        token = secrets.token_hex(16)
        with (
            patch.object(launch, "appdata_dir", return_value=work),
            patch.object(launch, "write_display_config"),
        ):
            cfg = launch.write_communication_mod_config(
                ["--port", str(listen.getsockname()[1]), "--token", token]
            )
            env = launch.child_env()
        source = work / "RelayProbe.java"
        source.write_text(JAVA, encoding="ascii")
        java = launch.java_exe()
        subprocess.run(
            [
                java,
                "-Djava.awt.headless=true",
                "-jar",
                TOOL / "vendor/dl/ecj-3.26.0.jar",
                "-8",
                "-nowarn",
                source,
            ],
            cwd=work,
            env=env,
            check=True,
            timeout=30,
        )
        with subprocess.Popen(
            [java, "-Djava.awt.headless=true", "-cp", work, "RelayProbe", cfg], cwd=work, env=env
        ) as p:
            try:
                conn, _ = listen.accept()
                conn.settimeout(10)
                with conn, conn.makefile("rwb", buffering=0) as f:
                    hello = json.loads(f.readline())
                    assert hello["t"] == "hello" and hello["token"] == token
                    state = json.loads(f.readline())
                    assert json.loads(state["line"]) == {"probe": 1}
                    f.write(b'{"t":"cmd","seq":1,"cmd":"state"}\n')
                    if p.wait(timeout=10) != 0:
                        raise RuntimeError("probe failed")
            finally:
                if p.poll() is None:
                    p.kill()
        print("Java 8 properties -> Python relay -> localhost -> Java pipe OK. No game loaded.")


if __name__ == "__main__":
    main()
