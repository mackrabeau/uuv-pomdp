"""Watch a running experiment in uuv_viz.

    live = LiveView(enabled=True, build_dir="uuvsim/build")   # opens the viewer
    ep.run_until(t, frame=live.frame("k1_dest_700000"))       # per episode

Each episode writes snapshots of itself to a temporary folder and the viewer
reads them: it shows the real run, not a second simulation. Closing the viewer
does not affect the run. Disabled, `frame` returns "" and nothing is written.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path


def find_viewer(build_dir):
    """Path of the built uuv_viz, or None."""
    for rel in ("Release/uuv_viz.exe", "uuv_viz.exe", "uuv_viz", "Release/uuv_viz"):
        path = Path(build_dir) / rel
        if path.is_file():
            return path.resolve()
    return None


class LiveView:
    def __init__(self, enabled, build_dir):
        self.dir = None
        if not enabled:
            return
        exe = find_viewer(build_dir)
        if exe is None:
            print(f"live view off: no uuv_viz in {build_dir} (build it with cmake, see uuvsim/README.md)", flush=True)
            return
        folder = Path(tempfile.mkdtemp(prefix="uuvsim_live_"))
        # own process group, so Ctrl+C in the terminal stops the run but not the viewer
        kw = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
              else {"start_new_session": True})
        try:
            subprocess.Popen([str(exe), "--watch", str(folder)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        except OSError as e:
            print(f"live view off: could not start {exe}: {e}", flush=True)
            folder.rmdir()
            return
        self.dir = folder
        amp = "& " if os.name == "nt" else ""  # PowerShell needs it to run a quoted path
        print(f'live view on. To reopen the viewer: {amp}"{exe}" --watch "{folder}"', flush=True)

    def frame(self, name):
        """Snapshot file for one episode ("" when live view is off)."""
        return str(self.dir / f"{name}.frame") if self.dir else ""
