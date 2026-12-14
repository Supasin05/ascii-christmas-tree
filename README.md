# 3D Rotating ASCII Christmas Tree

A real-time **24-bit True Color 3D ASCII Christmas Tree** rendered directly in your terminal using **Python 3** and **NumPy**.

## Features
- **Progressive growth intro**: Starts from a snowy circular floor disk with falling snow, then grows the trunk, drooping pine branches, snow-dusted tips, ornaments, lights, wrapped gifts, and golden star topper.
- **Full 3D point-cloud lighting & Z-buffer**: Perspective camera, directional + specular shading, emissive light halos, and depth-occluded 3D snowfall.
- **Smooth ~30 FPS terminal rendering**: Buffered ANSI 24-bit color output in the alternate screen buffer with automatic window-resize support.
- **Minimal HUD overlay**: Live elapsed timer, rotation angle, active fairy light count (`170`), and rendered ASCII letter count.

## Usage

### Terminal Version (Python + NumPy)
```bash
python3 /home/supasin/develop/ascii-christmas-tree/tree.py
```

### Web Version (Browser 60 FPS + Split Code Mode)
```bash
cd /home/supasin/develop/ascii-christmas-tree && python3 -m http.server 8080
# Open http://localhost:8080
```
- Drag with mouse to orbit/tilt the camera.
- Click **Split Code** (or press `c`) for the Shorts-style live code-typing split screen.

### CLI Options
| Option | Default | Description |
| --- | --- | --- |
| `--fps` | `30` | Target frames per second |
| `--speed` | `24` | Rotation speed in degrees/second |
| `--no-intro` | `false` | Skip the bottom-to-top growth animation |
| `--label TEXT` | `ASCII Christmas Tree · 2026` | Custom caption shown in the bottom-left HUD |
| `--seed INT` | `2026` | Random seed for reproducible foliage & lights |
| `--duration SEC` | `0` | Optional auto-exit timer in seconds (`0` = infinite) |
| `--benchmark` | `false` | Run a headless render benchmark |

### Keyboard Controls
- `Space` — Pause / resume rotation
- `r` — Replay progressive growth animation from `t = 0s`
- `s` — Toggle falling 3D snow
- `+` / `-` — Adjust rotation speed
- `q` or `Ctrl+C` — Quit cleanly
