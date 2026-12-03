import pathlib

for path in ["experiments/plot_poster_figures.py", "poster/assets/github_qr.py"]:
    p = pathlib.Path(path)
    if not p.exists():
        continue
    t = p.read_text(encoding="utf-8")
    t = t.replace("#632B3D", "#1A2744").replace("#FAF7F2", "#F5F7FA").replace("#C98791", "#4A90D9")
    p.write_text(t, encoding="utf-8")
    print(f"Updated {path}")

# Recolour QR code PNG: black pixels -> #1A2744, white pixels -> #F5F7FA
from PIL import Image
import numpy as np

src = r"C:\Users\Mohan Sai Charan\.gemini\antigravity\brain\6921242e-efe2-422b-90d1-a5dde21fc8d2\.user_uploaded\media_1796044550494_eef717df.png"
img = Image.open(src).convert("RGBA")
arr = np.array(img)
mask_dark = (arr[:,:,0] < 128) & (arr[:,:,3] > 128)
out = np.zeros_like(arr)
out[:] = [245, 247, 250, 255]   # #F5F7FA background
out[mask_dark] = [26, 39, 68, 255]  # #1A2744 dark modules
Image.fromarray(out).save("poster/assets/github_qr.png")
print("QR code recoloured to Deep Navy palette")

# Also update figures script
p = pathlib.Path("experiments/plot_poster_figures.py")
t = p.read_text(encoding="utf-8")
t = t.replace("#632B3D", "#1A2744").replace("#FAF7F2", "#F5F7FA").replace("#C98791", "#4A90D9")
p.write_text(t, encoding="utf-8")
print("Figure script palette updated")
