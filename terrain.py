#!/usr/bin/env python3
"""每日地形山水画：从 AWS Terrain Tiles（Terrarium 编码，公开免密钥）取高程，
渲染山体阴影 + 高程分层设色图。区域按日期种子随机选取，纯海洋区域自动换种子重试。"""
import hashlib, io, math, os, urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CST = timezone(timedelta(hours=8))
TILE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
Z = 8
N = 4  # 4x4 瓦片

def fetch_tile(z, x, y):
    n = 2 ** z
    x %= n
    if y < 0 or y >= n:
        return None
    req = urllib.request.Request(TILE.format(z=z, x=x, y=y), headers={"User-Agent": "daily-terrain/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")

def decode(img):
    a = np.asarray(img).astype(np.float64)
    return a[:, :, 0] * 256.0 + a[:, :, 1] + a[:, :, 2] / 256.0 - 32768.0

def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(max(-85.0, min(85.0, lat)))
    y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y

def tile_center_lonlat(z, x, y):
    n = 2 ** z
    lon = (x + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 0.5) / n))))
    return lon, lat

def pick_region(seed_int):
    """按种子选区域中心，取 4x4 瓦片拼高程；陆地占比不足返回 None。"""
    rng = np.random.default_rng(seed_int)
    lon = float(rng.uniform(-180, 180))
    lat = float(rng.uniform(-55, 65))
    cx, cy = lonlat_to_tile(lon, lat, Z)
    elev = np.zeros((256 * N, 256 * N), dtype=np.float64)
    for dy in range(N):
        for dx in range(N):
            img = fetch_tile(Z, cx - N // 2 + dx, cy - N // 2 + dy)
            if img is None:
                return None
            elev[dy * 256:(dy + 1) * 256, dx * 256:(dx + 1) * 256] = decode(img)
    land = float(np.mean(elev > 0))
    if land < 0.15:
        return None
    clon, clat = tile_center_lonlat(Z, cx, cy)
    return elev, clon, clat, land

def hillshade(elev, azimuth_deg, altitude_deg=45.0, cellsize=300.0):
    az = math.radians(360.0 - azimuth_deg + 90.0)
    alt = math.radians(altitude_deg)
    dy, dx = np.gradient(elev, cellsize, cellsize)
    slope = np.arctan(np.sqrt(dx * dx + dy * dy))
    aspect = np.arctan2(-dy, dx)
    hs = (math.sin(alt) * np.cos(slope) +
          math.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    return np.clip(hs, 0, 1)

# 高程分层设色表（海拔米 -> RGB）
STOPS = [
    (-500, (38, 70, 110)), (0, (64, 110, 150)), (2, (120, 170, 120)),
    (200, (140, 185, 110)), (500, (180, 200, 120)), (1000, (210, 190, 130)),
    (2000, (190, 150, 100)), (3000, (160, 115, 80)), (4500, (140, 110, 95)),
    (6000, (200, 195, 190)), (8000, (255, 255, 255)),
]

def tint(elev):
    xs = np.array([s[0] for s in STOPS], dtype=np.float64)
    out = np.zeros(elev.shape + (3,), dtype=np.float64)
    for c in range(3):
        ys = np.array([s[1][c] for s in STOPS], dtype=np.float64)
        out[:, :, c] = np.interp(elev, xs, ys)
    return out

def load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def main():
    day = datetime.now(CST).date()
    base_seed = int(hashlib.sha256(day.isoformat().encode()).hexdigest()[:12], 16)
    result = None
    for i in range(40):
        result = pick_region(base_seed + i * 7919)
        if result is not None:
            break
    if result is None:
        raise SystemExit("多次重试仍未找到陆地区域")
    elev, clon, clat, land = result
    azimuth = float((base_seed >> 8) % 360)
    hs = hillshade(elev, azimuth)
    img = tint(elev) * (0.35 + 0.85 * hs[:, :, None])
    # 海洋压暗偏蓝
    sea = elev <= 0
    img[sea] *= 0.75
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    out = out.crop((0, 128, 1024, 896)).resize((1200, 900), Image.LANCZOS)
    max_elev = float(elev.max())
    d = ImageDraw.Draw(out)
    caption = f"{day.isoformat()}  center {clat:.2f}N {clon:.2f}E  max {max_elev:.0f} m"
    d.rectangle([0, 862, 1200, 900], fill=(12, 16, 20))
    d.text((16, 872), caption, font=load_font(20), fill=(225, 235, 225))
    out_dir = f"terrain/{day:%Y}/{day:%m}"
    os.makedirs(out_dir, exist_ok=True)
    rel = f"{out_dir}/{day.isoformat()}.jpg"
    out.save(rel, quality=90)

    readme = open("README.md", encoding="utf-8").read()
    today_block = (f"![今日地形山水画]({rel})\n\n"
                   f"区域中心：{clat:.2f}°N, {clon:.2f}°E · 最高海拔 {max_elev:.0f} 米 · "
                   f"陆地占比 {land*100:.0f}% · 光源方位 {azimuth:.0f}°")
    import re
    block = f"<!-- TODAY:START -->\n{today_block}\n<!-- TODAY:END -->"
    if "<!-- TODAY:START -->" in readme:
        readme = re.sub(r"<!-- TODAY:START -->.*?<!-- TODAY:END -->", block, readme, flags=re.S)
    arch = []
    for root, _, files in os.walk("terrain"):
        for fn in files:
            if fn.endswith(".jpg"):
                arch.append(os.path.join(root, fn).replace(os.sep, "/"))
    arch_lines = "\n".join(f"- [{p.split('/')[-1][:-4]}]({p})" for p in sorted(arch, reverse=True))
    if "<!-- ARCHIVE:START -->" in readme:
        readme = re.sub(r"<!-- ARCHIVE:START -->.*?<!-- ARCHIVE:END -->",
                        f"<!-- ARCHIVE:START -->\n{arch_lines}\n<!-- ARCHIVE:END -->", readme, flags=re.S)
    open("README.md", "w", encoding="utf-8").write(readme)
    print(f"{day}: center {clat:.2f},{clon:.2f} max {max_elev:.0f}m land {land:.2f} -> {rel}")

if __name__ == "__main__":
    main()
