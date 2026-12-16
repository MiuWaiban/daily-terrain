#!/usr/bin/env python3
"""每日地形山水画：三种模式按日期种子轮换（seed%3，各约三分之一）。

- 真实地形（0）：从 AWS Terrain Tiles（Terrarium 编码，公开免密钥）取高程，
  渲染山体阴影 + 高程分层设色图。区域按日期种子随机选取，纯海洋区域自动换种子重试。
- 虚构星球（1）：numpy 多层值噪声生成全球高程场，同一渲染管线出图，
  并自动生成星球档案（名字/参数/小传，全部虚构并在页面标注）。
- 等高线艺术（2）：复用真实地形取数，手写 marching squares 画纯线条等高线
  （米白底 + 墨色线，计曲线加粗，海岸线单独着色，最高点有标记）。
"""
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

def fmt_latlon(clat, clon):
    return f"{abs(clat):.2f}°{'N' if clat >= 0 else 'S'}, {abs(clon):.2f}°{'E' if clon >= 0 else 'W'}"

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

# ---------- 虚构星球模式 ----------

def value_noise(rng, h, w, cells_x, cells_y):
    """经度方向周期平滑的值噪声（全球图左右可拼接）。"""
    grid = rng.random((cells_y + 1, cells_x))
    ys = np.linspace(0, cells_y, h, endpoint=False)
    xs = np.linspace(0, cells_x, w, endpoint=False)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    fy = ys - y0; fx = xs - x0
    sy = fy * fy * (3 - 2 * fy); sx = fx * fx * (3 - 2 * fx)
    x1 = (x0 + 1) % cells_x
    y1 = np.minimum(y0 + 1, cells_y)
    g00 = grid[y0[:, None], x0[None, :]]
    g01 = grid[y0[:, None], x1[None, :]]
    g10 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 * (1 - sx[None, :]) + g01 * sx[None, :]
    bot = g10 * (1 - sx[None, :]) + g11 * sx[None, :]
    return top * (1 - sy[:, None]) + bot * sy[:, None]

def fiction_field(seed):
    """多倍频值噪声生成虚构全球高程场，含极地冰盖；返回 (elev, land_frac, ice_lat)。"""
    rng = np.random.default_rng(seed ^ 0x5EED)
    h = w = 1024
    field = np.zeros((h, w)); amp = 1.0; total = 0.0
    for cx, cy in [(4, 3), (8, 6), (16, 12), (32, 24), (64, 48), (128, 96)]:
        field += amp * value_noise(rng, h, w, cx, cy)
        total += amp; amp *= 0.55
    field /= total
    target_land = float(rng.uniform(0.25, 0.65))
    sea_level = float(np.quantile(field, 1.0 - target_land))
    scale = float(rng.uniform(5000, 9000))
    elev = (field - sea_level) * scale * 2.0
    # 极地冰盖：高纬平滑抬升到雪线以上
    lats = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    ice_lat = float(rng.uniform(62, 78))
    t = np.clip((np.abs(lats) - (ice_lat - 6)) / 10.0, 0, 1)
    ice = (t * t * (3 - 2 * t))[:, None]
    elev = elev * (1 - ice) + (6400 + 400 * field) * ice
    land = float(np.mean(elev > 0))
    return elev, land, ice_lat

SYL = [("se", "赛"), ("li", "琳"), ("na", "娜"), ("ka", "卡"), ("ra", "拉"),
       ("mi", "米"), ("ta", "塔"), ("lo", "洛"), ("vi", "薇"), ("an", "安"),
       ("or", "奥"), ("el", "艾"), ("is", "伊"), ("ur", "乌"), ("ze", "泽"),
       ("no", "诺"), ("fi", "菲"), ("da", "达"), ("sol", "索"), ("lun", "伦"),
       ("ke", "克"), ("ya", "亚"), ("mo", "莫"), ("ri", "莉"), ("sa", "萨"),
       ("ti", "缇"), ("va", "瓦"), ("ni", "妮"), ("ar", "阿尔"), ("en", "恩"),
       ("tha", "萨"), ("rio", "里奥"), ("me", "梅"), ("lu", "露"), ("cy", "西")]

def planet_profile(seed, elev, land, ice_lat):
    rng = np.random.default_rng(seed ^ 0xB10C)
    n_syl = int(rng.integers(2, 4))
    syls = [SYL[int(i)] for i in rng.integers(0, len(SYL), size=n_syl)]
    latin = "".join(s[0] for s in syls).capitalize()
    cn = "".join(s[1] for s in syls)
    diameter = int(rng.integers(4200, 15800))
    gravity = round(float(rng.uniform(0.45, 1.65)), 2)
    rotation = round(float(rng.uniform(9, 42)), 1)
    moons = int(rng.integers(0, 4))
    temp = int(rng.integers(-30, 36))
    atmo = str(rng.choice([
        "氮气与氧气为主，含少量氩", "二氧化碳为主，高层有薄雾",
        "氮气为主，甲烷含量偏高", "氧气含量较高，云层活跃",
        "稀薄氮气大气，昼夜温差大"]))
    max_elev = float(elev.max())
    if land < 0.35:
        terrain = "海洋占主导，陆地多为群岛与狭长大陆，内海与海峡纵横"
    elif max_elev > 6000:
        terrain = "高山带横贯主要大陆，雪峰林立，高原与深谷相间"
    elif land > 0.55:
        terrain = "大陆连绵成片，内陆高原广阔，海岸线相对平直"
    else:
        terrain = "高原与平原相间，半岛与海湾众多"
    if ice_lat < 68:
        climate = "极地冰盖面积广阔，寒带向中纬推进"
    elif temp > 20:
        climate = "整体偏暖，赤道一带雨热充沛"
    elif temp < -10:
        climate = "整体偏冷，冰盖边缘的冻原带很宽"
    else:
        climate = "温带气候为主，四季分明（虚构设定）"
    ecology = str(rng.choice([
        "想象中的低地遍布蓝绿色蕨类森林，浅海有发光的浮游生物带",
        "想象中高原上栖息着耐寒苔原与迁徙兽群",
        "想象中赤道雨林里有滑翔生物在林冠层活动",
        "想象中的沿海湿地是候鸟式飞行生物的停歇地",
        "想象中深海热泉附近有自成一体的生态系统"]))
    bio = f"{cn}的地貌以{terrain}为特征；{climate}。{ecology}。"
    return {"cn": cn, "latin": latin, "diameter": diameter, "gravity": gravity,
            "rotation": rotation, "moons": moons, "temp": temp, "atmo": atmo,
            "bio": bio, "max_elev": max_elev}

# ---------- 等高线艺术模式 ----------

def _smooth(v, passes=2):
    """3x3 可分离平滑 [1,2,1]/4，去掉等高线锯齿。"""
    for _ in range(passes):
        p = np.pad(v, ((1, 1), (1, 1)), mode="edge")
        v = (p[1:-1, :-2] + 2 * p[1:-1, 1:-1] + p[1:-1, 2:]) / 4.0
        p = np.pad(v, ((1, 1), (1, 1)), mode="edge")
        v = (p[:-2, 1:-1] + 2 * p[1:-1, 1:-1] + p[2:, 1:-1]) / 4.0
    return v

def _nice_interval(span, target=26):
    """按高程范围取整间隔，使等高线条数最接近 target。"""
    steps = (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)
    return float(min(steps, key=lambda s: abs(span / s - target)))

# marching squares 段表：边 0=上 1=右 2=下 3=左；角位 TL=1 TR=2 BR=4 BL=8
_MS_SEG = {
    1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)],
    6: [(0, 2)], 7: [(3, 2)], 8: [(2, 3)], 9: [(0, 2)],
    11: [(1, 2)], 12: [(3, 1)], 13: [(0, 1)], 14: [(3, 0)],
}

def _ms_segments(v, level):
    """对高程网格 v 求 level 等值线段（网格坐标）。只遍历被等值线穿过的格子。"""
    above = v >= level
    case = (above[:-1, :-1].astype(np.int8) + above[:-1, 1:].astype(np.int8) * 2
            + above[1:, 1:].astype(np.int8) * 4 + above[1:, :-1].astype(np.int8) * 8)
    ys, xs = np.nonzero((case > 0) & (case < 15))
    segs = []
    for i, j in zip(ys.tolist(), xs.tolist()):
        vtl = v[i, j]; vtr = v[i, j + 1]; vbr = v[i + 1, j + 1]; vbl = v[i + 1, j]
        pts = [None] * 4
        if (vtl < level) != (vtr < level):
            pts[0] = (j + (level - vtl) / (vtr - vtl), float(i))
        if (vtr < level) != (vbr < level):
            pts[1] = (float(j + 1), i + (level - vtr) / (vbr - vtr))
        if (vbl < level) != (vbr < level):
            pts[2] = (j + (level - vbl) / (vbr - vbl), float(i + 1))
        if (vtl < level) != (vbl < level):
            pts[3] = (float(j), i + (level - vtl) / (vbl - vtl))
        c = int(case[i, j])
        if c in (5, 10):  # 鞍点：按中心值决定连接方式
            center_above = (vtl + vtr + vbr + vbl) / 4.0 >= level
            if (c == 5) == center_above:
                pairs = [(3, 0), (1, 2)]
            else:
                pairs = [(0, 1), (2, 3)]
        else:
            pairs = _MS_SEG.get(c, [])
        for a, b in pairs:
            if pts[a] is not None and pts[b] is not None:
                segs.append((pts[a], pts[b]))
    return segs

def render_contour(elev):
    """等高线艺术：米白底 + 墨色线条，计曲线加粗，海岸线蓝灰，最高点标记。
    返回 (Image, interval, n_levels, peak_xy_img, max_elev)。"""
    crop = elev[128:896, 0:1024]  # 与真实地形模式同一取景
    h, w = crop.shape
    grid = crop.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))  # 512x384
    grid = _smooth(grid, passes=2)
    gh, gw = grid.shape
    max_elev = float(grid.max())
    interval = _nice_interval(max_elev, target=24)
    levels = [interval * k for k in range(1, int(max_elev // interval) + 1)]
    has_sea = float(grid.min()) < 0
    out = Image.new("RGB", (1200, 900), (250, 247, 240))
    # 海洋极淡蓝底，衬托陆地线条（仍以线条为主）
    sea_mask = Image.fromarray(((grid <= 0) * 255).astype(np.uint8)).resize((1200, 862), Image.LANCZOS)
    sea_layer = Image.new("RGB", (1200, 862), (232, 240, 244))
    out.paste(sea_layer, (0, 0), sea_mask.point(lambda p: 255 if p > 128 else 0))
    d = ImageDraw.Draw(out)
    sx = 1199.0 / (gw - 1); sy = 861.0 / (gh - 1)
    def draw_level(level, color, width):
        for (x1, y1), (x2, y2) in _ms_segments(grid, level):
            d.line([(x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=color, width=width)
    n_levels = 0
    if has_sea:
        draw_level(0.0, (96, 128, 150), 2)  # 海岸线
        n_levels += 1
    for lv in levels:
        is_index = (round(lv / interval) % 5 == 0)
        draw_level(lv, (120, 92, 58) if is_index else (52, 62, 58), 2 if is_index else 1)
        n_levels += 1
    # 最高点标记
    pi, pj = np.unravel_index(int(np.argmax(grid)), grid.shape)
    px, py = pj * sx, pi * sy
    d.polygon([(px, py - 9), (px - 7, py + 5), (px + 7, py + 5)], fill=(176, 64, 44))
    label = f"{max_elev:.0f} m"
    d.rectangle([px + 9, py - 11, px + 17 + 11 * len(label), py + 13], fill=(250, 247, 240))
    d.text((px + 13, py - 8), label, font=load_font(19), fill=(120, 44, 30))
    # 指北针（加底衬防与线条重叠）
    d.rectangle([1148, 8, 1180, 74], fill=(250, 247, 240))
    d.line([(1162, 46), (1162, 22)], fill=(52, 62, 58), width=2)
    d.polygon([(1162, 14), (1157, 24), (1167, 24)], fill=(52, 62, 58))
    d.text((1155, 48), "N", font=load_font(18), fill=(52, 62, 58))
    return out, interval, n_levels, max_elev

def render(elev, azimuth, equator_green=False, full_frame=False):
    hs = hillshade(elev, azimuth)
    img = tint(elev) * (0.35 + 0.85 * hs[:, :, None])
    sea = elev <= 0
    img[sea] *= 0.75
    if equator_green:
        h = elev.shape[0]
        lats = 90.0 - (np.arange(h) + 0.5) / h * 180.0
        t = np.clip((34.0 - np.abs(lats)) / 14.0, 0, 1)
        w = (t * t * (3 - 2 * t))[:, None] * (~sea)
        img[:, :, 1] = np.clip(img[:, :, 1] * (1 + 0.16 * w), 0, 255)
        img[:, :, 0] *= (1 - 0.09 * w)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    if full_frame:
        return out.resize((1200, 900), Image.LANCZOS)
    return out.crop((0, 128, 1024, 896)).resize((1200, 900), Image.LANCZOS)

def main():
    date_override = os.environ.get("TERRAIN_DATE")
    day = (datetime.strptime(date_override, "%Y-%m-%d").date()
           if date_override else datetime.now(CST).date())
    base_seed = int(hashlib.sha256(day.isoformat().encode()).hexdigest()[:12], 16)
    mode_env = os.environ.get("TERRAIN_MODE", "").lower()
    mode = mode_env if mode_env in ("fiction", "real", "contour") else ("real", "fiction", "contour")[base_seed % 3]
    azimuth = float((base_seed >> 8) % 360)

    if mode == "fiction":
        elev, land, ice_lat = fiction_field(base_seed)
        prof = planet_profile(base_seed, elev, land, ice_lat)
        out = render(elev, azimuth, equator_green=True, full_frame=True)
        caption = f"{day.isoformat()}  FICTION PLANET {prof['latin']}  max {prof['max_elev']:.0f} m"
        today_block = (
            f"![今日虚构星球]({{rel}})\n\n"
            f"🪐 **虚构星球 · {prof['cn']}（{prof['latin']}）**"
            f"——本图为程序生成的虚构星球，非真实天体，参数均为虚构设定。\n\n"
            f"| 直径 | 重力 | 自转周期 | 卫星 | 平均气温 | 海洋占比 | 最高海拔 |\n"
            f"| --- | --- | --- | --- | --- | --- | --- |\n"
            f"| {prof['diameter']} km | {prof['gravity']} g | {prof['rotation']} 小时 | "
            f"{prof['moons']} 颗 | {prof['temp']}°C | {(1-land)*100:.0f}% | {prof['max_elev']:.0f} 米 |\n\n"
            f"大气（虚构）：{prof['atmo']} · 光源方位 {azimuth:.0f}°\n\n"
            f"星球小传：{prof['bio']}")
        summary = f"{day}: FICTION {prof['cn']}({prof['latin']}) land {land:.2f} max {prof['max_elev']:.0f}m"
    else:
        result = None
        for i in range(40):
            result = pick_region(base_seed + i * 7919)
            if result is not None:
                break
        if result is None:
            raise SystemExit("多次重试仍未找到陆地区域")
        elev, clon, clat, land = result
        if mode == "contour":
            out, interval, n_levels, max_elev = render_contour(elev)
            caption = (f"{day.isoformat()}  CONTOUR  center {clat:.2f}N {clon:.2f}E  "
                       f"max {max_elev:.0f} m  interval {interval:.0f} m")
            today_block = (f"![今日等高线艺术]({{rel}})\n\n"
                           f"〰️ **等高线艺术** · 区域中心：{fmt_latlon(clat, clon)} · "
                           f"最高海拔 {max_elev:.0f} 米 · 等高线间隔 {interval:.0f} 米 · "
                           f"共 {n_levels} 条（计曲线加粗、蓝灰为海岸线，红三角为最高点）")
            summary = f"{day}: CONTOUR center {clat:.2f},{clon:.2f} max {max_elev:.0f}m interval {interval:.0f}m levels {n_levels}"
        else:
            out = render(elev, azimuth)
            max_elev = float(elev.max())
            caption = f"{day.isoformat()}  center {clat:.2f}N {clon:.2f}E  max {max_elev:.0f} m"
            today_block = (f"![今日地形山水画]({{rel}})\n\n"
                           f"🌍 **真实地形** · 区域中心：{fmt_latlon(clat, clon)} · "
                           f"最高海拔 {max_elev:.0f} 米 · 陆地占比 {land*100:.0f}% · 光源方位 {azimuth:.0f}°")
            summary = f"{day}: center {clat:.2f},{clon:.2f} max {max_elev:.0f}m land {land:.2f}"

    d = ImageDraw.Draw(out)
    d.rectangle([0, 862, 1200, 900], fill=(12, 16, 20))
    d.text((16, 872), caption, font=load_font(20), fill=(225, 235, 225))
    out_dir = f"terrain/{day:%Y}/{day:%m}"
    os.makedirs(out_dir, exist_ok=True)
    rel = f"{out_dir}/{day.isoformat()}.jpg"
    out.save(rel, quality=90)

    readme = open("README.md", encoding="utf-8").read()
    today_block = today_block.format(rel=rel)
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
    print(f"{summary} -> {rel}")

if __name__ == "__main__":
    main()
