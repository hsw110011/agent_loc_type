"""Node 3b：树冠遮挡双口连通检测（detect_occluded_roads）。

利用 SegEarth-OV3 整图细分语义（区分 tree 与 grass，也支持外部 9 类细分 GeoTIFF）：
1. 筛出前方直接进入树冠（tree）的悬空路端；
2. 配对常规距离（25–360 m）与长距共线纯树冠走廊（360–900 m）的候选双口，排除穿越建筑、水体或大片草坪的假对；
3. 以 A、B 两口为对角（外扩 45 m 上下文）紧裁剪，送本地 Qwen（原始 RGB + A/B 标注图 + 细分语义图）；
4. 对 VLM 确认连通的走廊用三次 Hermite 曲线连接，沿线按基准块尺寸直接生成退化 Patch，写入
   state/occluded_road_bridges.json，供 Node 8 直接融合（跳过 Node 5/6/7）。
"""
from __future__ import annotations

import logging
import math
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..global_config import GlobalPreprocessConfig, PIPELINE_VERSION
from ..io import load_manifest, open_image, read_json, relative_path, resolve_path, write_json
from .. import output_layout as layout
from ..state import PreprocessState
from ..utils.result_publication import protect_stage_outputs
from ..utils import vlm_review_inputs as vi

IMAGE_LABELS = [
    '第 1 张：原始无标注 RGB 影像',
    '第 2 张：叠加已有道路与 A/B 方向标注图',
    '第 3 张：细分语义分割图（红=道路、深绿=树冠、浅绿=草坪、蓝=建筑、青蓝=水体、淡紫=停车场、浅粉=人行道、黄=车辆）',
]

# SegEarth-OV3 原生细分 10 类（percection_tool/segearth_ov3/inference.py PROMPTS）
SEGEARTH_7CLS = {
    'bareland': {0}, 'grass': {1}, 'road': {2}, 'car': {3}, 'tree': {4},
    'cropland': {5}, 'building': {6}, 'parking': {7}, 'sidewalk': {8}, 'water': {9},
}
# 统一着色表（内部规范化展示）
DISPLAY_PALETTE = {
    'background': (210, 180, 140),
    'bareland': (200, 175, 135),
    'grass': (150, 235, 100),
    'road': (230, 60, 60),
    'car': (255, 220, 0),
    'tree': (20, 100, 35),
    'water': (40, 180, 220),
    'cropland': (180, 200, 90),
    'building': (60, 90, 220),
    'parking': (185, 130, 210),
    'sidewalk': (235, 170, 170),
    'ignore': (35, 35, 35),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _class_groups_from_tags(tags: dict[str, str]) -> dict[str, set[int]] | None:
    """从 GeoTIFF tags（如 class_2='grass', class_5='tree'）解析细分语义类别映射。"""
    groups: dict[str, set[int]] = {k: set() for k in ('bareland', 'grass', 'road', 'car', 'tree', 'cropland', 'building', 'water')}
    found = False
    for key, raw_name in tags.items():
        if not key.startswith('class_'):
            continue
        try:
            cid = int(key.split('_', 1)[1])
        except ValueError:
            continue
        name = str(raw_name).lower()
        found = True
        if 'tree' in name or 'forest' in name:
            groups['tree'].add(cid)
        elif 'grass' in name:
            groups['grass'].add(cid)
        elif 'road' in name:
            groups['road'].add(cid)
        elif 'build' in name or 'roof' in name or 'house' in name:
            groups['building'].add(cid)
        elif 'water' in name or 'river' in name:
            groups['water'].add(cid)
        elif 'car' in name or 'vehicle' in name:
            groups['car'].add(cid)
        elif 'crop' in name:
            groups['cropland'].add(cid)
        elif 'bare' in name:
            groups['bareland'].add(cid)
    return groups if found and groups['tree'] and groups['road'] else None


def load_raw_semantic(manifest: dict, config: GlobalPreprocessConfig, *,
                      semantic_segmenter=None, raw_labels_path: str | Path | None = None,
                      logger: logging.Logger | None = None) -> tuple[np.ndarray | None, dict[str, set[int]], dict]:
    """加载细分语义数组及类别映射；优先外部 raw_labels_path，其次 SegEarth-OV3 整图缓存的 raw_labels。"""
    logger = logger or logging.getLogger('map_preprocess.vlm_occlusion_bridge')
    external = raw_labels_path or config.vlm_occlusion_bridge_raw_labels_path
    if external:
        import rasterio
        path = resolve_path(external)
        with rasterio.open(path) as src:
            arr = src.read(1)
            groups = _class_groups_from_tags(src.tags()) or SEGEARTH_7CLS
        return arr, groups, {'source': 'external_geotiff', 'path': relative_path(path), 'shape': list(arr.shape)}

    from .semantic_roads import whole_image_raw_semantic
    fake_state: PreprocessState = {
        'image_path': manifest['image']['path'],
        'image': manifest['image'],
        'resolution_m_per_px': manifest['resolution_m_per_px'],
        'input_sha256': manifest['input_sha256'],
    }
    arr, meta = whole_image_raw_semantic(fake_state, config, semantic_segmenter, logger)
    return arr, SEGEARTH_7CLS, {'source': 'segearth_cache', **meta}


def _colorize_semantic(arr: np.ndarray, groups: dict[str, set[int]]) -> np.ndarray:
    rgb = np.full((*arr.shape, 3), DISPLAY_PALETTE['background'], dtype=np.uint8)
    rgb[arr == 255] = DISPLAY_PALETTE['ignore']
    for name in ('bareland', 'cropland', 'grass', 'tree', 'water', 'building', 'parking', 'sidewalk', 'road', 'car'):
        ids = groups.get(name)
        if ids:
            rgb[np.isin(arr, list(ids))] = DISPLAY_PALETTE[name]
    return rgb


def _segment_hits_other_edge(a_xy: np.ndarray, b_xy: np.ndarray, a_eid: str, b_eid: str,
                             edges: list[dict], res: float, *,
                             clearance_m: float = 25.0, end_margin_m: float = 20.0) -> bool:
    """判断 A-B 连线中段是否从另一条已有道路边附近越过（用于抑制跳边冗余配对）。"""
    vec = b_xy - a_xy
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return False
    u = vec / length
    clear_px = clearance_m / res
    margin_px = min(end_margin_m / res, 0.25 * length)
    for edge in edges:
        if edge['edge_id'] in (a_eid, b_eid):
            continue
        pts = np.asarray(edge['polyline_xy'], float)
        if len(pts) == 0:
            continue
        rel = pts - a_xy
        proj = rel @ u
        mask = (proj >= margin_px) & (proj <= length - margin_px)
        if not mask.any():
            continue
        perp = np.abs(rel[mask, 0] * (-u[1]) + rel[mask, 1] * u[0])
        if float(perp.min()) <= clear_px:
            return True
    return False


def find_tree_candidate_pairs(manifest: dict, sem: np.ndarray, groups: dict[str, set[int]],
                              config: GlobalPreprocessConfig) -> tuple[list[dict], list[dict]]:
    """筛出入树冠悬空端点并生成候选双口 bbox 配对（常规 25–300 m + 长距共线 300–650 m）。"""
    res = manifest['resolution_m_per_px']
    W, H = manifest['image']['width'], manifest['image']['height']
    sh, sw = sem.shape[:2]
    sx, sy = sw / float(W), sh / float(H)

    def sample_sem(xs_full: np.ndarray, ys_full: np.ndarray) -> np.ndarray:
        xs = np.clip(np.round(xs_full * sx).astype(int), 0, sw - 1)
        ys = np.clip(np.round(ys_full * sy).astype(int), 0, sh - 1)
        return sem[ys, xs]

    tree_ids = list(groups.get('tree') or ())
    road_ids = list(groups.get('road') or ())
    parking_ids = list(groups.get('parking') or ())
    sidewalk_ids = list(groups.get('sidewalk') or ())
    paved_ids = road_ids + parking_ids + sidewalk_ids
    grass_ids = list(groups.get('grass') or ())
    bldg_ids = list(groups.get('building') or ())
    water_ids = list(groups.get('water') or ())
    tree_or_paved = tree_ids + paved_ids

    nodes = {n['node_id']: np.array(n['xy'], float) for n in manifest['nodes']}
    inc: dict[str, list[dict]] = {}
    for edge in manifest['edges']:
        inc.setdefault(edge['u'], []).append(edge)
        inc.setdefault(edge['v'], []).append(edge)

    tree_eps: list[dict] = []
    margin_px = 15.0 / res
    min_edge_len_m = float(config.vlm_occlusion_bridge_min_edge_length_m)
    for nid, elist in sorted(inc.items()):
        if len(elist) != 1:
            continue
        edge = elist[0]
        p = nodes[nid]
        if p[0] < margin_px or p[0] > W - margin_px or p[1] < margin_px or p[1] > H - margin_px:
            continue
        pts = np.array(edge['polyline_xy'], float)
        if len(pts) < 2:
            continue
        edge_len_m = float(edge.get('length_m') or (np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() * res))
        if edge_len_m < min_edge_len_m:
            continue
        if np.linalg.norm(pts[-1] - p) > np.linalg.norm(pts[0] - p):
            pts = pts[::-1]
        arcs = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[::-1], axis=0), axis=1))]
        tail = pts[::-1][arcs <= 15.0 / res]
        if len(tail) < 2:
            tail = pts[-2:][::-1]
        direction = tail[0] - tail[-1]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            continue
        d = direction / norm
        ortho = np.array([-d[1], d[0]])

        # 1) 窄中心线（2–20 m，±4 m）：排除正前方直接撞向建筑或水体的断头，但允许路侧建筑紧邻
        tc = np.linspace(2.0 / res, 20.0 / res, 10)
        lc = np.linspace(-4.0 / res, 4.0 / res, 5)
        ttc, llc = np.meshgrid(tc, lc)
        vc = sample_sem(p[0] + ttc * d[0] + llc * ortho[0], p[1] + ttc * d[1] + llc * ortho[1])
        valid_c = vc != 255
        if not valid_c.any() or float((~valid_c).mean()) > 0.3:
            continue
        vvc = vc[valid_c]
        bldg_center = float(np.isin(vvc, bldg_ids).mean()) if bldg_ids else 0.0
        water_center = float(np.isin(vvc, water_ids).mean()) if water_ids else 0.0
        if bldg_center > 0.25 or water_center > 0.15:
            continue

        # 2) 近端锥区（2–20 m，±6 m）
        ts1 = np.linspace(2.0 / res, 20.0 / res, 10)
        ls1 = np.linspace(-6.0 / res, 6.0 / res, 7)
        tt1, ll1 = np.meshgrid(ts1, ls1)
        v1 = sample_sem(p[0] + tt1 * d[0] + ll1 * ortho[0], p[1] + tt1 * d[1] + ll1 * ortho[1])
        valid1 = v1 != 255
        if not valid1.any() or float((~valid1).mean()) > 0.3:
            continue
        vv1 = v1[valid1]
        tree_near = float(np.isin(vv1, tree_ids).mean()) if tree_ids else 0.0
        paved_near = float(np.isin(vv1, paved_ids).mean()) if paved_ids else 0.0

        # 3) 延伸锥区（15–45 m，±10 m）：兼容路口先经短段阴影铺装（road/parking/sidewalk）再入密林
        ts2 = np.linspace(15.0 / res, 45.0 / res, 10)
        ls2 = np.linspace(-10.0 / res, 10.0 / res, 7)
        tt2, ll2 = np.meshgrid(ts2, ls2)
        v2 = sample_sem(p[0] + tt2 * d[0] + ll2 * ortho[0], p[1] + tt2 * d[1] + ll2 * ortho[1])
        valid2 = v2 != 255
        vv2 = v2[valid2] if valid2.any() else np.empty((0,), dtype=sem.dtype)
        tree_ext = float(np.isin(vv2, tree_ids).mean()) if (tree_ids and len(vv2)) else 0.0
        bldg_ext = float(np.isin(vv2, bldg_ids).mean()) if (bldg_ids and len(vv2)) else 0.0

        direct_entry = tree_near >= 0.35
        shaded_transition = (
            tree_near >= 0.18
            and (tree_near + paved_near) >= 0.60
            and tree_ext >= 0.25
            and bldg_ext <= 0.25
        )
        if direct_entry or shaded_transition:
            tree_eps.append({
                'node_id': nid, 'edge_id': edge['edge_id'], 'xy': p, 'dir': d,
                'tree_ratio': round(tree_near, 3),
                'tree_ext_ratio': round(tree_ext, 3),
            })

    pairs: list[dict] = []
    min_d = config.vlm_occlusion_bridge_min_dist_m
    max_d = config.vlm_occlusion_bridge_max_dist_m
    long_max_d = config.vlm_occlusion_bridge_long_max_dist_m
    pad_px = round(config.vlm_occlusion_bridge_pad_m / res)
    for i in range(len(tree_eps)):
        for j in range(i + 1, len(tree_eps)):
            a, b = tree_eps[i], tree_eps[j]
            if a['edge_id'] == b['edge_id']:
                continue
            vec = b['xy'] - a['xy']
            dist_px = float(np.linalg.norm(vec))
            dist_m = dist_px * res
            if not (min_d <= dist_m <= long_max_d):
                continue
            u = vec / dist_px
            c0, c1 = float(np.dot(a['dir'], u)), float(np.dot(b['dir'], -u))
            is_short = dist_m <= max_d and max(c0, c1) >= 0.45 and min(c0, c1) >= 0.15
            is_long = dist_m > max_d and c0 >= 0.65 and c1 >= 0.65
            if not (is_short or is_long):
                continue
            if _segment_hits_other_edge(a['xy'], b['xy'], a['edge_id'], b['edge_id'], manifest['edges'], res):
                continue
            n_samp = max(25, int(dist_m))
            vals = sample_sem(np.linspace(a['xy'][0], b['xy'][0], n_samp),
                              np.linspace(a['xy'][1], b['xy'][1], n_samp))
            i0, i1 = max(1, n_samp // 10), min(n_samp - 1, n_samp - n_samp // 10)
            ival = vals[i0:i1]
            if bldg_ids and float(np.isin(ival, bldg_ids).mean()) > 0.06:
                continue
            if water_ids and float(np.isin(vals, water_ids).mean()) > 0.05:
                continue
            ortho = np.array([-u[1], u[0]])
            ts_b = np.linspace(0.1 * dist_px, 0.9 * dist_px, max(20, int(dist_m * 0.8)))
            ls_b = np.linspace(-12.0 / res, 12.0 / res, 7)
            tt_b, ll_b = np.meshgrid(ts_b, ls_b)
            bvals = sample_sem(a['xy'][0] + tt_b * u[0] + ll_b * ortho[0],
                               a['xy'][1] + tt_b * u[1] + ll_b * ortho[1])
            tree_band = float(np.isin(bvals, tree_ids).mean()) if tree_ids else 0.0
            bldg_band = float(np.isin(bvals, bldg_ids).mean()) if bldg_ids else 0.0
            if bldg_band > 0.10 or tree_band < 0.50:
                continue
            tr = float(np.isin(vals, tree_or_paved).mean()) if tree_or_paved else 0.0
            gr = float(np.isin(vals, grass_ids).mean()) if grass_ids else 0.0
            if tr < 0.70 or gr > 0.25:
                continue
            first, second = (a, b) if (a['xy'][1] + a['xy'][0]) <= (b['xy'][1] + b['xy'][0]) else (b, a)
            x0 = max(0, int(min(first['xy'][0], second['xy'][0])) - pad_px)
            y0 = max(0, int(min(first['xy'][1], second['xy'][1])) - pad_px)
            x1 = min(W, int(max(first['xy'][0], second['xy'][0])) + pad_px)
            y1 = min(H, int(max(first['xy'][1], second['xy'][1])) + pad_px)
            pairs.append({
                'pair_id': f'P{len(pairs):02d}_E{first["edge_id"]}_E{second["edge_id"]}',
                'tier': 'long_collinear' if is_long else 'standard',
                'a': first, 'b': second,
                'dist_m': round(dist_m, 1),
                'bbox_xyxy': [x0, y0, x1, y1],
                'tree_band_ratio': round(tree_band, 3),
                'tree_road_ratio': round(tr, 3),
                'grass_ratio': round(gr, 3),
                'cos_a': round(c0 if first is a else c1, 3),
                'cos_b': round(c1 if first is a else c0, 3),
            })
    return tree_eps, pairs


def _draw_ab_markers(image: Image.Image, a: dict, b: dict, x0: int, y0: int, scale: float, *, with_arrows: bool) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    font = _load_font(max(16, round(max(w, h) / 36)))
    radius = max(14, round(max(w, h) / 44))
    arrow_len = max(28.0, max(w, h) * 0.065)
    for label, ep in (('A', a), ('B', b)):
        px, py = (ep['xy'][0] - x0) * scale, (ep['xy'][1] - y0) * scale
        dx, dy = float(ep['dir'][0]), float(ep['dir'][1])
        if with_arrows:
            ax, ay = px + dx * arrow_len, py + dy * arrow_len
            draw.line([(px, py), (ax, ay)], fill=(0, 0, 0), width=6)
            draw.line([(px, py), (ax, ay)], fill=(255, 255, 0), width=3)
            ang = math.atan2(dy, dx)
            for s_ang in (ang + 2.5, ang - 2.5):
                draw.line([(ax, ay), (ax + 11 * math.cos(s_ang), ay + 11 * math.sin(s_ang))], fill=(255, 255, 0), width=3)
        bx = max(radius + 2, min(w - radius - 2, px - dx * (radius * 1.15)))
        by = max(radius + 2, min(h - radius - 2, py - dy * (radius * 1.15)))
        draw.ellipse([bx - radius, by - radius, bx + radius, by + radius], fill=(220, 30, 30), outline=(255, 255, 255), width=2)
        bt = draw.textbbox((0, 0), label, font=font)
        draw.text((bx - (bt[2] - bt[0]) / 2, by - (bt[3] - bt[1]) / 2 - 1), label, fill=(255, 255, 255), font=font)
    return out


def render_pair_inputs(manifest: dict, sem: np.ndarray, groups: dict[str, set[int]], pair: dict,
                       input_dir: Path, config: GlobalPreprocessConfig) -> dict:
    """以 A、B 为对角外扩 pad_m 裁剪，渲染三图及三联预览图，写入 input.json 与 metadata.json。"""
    res = manifest['resolution_m_per_px']
    W, H = manifest['image']['width'], manifest['image']['height']
    sh, sw = sem.shape[:2]
    a, b = pair['a'], pair['b']
    pad_px = round(config.vlm_occlusion_bridge_pad_m / res)
    x0 = max(0, int(min(a['xy'][0], b['xy'][0])) - pad_px)
    y0 = max(0, int(min(a['xy'][1], b['xy'][1])) - pad_px)
    x1 = min(W, int(max(a['xy'][0], b['xy'][0])) + pad_px)
    y1 = min(H, int(max(a['xy'][1], b['xy'][1])) + pad_px)
    w_px, h_px = max(1, x1 - x0), max(1, y1 - y0)
    scale = min(1.0, config.vlm_occlusion_bridge_image_px / max(w_px, h_px))
    out_w, out_h = max(1, round(w_px * scale)), max(1, round(h_px * scale))

    with open_image(manifest['image']['path'], manifest['config']['pillow_max_image_pixels']) as src:
        rgb = src.read([x0, y0, x1, y1])
        valid = src.valid_mask([x0, y0, x1, y1])
    rgb = np.where(valid[..., None], rgb, 0).astype(np.uint8)
    clean_arr = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

    sx0, sy0 = max(0, round(x0 * sw / W)), max(0, round(y0 * sh / H))
    sx1, sy1 = min(sw, max(sx0 + 1, round(x1 * sw / W))), min(sh, max(sy0 + 1, round(y1 * sh / H)))
    sem_crop = cv2.resize(sem[sy0:sy1, sx0:sx1], (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    sem_rgb = _colorize_semantic(sem_crop, groups)

    pdir = input_dir / pair['pair_id']
    pdir.mkdir(parents=True, exist_ok=True)
    p1 = vi.save_png(Image.fromarray(clean_arr), pdir / '01_rgb.png')

    overlay = Image.fromarray(clean_arr).convert('RGBA')
    road_layer = Image.new('RGBA', (out_w, out_h), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(road_layer)
    for edge in manifest['edges']:
        pts = np.array(edge['polyline_xy'], float)
        if len(pts) < 2 or pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
            continue
        mapped = [((px - x0) * scale, (py - y0) * scale) for px, py in pts]
        rdraw.line(mapped, fill=(0, 230, 255, 170), width=3, joint='curve')
    annot = _draw_ab_markers(Image.alpha_composite(overlay, road_layer).convert('RGB'), a, b, x0, y0, scale, with_arrows=True)
    p2 = vi.save_png(annot, pdir / '02_annotated.png')

    sem_img = _draw_ab_markers(Image.fromarray(sem_rgb), a, b, x0, y0, scale, with_arrows=False)
    p3 = vi.save_png(sem_img, pdir / '03_semantic.png')

    strip = Image.new('RGB', (out_w * 3 + 12, out_h), (255, 255, 255))
    strip.paste(Image.fromarray(clean_arr), (0, 0))
    strip.paste(annot, (out_w + 6, 0))
    strip.paste(sem_img, (out_w * 2 + 12, 0))
    triplet = vi.save_png(strip, pdir / 'triplet_preview.png')

    extent_m = [round(w_px * res, 1), round(h_px * res, 1)]
    description = (
        f"三张图覆盖同一局部范围，约 {extent_m[0]:.0f} 米 × {extent_m[1]:.0f} 米，"
        f"A 与 B 直线距离约 {pair['dist_m']:.0f} 米。"
        "第 1 张为原始无标注 RGB；第 2 张叠加半透明青色已有道路、红底白字 A/B 端点与黄色行进方向箭头；"
        "第 3 张为细分语义图（红色=道路、深绿=树冠 tree、浅绿=草坪 grass、蓝色=建筑、青蓝=水体、淡紫=停车场、浅粉=人行道、黄色=车辆、深灰=无数据）。"
    )
    meta = {
        'pair_id': pair['pair_id'], 'tier': pair['tier'],
        'from_node': a['node_id'], 'from_edge': a['edge_id'],
        'to_node': b['node_id'], 'to_edge': b['edge_id'],
        'dist_m': pair['dist_m'], 'crop_global_bbox': [x0, y0, x1, y1],
        'extent_m': extent_m, 'image_size_px': [out_w, out_h],
        'tree_road_ratio': pair['tree_road_ratio'], 'grass_ratio': pair['grass_ratio'],
    }
    write_json(pdir / 'input.json', {'pair_id': pair['pair_id'], 'image_description': description})
    write_json(pdir / 'metadata.json', meta)
    return {
        'pair_id': pair['pair_id'],
        'images': [relative_path(p1), relative_path(p2), relative_path(p3)],
        'triplet': relative_path(triplet),
        'description': description,
        'metadata': meta,
    }


def hermite_curve(p0: np.ndarray, d0: np.ndarray, p1: np.ndarray, d1: np.ndarray, num: int = 40) -> np.ndarray:
    """按两端点位置与向外切向量生成平滑三次 Hermite 过渡曲线。"""
    dist = float(np.linalg.norm(p1 - p0))
    scale = 0.42 * dist
    m0, m1 = d0 * scale, -d1 * scale
    ts = np.linspace(0.0, 1.0, num)[:, None]
    h00 = 2 * ts**3 - 3 * ts**2 + 1
    h10 = ts**3 - 2 * ts**2 + ts
    h01 = -2 * ts**3 + 3 * ts**2
    h11 = ts**3 - ts**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def patches_along_curve(curve_xy: np.ndarray, res: float, prefix: str, *,
                        block_size_m: float = 75.0, overlap_ratio: float = 0.35) -> list[dict]:
    """沿确认遮挡走廊按基准块尺寸与重叠率生成直通 Node 8 的退化 Patch。"""
    segs = np.linalg.norm(np.diff(curve_xy, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(segs)]
    total_m = float(cum[-1]) * res
    stride_m = block_size_m * (1.0 - overlap_ratio)
    if total_m <= block_size_m:
        centers_m = [total_m / 2.0]
    else:
        n = math.ceil((total_m - block_size_m) / stride_m) + 1
        centers_m = np.linspace(block_size_m / 2.0, total_m - block_size_m / 2.0, n).tolist()
    half_px = (block_size_m / res) / 2.0
    patches = []
    for k, cm in enumerate(centers_m):
        c_px = cm / res
        x = float(np.interp(c_px, cum, curve_xy[:, 0]))
        y = float(np.interp(c_px, cum, curve_xy[:, 1]))
        patches.append({
            'patch_id': f'{prefix}_B{k}',
            'block_id': f'{prefix}_B{k}',
            'review_type': 'vlm_occlusion_bridge',
            'size_m': block_size_m,
            'bbox': [x - half_px, y - half_px, x + half_px, y + half_px],
            'degradation_type': 'degradation',
        })
    return patches


def render_proposals_overview(manifest: dict, config: GlobalPreprocessConfig, tree_eps: list[dict],
                              pairs: list[dict], output_path: Path) -> Path:
    """绘制所有入树荫断路口及配对候选 bbox 范围总览图（不依赖 VLM）。"""
    from ..utils.global_render import read_preview
    preview, scale = read_preview(manifest['image'], config)
    img = preview.convert('RGB')
    draw = ImageDraw.Draw(img)
    font = _load_font(max(13, round(max(img.size) / 140)))
    for edge in manifest['edges']:
        pts = [(x * scale, y * scale) for x, y in edge['polyline_xy']]
        if len(pts) >= 2:
            draw.line(pts, fill=(80, 195, 255), width=2)
    for ep in tree_eps:
        px, py = float(ep['xy'][0]) * scale, float(ep['xy'][1]) * scale
        dx, dy = float(ep['dir'][0]) * 18.0, float(ep['dir'][1]) * 18.0
        draw.line([(px, py), (px + dx, py + dy)], fill=(255, 255, 0), width=3)
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    palette = [(255, 55, 55), (255, 165, 0), (0, 235, 120), (255, 0, 255), (0, 220, 255)]
    for idx, pair in enumerate(pairs):
        col = palette[idx % len(palette)]
        x0, y0, x1, y1 = [v * scale for v in pair['bbox_xyxy']]
        draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=6)
        draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
        ax, ay = float(pair['a']['xy'][0]) * scale, float(pair['a']['xy'][1]) * scale
        bx, by = float(pair['b']['xy'][0]) * scale, float(pair['b']['xy'][1]) * scale
        draw.line([(ax, ay), (bx, by)], fill=col, width=2)
        label = f"{pair['pair_id']} ({pair['dist_m']:.0f}m)"
        tb = draw.textbbox((x0 + 5, y0 + 5), label, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 5), label, fill=col, font=font)
    out = vi.add_legend(
        img,
        [
            ((80, 195, 255), 'road topology'),
            ((255, 220, 0), f'tree-entry mouth ({len(tree_eps)})'),
            ((255, 55, 55), f'candidate occlusion bbox ({len(pairs)})'),
        ],
        'Node 3b tree-occlusion candidate regions (rule-based bbox proposals)',
    )
    if output_path.suffix.lower() in ('.jpg', '.jpeg'):
        out.convert('RGB').save(output_path, quality=90, optimize=True)
    else:
        out.save(output_path)
    return output_path


def render_bridges_overview(manifest: dict, config: GlobalPreprocessConfig, bridges: list[dict],
                            rejected: list[dict], output_path: Path, *,
                            patches: list[dict] | None = None) -> Path:
    from ..utils.global_render import read_preview
    preview, scale = read_preview(manifest['image'], config)
    img = preview.convert('RGB')
    if patches:
        overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for p in patches:
            x0, y0, x1, y1 = [v * scale for v in p['bbox']]
            odraw.rectangle([x0, y0, x1, y1], fill=(255, 60, 40, 70), outline=(255, 80, 40, 200), width=2)
        img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(img)
    for edge in manifest['edges']:
        pts = [(x * scale, y * scale) for x, y in edge['polyline_xy']]
        if len(pts) >= 2:
            draw.line(pts, fill=(0, 210, 255), width=2)
    for item in rejected:
        pts = [(x * scale, y * scale) for x, y in item['line_xy']]
        draw.line(pts, fill=(180, 180, 180), width=2)
    for br in bridges:
        color = (255, 45, 45) if br['confidence'] == 'high' else (255, 165, 0)
        pts = [(x * scale, y * scale) for x, y in br['curve_xy']]
        draw.line(pts, fill=(0, 0, 0), width=7)
        draw.line(pts, fill=color, width=4)
    legend = [((255, 45, 45), 'confirmed (high)'), ((255, 165, 0), 'confirmed (medium)'), ((180, 180, 180), 'rejected candidate')]
    if patches:
        legend.insert(0, ((255, 60, 40), f'occluded 75m patch ({len(patches)})'))
    out = vi.add_legend(img, legend, 'Node 3b tree-occluded road bridges (direct to Node 8)')
    if output_path.suffix.lower() in ('.jpg', '.jpeg'):
        out.convert('RGB').save(output_path, quality=90, optimize=True)
    else:
        out.save(output_path)
    return output_path


def user_prompt(description: str, system: dict) -> str:
    return (
        f"请判断图中 A、B 两个插入树冠的道路端点在树冠下方是否潜在连通、属于同一条被遮挡的道路。\n\n"
        f"图像说明：\n{description}\n\n"
        f"Skill：\n{system['skill']}\n\n"
        f"Rule：\n{system['rule']}\n\n"
        "按 API 指定的 JSON Schema 输出，先观察三张图再判断；不要添加额外字段。"
    )


def _run_on_source(source_doc: dict, task_dir: Path, config: GlobalPreprocessConfig, *,
                   manifest_path: Path | None = None,
                   client: Any = None, semantic_segmenter=None,
                   raw_labels_path: str | Path | None = None,
                   dry_run: bool | None = None,
                   proposals_only: bool | None = None,
                   logger: logging.Logger | None = None) -> dict:
    """核心执行：接受 manifest 或 Node 3b 构造的等价 source_doc（含 nodes/edges/image/resolution_m_per_px/input_sha256/config）。"""
    from agent.vlm.occlusion_bridge import is_confirmed_bridge, load_occlusion_bridge_system
    from agent.vlm.common import _generation_schema, _parse
    from jsonschema import Draft202012Validator

    logger = logger or logging.getLogger('map_preprocess.vlm_occlusion_bridge')
    is_dry = config.vlm_occlusion_bridge_dry_run if dry_run is None else bool(dry_run)
    is_proposals_only = config.vlm_occlusion_bridge_proposals_only if proposals_only is None else bool(proposals_only)
    system = load_occlusion_bridge_system()

    sem, groups, sem_info = load_raw_semantic(
        source_doc, config, semantic_segmenter=semantic_segmenter,
        raw_labels_path=raw_labels_path, logger=logger,
    )
    if sem is None:
        logger.warning('Node 3b：缺少细分语义 raw_labels（请刷新整图语义缓存或提供 raw_labels_path），跳过遮挡双口检测')
        summary = {
            'status': 'skipped', 'reason': 'missing_raw_labels', 'semantic_info': sem_info,
            'tree_entry_endpoints': 0, 'candidate_pairs': 0, 'confirmed_bridges': 0,
            'patch_count': 0, 'failed_count': 0, 'errors': [],
        }
        if not is_dry:
            output_path = layout.state_dir(task_dir) / 'occluded_road_bridges.json'
            write_json(output_path, {'pipeline_version': PIPELINE_VERSION, 'task_id': source_doc.get('task_id'),
                                     'bridges': [], 'patches': [], 'results': [], **summary})
            summary['results_file'] = relative_path(output_path)
            if manifest_path is not None:
                source_doc.setdefault('extensions', {})['vlm_occlusion_bridge'] = summary
                source_doc['files']['occluded_road_bridges'] = relative_path(output_path)
                write_json(manifest_path, source_doc)
        return summary

    tree_eps, pairs = find_tree_candidate_pairs(source_doc, sem, groups, config)
    logger.info('Node 3b：入树冠端点 %d 个，候选双口 %d 对', len(tree_eps), len(pairs))

    if is_dry:
        vis_diag, state_diag = layout.diagnostic_dirs(task_dir, 'vlm_occlusion_bridge', dry_run=True)
        if vis_diag.exists():
            shutil.rmtree(vis_diag)
        state_diag.mkdir(parents=True, exist_ok=True)
        input_dir = vis_diag / 'inputs'
        rendered = [render_pair_inputs(source_doc, sem, groups, pair, input_dir, config) for pair in pairs]
        overview = render_proposals_overview(source_doc, config, tree_eps, pairs, vis_diag / '01c_occlusion_proposals.jpg')
        out_json = state_diag / 'occluded_road_bridges.json'
        summary = {
            'status': 'dry_run', 'tree_entry_endpoints': len(tree_eps), 'candidate_pairs': len(pairs),
            'confirmed_bridges': 0, 'patch_count': 0, 'failed_count': 0, 'errors': [],
            'overview_path': relative_path(overview),
            'diagnostic_file': relative_path(out_json),
        }
        write_json(out_json, {'pipeline_version': PIPELINE_VERSION, 'task_id': source_doc.get('task_id'),
                              'inputs': rendered, **summary})
        return summary

    output_path = layout.state_dir(task_dir) / 'occluded_road_bridges.json'
    overview_path = layout.figure(task_dir, 'occlusion_bridges')
    input_dir = layout.figure(task_dir, 'occlusion_bridge_inputs')
    res = source_doc['resolution_m_per_px']

    if is_proposals_only:
        guard = protect_stage_outputs(manifest_path, (output_path, overview_path, input_dir)) if manifest_path is not None else nullcontext()
        with guard:
            if input_dir.exists():
                shutil.rmtree(input_dir)
            rendered = [render_pair_inputs(source_doc, sem, groups, pair, input_dir, config) for pair in pairs]
            overview = render_proposals_overview(source_doc, config, tree_eps, pairs, overview_path)
            endpoints_doc = [
                {
                    'node_id': ep['node_id'], 'edge_id': ep['edge_id'],
                    'xy': [round(float(ep['xy'][0]), 1), round(float(ep['xy'][1]), 1)],
                    'dir': [round(float(ep['dir'][0]), 4), round(float(ep['dir'][1]), 4)],
                    'tree_ratio': ep['tree_ratio'], 'tree_ext_ratio': ep.get('tree_ext_ratio'),
                }
                for ep in tree_eps
            ]
            candidate_regions = [
                {
                    'pair_id': pair['pair_id'], 'tier': pair['tier'],
                    'from_node': pair['a']['node_id'], 'from_edge': pair['a']['edge_id'],
                    'to_node': pair['b']['node_id'], 'to_edge': pair['b']['edge_id'],
                    'dist_m': pair['dist_m'], 'bbox_xyxy': pair['bbox_xyxy'],
                    'extent_m': item['metadata']['extent_m'],
                    'tree_band_ratio': pair['tree_band_ratio'],
                    'tree_road_ratio': pair['tree_road_ratio'],
                    'grass_ratio': pair['grass_ratio'],
                    'cos_a': pair['cos_a'], 'cos_b': pair['cos_b'],
                    'images': item['images'], 'triplet': item['triplet'],
                }
                for pair, item in zip(pairs, rendered)
            ]
            summary = {
                'status': 'proposals_only',
                'semantic_info': sem_info,
                'tree_entry_endpoints': len(tree_eps),
                'candidate_pairs': len(pairs),
                'confirmed_bridges': 0,
                'patch_count': 0,
                'failed_count': 0,
                'errors': [],
                'overview_path': relative_path(overview),
                'results_file': relative_path(output_path),
            }
            write_json(output_path, {
                'pipeline_version': PIPELINE_VERSION, 'task_id': source_doc.get('task_id'),
                'image': source_doc['image']['path'], 'resolution_m_per_px': res,
                'endpoints': endpoints_doc, 'candidate_regions': candidate_regions,
                'bridges': [], 'patches': [], 'results': [], **summary,
            })
            if manifest_path is not None:
                source_doc.setdefault('extensions', {})['vlm_occlusion_bridge'] = summary
                source_doc['files'].update({
                    'occluded_road_bridges': relative_path(output_path),
                    'occlusion_bridges_overview': relative_path(overview),
                })
                write_json(manifest_path, source_doc)
        logger.info('Node 3b（仅候选范围）完成：入树冠端点 %d 个，候选遮挡 bbox %d 个', len(tree_eps), len(pairs))
        return summary

    owned = client is None and bool(pairs)
    if owned:
        from agent.vlm.client import VLMClient
        client = VLMClient()

    results: list[dict] = []
    bridges: list[dict] = []
    rejected: list[dict] = []
    patches: list[dict] = []
    errors: list[dict] = []
    res = source_doc['resolution_m_per_px']
    budget = config.vlm_occlusion_bridge_thinking_budget
    effort = config.vlm_occlusion_bridge_reasoning_effort
    thinking = {'reasoning_effort': effort} if budget and effort is not None else {}

    guard = protect_stage_outputs(manifest_path, (output_path, overview_path, input_dir)) if manifest_path is not None else nullcontext()
    with guard:
        if input_dir.exists():
            shutil.rmtree(input_dir)
        rendered = [render_pair_inputs(source_doc, sem, groups, pair, input_dir, config) for pair in pairs]
        try:
            for idx, (pair, item) in enumerate(zip(pairs, rendered), start=1):
                prompt = user_prompt(item['description'], system)
                parsed = None
                last_error = None
                raw_text = ''
                reasoning = ''
                usage = None
                latency = 0.0
                for attempt in range(config.vlm_occlusion_bridge_max_retries + 1):
                    try:
                        vlm_res = client.infer(
                            prompt,
                            images=[resolve_path(p) for p in item['images']],
                            system=system['prompt'],
                            max_tokens=config.vlm_occlusion_bridge_max_tokens,
                            temperature=config.vlm_occlusion_bridge_temperature,
                            json_output=True,
                            output_schema=_generation_schema(system['schema']),
                            image_labels=IMAGE_LABELS,
                            enable_thinking=bool(budget),
                            thinking_token_budget=budget or None,
                            **thinking,
                        )
                        raw_text = vlm_res.text
                        reasoning = getattr(vlm_res, 'reasoning', '')
                        usage = vlm_res.usage
                        latency = round(vlm_res.latency_seconds, 2)
                        candidate = _parse(raw_text)
                        Draft202012Validator(system['schema']).validate(candidate)
                        parsed = candidate
                        break
                    except Exception as exc:
                        last_error = f'{type(exc).__name__}: {exc}'
                        logger.warning('Node 3b %s 第 %d 次请求失败：%s', pair['pair_id'], attempt + 1, last_error)
                if parsed is None:
                    errors.append({'pair_id': pair['pair_id'], 'error': last_error})
                    results.append({'pair_id': pair['pair_id'], 'status': 'error', 'error': last_error, 'raw_text': raw_text})
                    continue

                confirmed = is_confirmed_bridge(parsed, system['accepted_confidences'])
                logger.info('Node 3b [%d/%d] %s -> connected=%s (%s) confirmed=%s (%.1fs)',
                            idx, len(pairs), pair['pair_id'], parsed['connected'], parsed['confidence'], confirmed, latency)
                rec = {
                    'pair_id': pair['pair_id'], 'status': 'ok', 'confirmed': confirmed,
                    'from_node': pair['a']['node_id'], 'from_edge': pair['a']['edge_id'],
                    'to_node': pair['b']['node_id'], 'to_edge': pair['b']['edge_id'],
                    'dist_m': pair['dist_m'], 'tier': pair['tier'],
                    'triplet': item['triplet'], 'output': parsed,
                    'reasoning': reasoning, 'usage': usage, 'latency_seconds': latency,
                }
                results.append(rec)
                if confirmed:
                    curve = hermite_curve(pair['a']['xy'], pair['a']['dir'], pair['b']['xy'], pair['b']['dir'])
                    pair_patches = patches_along_curve(
                        curve, res, pair['pair_id'],
                        block_size_m=config.block_size_m, overlap_ratio=config.block_overlap_ratio,
                    )
                    patches.extend(pair_patches)
                    bridges.append({
                        'bridge_id': pair['pair_id'],
                        'from_node': pair['a']['node_id'], 'from_edge': pair['a']['edge_id'],
                        'to_node': pair['b']['node_id'], 'to_edge': pair['b']['edge_id'],
                        'dist_m': pair['dist_m'], 'tier': pair['tier'],
                        'confidence': parsed['confidence'],
                        'has_intermediate_road_trace': parsed['has_intermediate_road_trace'],
                        'evidence': parsed['evidence'],
                        'patch_count': len(pair_patches),
                        'curve_xy': curve.tolist(),
                    })
                else:
                    rejected.append({'pair_id': pair['pair_id'],
                                     'line_xy': [pair['a']['xy'].tolist(), pair['b']['xy'].tolist()]})
        finally:
            # 停止本阶段启动的 VLM 服务（共享客户端会在 Node 6 按需重启），避免 Node 5 长时间运行时服务空闲退出或占用显存。
            if client is not None:
                client.close()

        overview = render_bridges_overview(source_doc, config, bridges, rejected, overview_path, patches=patches)
        status = 'completed' if not errors else 'partial'
        summary = {
            'status': status,
            'schema_version': system['schema_version'],
            'prompt_system': relative_path(system['directory']),
            'semantic_info': sem_info,
            'tree_entry_endpoints': len(tree_eps),
            'candidate_pairs': len(pairs),
            'confirmed_bridges': len(bridges),
            'patch_count': len(patches),
            'failed_count': len(errors),
            'errors': errors,
            'overview_path': relative_path(overview),
            'results_file': relative_path(output_path),
        }
        write_json(output_path, {
            'pipeline_version': PIPELINE_VERSION, 'task_id': source_doc.get('task_id'),
            'image': source_doc['image']['path'], 'resolution_m_per_px': res,
            'bridges': bridges, 'patches': patches, 'results': results, **summary,
        })
        if manifest_path is not None:
            source_doc.setdefault('extensions', {})['vlm_occlusion_bridge'] = summary
            source_doc['files'].update({
                'occluded_road_bridges': relative_path(output_path),
                'occlusion_bridges_overview': relative_path(overview),
            })
            write_json(manifest_path, source_doc)
    logger.info('Node 3b 完成：候选 %d 对，确认连通 %d 对，产出直通退化 Patch %d 个，失败 %d',
                len(pairs), len(bridges), len(patches), len(errors))
    return summary


def run_vlm_occlusion_bridge(manifest_path: str | Path, config: GlobalPreprocessConfig, *,
                             client: Any = None, semantic_segmenter=None,
                             raw_labels_path: str | Path | None = None,
                             dry_run: bool | None = None,
                             proposals_only: bool | None = None,
                             output_dir: str | Path | None = None,
                             logger: logging.Logger | None = None) -> dict:
    """独立重跑入口（从 manifest.json 读取路网；指定 output_dir 时写入独立目录且不改写原 manifest）。"""
    manifest_path = resolve_path(manifest_path)
    manifest = load_manifest(manifest_path)
    if output_dir is not None:
        task_dir = resolve_path(output_dir)
        layout.state_dir(task_dir).mkdir(parents=True, exist_ok=True)
        layout.vis_dir(task_dir).mkdir(parents=True, exist_ok=True)
        target_manifest = None
    else:
        task_dir = layout.task_dir_of_manifest(manifest_path)
        target_manifest = manifest_path
    return _run_on_source(
        manifest, task_dir, config, manifest_path=target_manifest, client=client,
        semantic_segmenter=semantic_segmenter, raw_labels_path=raw_labels_path,
        dry_run=dry_run, proposals_only=proposals_only, logger=logger,
    )


def detect_occluded_roads(state: PreprocessState, *, config: GlobalPreprocessConfig,
                          client: Any = None, semantic_segmenter=None) -> dict:
    """LangGraph 节点入口（Node 3b，紧接 clean_road_graph 之后）：直接读 clean_road_graph.json，结果在 Node 8 汇入融合。"""
    logger = logging.getLogger(f"map_preprocess.{state['task_id']}")
    if state.get('manifest_path') and resolve_path(state['manifest_path']).is_file():
        summary = run_vlm_occlusion_bridge(
            state['manifest_path'], config, client=client, semantic_segmenter=semantic_segmenter, logger=logger,
        )
        return {'vlm_occlusion_bridge': summary}
    cleaned = read_json(state['clean_road_graph_path'])
    source_doc = {
        'task_id': state['task_id'],
        'image': state['image'],
        'resolution_m_per_px': state['resolution_m_per_px'],
        'input_sha256': state['input_sha256'],
        'nodes': cleaned['nodes'],
        'edges': cleaned['edges'],
        'config': config.to_dict(),
    }
    summary = _run_on_source(
        source_doc, resolve_path(state['output_dir']), config,
        manifest_path=None, client=client, semantic_segmenter=semantic_segmenter, logger=logger,
    )
    return {'vlm_occlusion_bridge': summary}
