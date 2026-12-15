"""Node 3b（树冠遮挡双口连通检测）离线单元测试（合成影像 + 假 VLM）。"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from agent.map_preprocess.global_config import GlobalPreprocessConfig
from agent.map_preprocess.io import load_manifest, write_json
from agent.map_preprocess.nodes.degradation_fusion import run_degradation_fusion
from agent.map_preprocess.nodes.vlm_occlusion_bridge import (
    SEGEARTH_7CLS,
    find_tree_candidate_pairs,
    hermite_curve,
    patches_along_curve,
    run_vlm_occlusion_bridge,
)
from agent.vlm.occlusion_bridge import is_confirmed_bridge, load_occlusion_bridge_system


class FakeVLMClient:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def infer(self, prompt: str, *, images=None, **kwargs):
        self.calls.append({'prompt': prompt, 'images': list(images or []), 'kwargs': kwargs})
        payload = self.responses.pop(0)
        return SimpleNamespace(text=json.dumps(payload, ensure_ascii=False), reasoning='fake reasoning',
                               usage={'prompt_tokens': 100, 'completion_tokens': 50}, latency_seconds=0.1)

    def close(self) -> None:
        pass


class FakeRawSegmenter:
    cache_key = 'fake_raw_seg_v1'

    def __init__(self, raw_mask: np.ndarray):
        self.raw_mask = raw_mask

    def predict(self, image: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
        h, w = image.shape[:2]
        raw = self.raw_mask[:h, :w].copy()
        mask = np.where(raw == 2, 0, np.where(raw == 6, 1, 2)).astype(np.uint8)
        return {'mask': mask, 'raw_mask': raw, 'confidence': np.full((h, w), 0.9, np.float32), 'metadata': {}}

    def close(self) -> None:
        pass


def _synthetic_manifest(root: Path, *, width: int = 800, height: int = 600, res: float = 1.0) -> tuple[Path, dict]:
    img_path = root / 'map.png'
    Image.fromarray(np.full((height, width, 3), 80, np.uint8)).save(img_path)
    task_dir = root / 'task'
    state_dir = task_dir / 'state'
    state_dir.mkdir(parents=True, exist_ok=True)
    # 两条共线道路，中间 100..300（200 m）被树冠隔断；另有一条被草坪隔断的对照路
    nodes = [
        {'node_id': '0', 'xy': [50.0, 200.0]},
        {'node_id': '1', 'xy': [150.0, 200.0]},
        {'node_id': '2', 'xy': [350.0, 200.0]},
        {'node_id': '3', 'xy': [450.0, 200.0]},
        # 草坪对照
        {'node_id': '4', 'xy': [50.0, 450.0]},
        {'node_id': '5', 'xy': [150.0, 450.0]},
        {'node_id': '6', 'xy': [350.0, 450.0]},
        {'node_id': '7', 'xy': [450.0, 450.0]},
    ]
    edges = [
        {'edge_id': '0', 'u': '0', 'v': '1', 'polyline_xy': [[50.0, 200.0], [150.0, 200.0]], 'length_m': 100.0},
        {'edge_id': '1', 'u': '2', 'v': '3', 'polyline_xy': [[350.0, 200.0], [450.0, 200.0]], 'length_m': 100.0},
        {'edge_id': '2', 'u': '4', 'v': '5', 'polyline_xy': [[50.0, 450.0], [150.0, 450.0]], 'length_m': 100.0},
        {'edge_id': '3', 'u': '6', 'v': '7', 'polyline_xy': [[350.0, 450.0], [450.0, 450.0]], 'length_m': 100.0},
    ]
    config = GlobalPreprocessConfig(
        segmenter='dummy', cache_enabled=True, cache_dir=str(root / 'cache'),
        vlm_occlusion_bridge_enabled=True, vlm_occlusion_bridge_proposals_only=False,
        degradation_fusion_enabled=True,
        vlm_expansion_enabled=True, vlm_review_enabled=True, block_features_enabled=True,
        semantic_roads_resolution_m=1.0,
    )
    manifest = {
        'format_version': 2, 'workflow': 'global_blocks', 'task_id': 'test_task',
        'image': {'path': str(img_path), 'width': width, 'height': height},
        'resolution_m_per_px': res, 'resolution_source': 'fallback', 'input_sha256': 'abc123',
        'tiles': [], 'nodes': nodes, 'edges': edges, 'blocks': [], 'groups': [],
        'dropped_edges': [], 'filter_stats': {}, 'coverage': [], 'review_decisions': [],
        'config': config.to_dict(), 'files': {}, 'extensions': {},
    }
    mpath = state_dir / 'manifest.json'
    write_json(mpath, manifest)
    return mpath, manifest


class VlmOcclusionBridgeTests(unittest.TestCase):
    def test_prompt_system_and_decision_helper(self) -> None:
        system = load_occlusion_bridge_system()
        self.assertEqual(system['schema_version'], 1)
        self.assertTrue(is_confirmed_bridge({'connected': True, 'confidence': 'high'}))
        self.assertTrue(is_confirmed_bridge({'connected': True, 'confidence': 'medium'}))
        self.assertFalse(is_confirmed_bridge({'connected': True, 'confidence': 'low'}))
        self.assertFalse(is_confirmed_bridge({'connected': False, 'confidence': 'high'}))

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            GlobalPreprocessConfig(vlm_occlusion_bridge_min_dist_m=400, vlm_occlusion_bridge_max_dist_m=300)
        with self.assertRaises(ValueError):
            GlobalPreprocessConfig(vlm_occlusion_bridge_thinking_budget=2000, vlm_occlusion_bridge_max_tokens=2048)

    def test_tree_vs_grass_filtering_and_long_collinear_tier(self) -> None:
        with TemporaryDirectory() as tmp:
            _, manifest = _synthetic_manifest(Path(tmp))
            # 上半部全是 tree(4)，下半部全是 grass(1)
            raw = np.full((600, 800), 1, np.uint8)
            raw[:320, :] = 4
            cfg = GlobalPreprocessConfig(vlm_occlusion_bridge_enabled=True)
            eps, pairs = find_tree_candidate_pairs(manifest, raw, SEGEARTH_7CLS, cfg)
            self.assertEqual({e['edge_id'] for e in eps}, {'0', '1'})
            self.assertEqual(len(pairs), 1)
            self.assertEqual({pairs[0]['a']['edge_id'], pairs[0]['b']['edge_id']}, {'0', '1'})
            self.assertEqual(pairs[0]['tier'], 'standard')

            # 长距共线（500 m）纯树冠也能被 long_collinear 档捕获
            manifest['nodes'][2]['xy'] = [650.0, 200.0]
            manifest['nodes'][3]['xy'] = [750.0, 200.0]
            manifest['edges'][1]['polyline_xy'] = [[650.0, 200.0], [750.0, 200.0]]
            _, long_pairs = find_tree_candidate_pairs(manifest, raw, SEGEARTH_7CLS, cfg)
            self.assertEqual(len(long_pairs), 1)
            self.assertEqual(long_pairs[0]['tier'], 'long_collinear')
            self.assertAlmostEqual(long_pairs[0]['dist_m'], 500.0, delta=1.0)

    def test_hermite_and_patches_generation(self) -> None:
        curve = hermite_curve(np.array([100.0, 100.0]), np.array([1.0, 0.0]),
                              np.array([300.0, 100.0]), np.array([-1.0, 0.0]))
        patches = patches_along_curve(curve, res=1.0, prefix='P00', block_size_m=75.0, overlap_ratio=0.35)
        self.assertGreaterEqual(len(patches), 3)
        self.assertTrue(all(p['degradation_type'] == 'degradation' for p in patches))

    def test_end_to_end_bridge_feeds_node8_fusion(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mpath, manifest = _synthetic_manifest(root)
            raw = np.full((600, 800), 1, np.uint8)
            raw[:320, :] = 4
            cfg = GlobalPreprocessConfig.from_recorded(manifest['config'])
            seg = FakeRawSegmenter(raw)

            # dry-run 不改 manifest
            dry = run_vlm_occlusion_bridge(mpath, cfg, semantic_segmenter=seg, dry_run=True)
            self.assertEqual(dry['status'], 'dry_run')
            self.assertEqual(dry['candidate_pairs'], 1)
            self.assertNotIn('occluded_road_bridges', load_manifest(mpath)['files'])

            # 正式运行 + 假 VLM 确认连通 → 直接送 Node 8 融合（即使无 Node 7 degradation_extents.json）
            fake_vlm = FakeVLMClient([{
                'schema_version': 1, 'connected': True, 'confidence': 'high',
                'has_intermediate_road_trace': True, 'evidence': '树冠走廊共线连通',
            }])
            summary = run_vlm_occlusion_bridge(mpath, cfg, client=fake_vlm, semantic_segmenter=seg, dry_run=False)
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['confirmed_bridges'], 1)
            self.assertGreaterEqual(summary['patch_count'], 3)
            self.assertEqual(len(fake_vlm.calls), 1)
            self.assertEqual(len(fake_vlm.calls[0]['images']), 3)

            fusion = run_degradation_fusion(mpath, cfg)
            self.assertEqual(fusion['status'], 'completed')
            self.assertEqual(fusion['region_count'], 1)
            self.assertEqual(fusion['occlusion_bridge_patch_count'], summary['patch_count'])

    def test_proposals_only_mode_and_no_leapfrog(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mpath, manifest = _synthetic_manifest(root)
            raw = np.full((600, 800), 1, np.uint8)
            raw[:320, :] = 4
            # 在 E0 与 E1 中间放一段已提取道路 E_mid，验证跳边抑制不直接配对 E0↔E1
            manifest['nodes'].extend([
                {'node_id': '8', 'xy': [230.0, 200.0]},
                {'node_id': '9', 'xy': [270.0, 200.0]},
            ])
            manifest['edges'].append({
                'edge_id': '4', 'u': '8', 'v': '9',
                'polyline_xy': [[230.0, 200.0], [270.0, 200.0]], 'length_m': 40.0,
            })
            # 短于 25 m 的毛刺断头不应作为入树冠端点
            manifest['nodes'].extend([
                {'node_id': '10', 'xy': [200.0, 120.0]},
                {'node_id': '11', 'xy': [215.0, 120.0]},
            ])
            manifest['edges'].append({
                'edge_id': '5', 'u': '10', 'v': '11',
                'polyline_xy': [[200.0, 120.0], [215.0, 120.0]], 'length_m': 15.0,
            })
            write_json(mpath, manifest)

            cfg = GlobalPreprocessConfig(
                segmenter='dummy', cache_enabled=True, cache_dir=str(root / 'cache'),
                vlm_occlusion_bridge_enabled=True, vlm_occlusion_bridge_proposals_only=True,
                semantic_roads_resolution_m=1.0,
            )
            seg = FakeRawSegmenter(raw)
            out_dir = root / 'proposals_out'
            summary = run_vlm_occlusion_bridge(
                mpath, cfg, semantic_segmenter=seg, proposals_only=True, output_dir=out_dir,
            )
            self.assertEqual(summary['status'], 'proposals_only')
            # 只应配对 (0,4) 和 (4,1)，不应跳边配对 (0,1)，且短毛刺边 5 应被忽略
            self.assertEqual(summary['candidate_pairs'], 2)
            self.assertEqual(summary['confirmed_bridges'], 0)
            doc = json.loads(Path(summary['results_file']).read_text())
            self.assertNotIn('5', {ep['edge_id'] for ep in doc['endpoints']})
            edge_sets = [{r['from_edge'], r['to_edge']} for r in doc['candidate_regions']]
            self.assertIn({'0', '4'}, edge_sets)
            self.assertIn({'4', '1'}, edge_sets)
            self.assertNotIn({'0', '1'}, edge_sets)
            self.assertTrue(all(len(r['bbox_xyxy']) == 4 for r in doc['candidate_regions']))
            self.assertTrue(Path(summary['overview_path']).is_file())


if __name__ == '__main__':
    unittest.main()
