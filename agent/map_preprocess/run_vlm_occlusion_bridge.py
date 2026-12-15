"""独立重跑 Node 3b（树冠遮挡双口连通检测）的命令行入口。

示例：
    .venv/bin/python -m agent.map_preprocess.run_vlm_occlusion_bridge \
        --manifest output/.../state/manifest.json [--raw-labels raw_labels.tif] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import logging

from .config import load_config
from .global_config import GlobalPreprocessConfig
from .io import load_manifest
from .nodes.vlm_occlusion_bridge import run_vlm_occlusion_bridge


def main() -> None:
    parser = argparse.ArgumentParser(description='Node 3b：树冠遮挡双口候选范围提取与可选 VLM 连通判断')
    parser.add_argument('--manifest', required=True, help='任务 state/manifest.json 路径')
    parser.add_argument('--config', default=None, help='可选 YAML 配置覆盖（留空时沿用 manifest 记录的配置）')
    parser.add_argument('--raw-labels', default=None, help='可选外部细分语义 GeoTIFF（如 9 类 raw_labels.tif）')
    parser.add_argument('--dry-run', action='store_true', help='仅生成三联输入图与总览到诊断目录，不调用 VLM')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--proposals-only', action='store_true', help='仅用规则找入树荫断路口并输出候选 bbox 范围与总览，不调用 VLM')
    mode.add_argument('--with-vlm', action='store_true', help='在候选 bbox 基础上调用本地 VLM 判连通并产出直通 Patch')
    parser.add_argument('--output-dir', default=None, help='可选独立输出目录（指定时不改写原任务 manifest）')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    manifest = load_manifest(args.manifest)
    config = load_config(args.config) if args.config else GlobalPreprocessConfig.from_recorded(manifest['config'])
    proposals_only = True if args.proposals_only else (False if args.with_vlm else None)
    summary = run_vlm_occlusion_bridge(
        args.manifest, config, raw_labels_path=args.raw_labels,
        dry_run=args.dry_run, proposals_only=proposals_only, output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
