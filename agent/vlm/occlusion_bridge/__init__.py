"""树冠遮挡双口连通判断（detect_occluded_roads）的 prompt 系统。

结构与其它 VLM 节点一致：prompt.md（system）、skill.md（观察步骤）、rule.yaml（判据与程序映射）、schema.json（输出结构）。
仅当 connected=True 且 confidence 落在 rule.yaml 的 accepted_confidences（high/medium）内时，程序才采纳为已确认的遮挡退化走廊。
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parent


def load_occlusion_bridge_system(root: str | Path | None = None) -> dict:
    from jsonschema import Draft202012Validator
    from agent.vlm.common import read_config

    directory = Path(root or ROOT)
    schema = json.loads(read_config(directory/'schema.json'))
    Draft202012Validator.check_schema(schema)
    rules = yaml.safe_load(read_config(directory/'rule.yaml'))
    accepted = tuple((rules.get('program') or {}).get('accepted_confidences') or ())
    allowed = set(schema['properties']['confidence']['enum'])
    if not accepted or not set(accepted) <= allowed:
        raise ValueError(f'{directory}/rule.yaml 的 accepted_confidences 与 schema 不一致')
    visible = {k: v for k, v in rules.items() if k not in ('schema_version', 'program')}
    rule_text = yaml.safe_dump(visible, allow_unicode=True, sort_keys=False, width=1000).strip()
    return {
        'prompt': read_config(directory/'prompt.md'),
        'skill': read_config(directory/'skill.md'),
        'rule': rule_text,
        'rules': rules,
        'accepted_confidences': accepted,
        'schema': schema,
        'schema_version': schema['properties']['schema_version']['const'],
        'directory': str(directory),
    }


def is_confirmed_bridge(output: dict | None, accepted_confidences: tuple[str, ...] = ('high', 'medium')) -> bool:
    if not isinstance(output, dict):
        return False
    return bool(output.get('connected') is True and output.get('confidence') in accepted_confidences)
