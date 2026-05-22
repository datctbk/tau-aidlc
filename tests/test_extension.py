from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock


ROOT = Path(__file__).resolve().parent.parent
TAU_ROOT = ROOT.parent / "tau"
sys.path.insert(0, str(TAU_ROOT))

_mod_name = "_tau_ext_aidlc_ext"
_spec = importlib.util.spec_from_file_location(
    _mod_name,
    str(ROOT / "extension.py"),
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_mod_name] = _mod
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

AidlcExtension = _mod.AidlcExtension
normalize_stage_name = _mod.normalize_stage_name
parse_extension_configuration = _mod.parse_extension_configuration


def _ctx_with_workspace(workspace: str) -> MagicMock:
    ctx = MagicMock()
    ctx.print = MagicMock()
    cfg = MagicMock()
    cfg.workspace_root = workspace
    ctx._agent_config = cfg
    return ctx


def test_stage_normalization_handles_variant_complete_text():
    got = normalize_stage_name("CONSTRUCTION — Build and Test ✅ COMPLETE")
    assert got == "CONSTRUCTION - Build and Test"


def test_parse_extension_configuration_supports_slug_and_name():
    content = """
## Extension Configuration
| Extension | Enabled | Decided At |
|---|---|---|
| security-baseline | Yes | Requirements Analysis |
| Property-Based Testing | No | Requirements Analysis |
"""
    parsed = parse_extension_configuration(content)
    assert parsed["security-baseline"] is True
    assert parsed["security_baseline"] is True
    assert parsed["Property-Based Testing"] is False
    assert parsed["property_based_testing"] is False


def test_before_tool_call_checks_tau_write_file_mermaid():
    ext = AidlcExtension()
    bad = '```mermaid\ngraph TD\nA --> B["oops]\n```'
    ctx = MagicMock()
    ctx.tool_call.name = "write_file"
    ctx.tool_call.arguments = {"path": "x.md", "content": bad}

    res = ext.before_tool_call(ctx)
    assert res is not None
    assert res.block is True
    assert "Mermaid syntax validation failed" in (res.reason or "")


def test_prompt_layers_respects_disabled_extension(tmp_path: Path):
    ext = AidlcExtension()
    ctx = _ctx_with_workspace(str(tmp_path))
    ext.on_load(ctx)

    # Minimal rules tree
    details = tmp_path / "aidlc-rules" / "aws-aidlc-rule-details"
    core = tmp_path / "aidlc-rules" / "aws-aidlc-rules"
    details.mkdir(parents=True, exist_ok=True)
    core.mkdir(parents=True, exist_ok=True)
    (core / "core-workflow.md").write_text("core", encoding="utf-8")

    for rel in [
        "common/process-overview.md",
        "common/session-continuity.md",
        "common/content-validation.md",
        "common/question-format-guide.md",
        "common/terminology.md",
        "common/overconfidence-prevention.md",
        "inception/workspace-detection.md",
    ]:
        p = details / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel, encoding="utf-8")

    opt_in = details / "extensions" / "security" / "baseline" / "security-baseline.opt-in.md"
    opt_in.parent.mkdir(parents=True, exist_ok=True)
    opt_in.write_text("**Extension**: Security Baseline", encoding="utf-8")
    (opt_in.parent / "security-baseline.md").write_text("security rules", encoding="utf-8")

    state = tmp_path / "aidlc-docs" / "aidlc-state.md"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(
        """
# AI-DLC State Tracking
- **Current Stage**: INCEPTION - Workspace Detection

## Extension Configuration
| Extension | Enabled | Decided At |
|---|---|---|
| security-baseline | No | Requirements Analysis |
""",
        encoding="utf-8",
    )

    layers = ext.prompt_layers()
    names = {x.name for x in layers}
    assert "aidlc_core_workflow" in names
    assert "aidlc_common_rules" in names
    assert "aidlc_current_stage_rules" in names
    assert "aidlc_automation_helper" in names
    # Disabled => should not load extension rules layer
    assert not any(name.startswith("aidlc_extension_") for name in names)


def test_event_hook_writes_audit(tmp_path: Path):
    ext = AidlcExtension()
    ctx = _ctx_with_workspace(str(tmp_path))
    fake_msg = MagicMock()
    fake_msg.role = "assistant"
    fake_msg.content = "Done"
    fake_msg.tool_calls = None
    ctx._context.get_messages.return_value = [fake_msg]
    ext.on_load(ctx)
    ext.before_turn("hello")

    turn_complete = _mod.TurnComplete(usage=_mod.TokenUsage())
    ext.event_hook(turn_complete)

    audit = tmp_path / "aidlc-docs" / "audit.md"
    assert audit.exists()
    text = audit.read_text(encoding="utf-8")
    assert "hello" in text
    assert "Done" in text
