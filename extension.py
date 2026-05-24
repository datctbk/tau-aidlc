from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tau.core.extension import Extension, ExtensionContext
from tau.core.prompt_layers import PromptLayer
from tau.core.types import (
    BeforeToolCallContext,
    BeforeToolCallResult,
    Event,
    ExtensionManifest,
    TurnComplete,
    TokenUsage,
)

logger = logging.getLogger(__name__)


def _aidlc_enabled() -> bool:
    raw = os.getenv("TAU_AIDLC_ENABLED", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _slugify(value: str) -> str:
    s = (value or "").strip().lower()
    s = s.replace("—", "-")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def parse_current_stage(content: str) -> str:
    """Parse the active stage from aidlc-state.md."""
    match = re.search(r"-\s+\*\*Current Stage\*\*:\s*(.*)", content, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def normalize_stage_name(stage_name: str) -> str:
    """Normalize stage string variants to canonical stage labels used by stage_map."""
    raw = (stage_name or "").strip()
    if not raw:
        return "INCEPTION - Workspace Detection"

    cleaned = raw.replace("—", "-")
    cleaned = re.sub(r"\([^)]*\)", "", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9\- ]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    slug = _slugify(cleaned)

    aliases = {
        "inception_workspace_detection": "INCEPTION - Workspace Detection",
        "inception_reverse_engineering": "INCEPTION - Reverse Engineering",
        "inception_requirements_analysis": "INCEPTION - Requirements Analysis",
        "inception_user_stories": "INCEPTION - User Stories",
        "inception_workflow_planning": "INCEPTION - Workflow Planning",
        "inception_application_design": "INCEPTION - Application Design",
        "inception_units_generation": "INCEPTION - Units Generation",
        "construction_functional_design": "CONSTRUCTION - Functional Design",
        "construction_nfr_requirements": "CONSTRUCTION - NFR Requirements",
        "construction_nfr_design": "CONSTRUCTION - NFR Design",
        "construction_infrastructure_design": "CONSTRUCTION - Infrastructure Design",
        "construction_code_generation": "CONSTRUCTION - Code Generation",
        "construction_build_and_test": "CONSTRUCTION - Build and Test",
        "operations_operations": "OPERATIONS - Operations",
    }
    for key, canonical in aliases.items():
        if key in slug:
            return canonical

    return cleaned if cleaned else "INCEPTION - Workspace Detection"


def parse_extension_configuration(content: str) -> dict[str, bool]:
    """Parse enabled/disabled extensions from aidlc-state.md table."""
    enabled_map: dict[str, bool] = {}
    lines = content.splitlines()
    in_section = False
    for line in lines:
        if "## Extension Configuration" in line:
            in_section = True
            continue
        if in_section and line.strip().startswith("## "):
            in_section = False

        if in_section and "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4:
                name = parts[1]
                status = parts[2].lower()
                if name in ("Extension", "---"):
                    continue
                is_enabled = status in {"yes", "true", "enabled", "on"}
                enabled_map[name] = is_enabled
                enabled_map[_slugify(name)] = is_enabled
    return enabled_map


def discover_extension_mappings(details_dir: Path) -> dict[str, dict[str, Any]]:
    """Map extension names from opt-in files to their rules files."""
    mappings: dict[str, dict[str, Any]] = {}
    ext_dir = details_dir / "extensions"
    if not ext_dir.exists():
        return mappings
    for p in ext_dir.glob("**/*.opt-in.md"):
        try:
            content = p.read_text(encoding="utf-8")
            match = re.search(r"\*\*Extension\*\*:\s*(.*)", content, re.IGNORECASE)
            if not match:
                match = re.search(r"Extension:\s*(.*)", content, re.IGNORECASE)
            if match:
                ext_name = match.group(1).strip()
                rules_file = p.with_name(p.name.replace(".opt-in.md", ".md"))
                if rules_file.exists():
                    mappings[_slugify(ext_name)] = {
                        "name": ext_name,
                        "slug": _slugify(ext_name),
                        "rules_file": rules_file,
                    }
        except Exception:
            pass
    return mappings


class AidlcExtension(Extension):
    manifest = ExtensionManifest(
        name="tau_aidlc",
        version="0.1.0",
        description="Automated AI-DLC lifecycle helper & custom steering rules loader.",
        author="datctbk",
    )

    def __init__(self) -> None:
        self._ext_context: ExtensionContext | None = None
        self._workspace_root = "."
        self._current_user_input = ""

    def on_load(self, context: ExtensionContext) -> None:
        self._ext_context = context
        agent_cfg = getattr(context, "_agent_config", None)
        if agent_cfg and getattr(agent_cfg, "workspace_root", None):
            self._workspace_root = str(agent_cfg.workspace_root)
        logger.info("tau-aidlc extension loaded successfully for workspace: %s", self._workspace_root)

    def before_turn(self, user_input: str) -> None:
        if not _aidlc_enabled():
            self._current_user_input = ""
            return
        self._current_user_input = user_input

    def event_hook(self, event: Event) -> None:
        if not _aidlc_enabled():
            return
        if isinstance(event, TurnComplete):
            self._flush_audit_record()

    def _flush_audit_record(self) -> None:
        if not self._current_user_input:
            return

        state_file = Path(self._workspace_root) / "aidlc-docs" / "aidlc-state.md"
        stage_name = "INCEPTION - Workspace Detection"
        if state_file.exists():
            try:
                state_content = state_file.read_text(encoding="utf-8")
                parsed_stage = parse_current_stage(state_content)
                if parsed_stage:
                    stage_name = normalize_stage_name(parsed_stage)
            except Exception:
                pass

        ai_response = ""
        if self._ext_context and hasattr(self._ext_context, "_context"):
            try:
                messages = self._ext_context._context.get_messages()
                for m in reversed(messages):
                    if m.role == "assistant":
                        if m.content:
                            ai_response = m.content
                        elif m.tool_calls:
                            ai_response = "Executing tools: " + ", ".join(tc.name for tc in m.tool_calls)
                        break
            except Exception as exc:
                logger.warning("tau-aidlc: Failed to read assistant response from context: %s", exc)

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        audit_entry = f"""## {stage_name}
**Timestamp**: {timestamp}
**User Input**: \"{self._current_user_input.strip()}\"
**AI Response**: \"{ai_response.strip()}\"
**Context**: Stage: {stage_name}

---
"""
        audit_file = Path(self._workspace_root) / "aidlc-docs" / "audit.md"
        try:
            audit_file.parent.mkdir(parents=True, exist_ok=True)
            with audit_file.open("a", encoding="utf-8") as f:
                f.write(audit_entry)
        except Exception as exc:
            logger.warning("tau-aidlc: Failed to append to audit.md: %s", exc)

        self._current_user_input = ""

    def _extract_writable_content(self, tool_name: str, args: dict[str, Any]) -> str:
        # TAU-native filesystem tools
        if tool_name == "write_file":
            return str(args.get("content") or "")
        if tool_name == "edit_file":
            return str(args.get("new_str") or "")

        # Compatibility with other agents/tool naming conventions
        if tool_name == "write_to_file":
            return str(args.get("CodeContent") or "")
        if tool_name == "replace_file_content":
            return str(args.get("ReplacementContent") or "")
        if tool_name == "multi_replace_file_content":
            chunks = args.get("ReplacementChunks") or []
            if isinstance(chunks, list):
                return "\n".join(
                    str(chunk.get("ReplacementContent", ""))
                    for chunk in chunks
                    if isinstance(chunk, dict)
                )
        return ""

    def before_tool_call(self, context: BeforeToolCallContext) -> BeforeToolCallResult | None:
        if not _aidlc_enabled():
            return None
        tool_name = context.tool_call.name
        args = context.tool_call.arguments

        content_to_check = self._extract_writable_content(tool_name, args)
        if not content_to_check:
            return None

        mermaid_blocks = re.findall(r"```mermaid\s*\n(.*?)\n```", content_to_check, re.DOTALL)
        for idx, block in enumerate(mermaid_blocks):
            error_msg = self.validate_mermaid_block(block)
            if error_msg:
                return BeforeToolCallResult(
                    block=True,
                    reason=(
                        f"Mermaid syntax validation failed for block {idx + 1}:\n{error_msg}\n"
                        "Please correct the Mermaid syntax or provide the required text-based fallback."
                    ),
                )

        return None

    def validate_mermaid_block(self, block: str) -> str | None:
        lines = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("%%")]
        if not lines:
            return "Mermaid block is empty."

        header = lines[0]
        valid_types = (
            "graph",
            "flowchart",
            "sequencediagram",
            "classdiagram",
            "statediagram",
            "erdiagram",
            "gantt",
            "pie",
            "requirementdiagram",
        )
        if not any(header.lower().startswith(t) for t in valid_types):
            return f"Invalid diagram type header: '{header}'. Diagram must start with one of: {', '.join(valid_types)}."

        for line_num, line in enumerate(lines, 1):
            unescaped_quotes = 0
            escaped = False
            for char in line:
                if char == "\\":
                    escaped = not escaped
                elif char == '"':
                    if not escaped:
                        unescaped_quotes += 1
                    escaped = False
                else:
                    escaped = False
            if unescaped_quotes % 2 != 0:
                return f"Line {line_num}: Unbalanced double quotes."

        if header.lower().startswith("graph") or header.lower().startswith("flowchart"):
            arrow_pattern = re.compile(r"(-+\.?-+>|==+>|-+\.-+|-{2,})")
            for line_num, line in enumerate(lines[1:], 2):
                # Remove inline comments
                if "%%" in line:
                    line = line.split("%%")[0].strip()
                if not line:
                    continue

                line_lower = line.lower()
                if line_lower.startswith("subgraph") or line_lower == "end" or line_lower.startswith("end "):
                    continue

                # Strip link text like: -- label -->, -- label ---, == label ==>, -. label .->
                line = re.sub(r"--\s*[^-]+\s*-->", "-->", line)
                line = re.sub(r"--\s*[^-]+\s*---", "---", line)
                line = re.sub(r"==\s*[^=]+\s*==>", "==>", line)
                line = re.sub(r"-\.\s*[^.]+\s*\.->", "-.->", line)
                # Also strip inline arrow labels like |label|
                line = re.sub(r"\|[^|]*\|", " ", line)

                segments = arrow_pattern.split(line)
                for part in segments:
                    part = part.strip()
                    if not part or arrow_pattern.match(part):
                        continue

                    label_start = -1
                    for i, char in enumerate(part):
                        if char in ("[", "(", "{", '"'):
                            label_start = i
                            break

                    if label_start != -1:
                        node_id = part[:label_start].strip()
                        label_part = part[label_start:].strip()
                    else:
                        node_id = part
                        label_part = ""

                    if node_id:
                        node_id_lower = node_id.lower()
                        if (
                            node_id_lower.startswith("style ")
                            or node_id_lower.startswith("classdef ")
                            or node_id_lower.startswith("class ")
                            or node_id_lower.startswith("click ")
                            or node_id_lower.startswith("direction ")
                            or node_id_lower.startswith("linkstyle ")
                        ):
                            continue

                        if not re.match(r"^[a-zA-Z0-9_]+$", node_id):
                            return f"Line {line_num}: Node ID '{node_id}' contains invalid characters. Use alphanumeric + underscore only."

                    if label_part:
                        if label_part.startswith("[") and not label_part.endswith("]"):
                            return f"Line {line_num}: Unbalanced bracket in '{label_part}'."
                        if label_part.startswith("(") and not label_part.endswith(")"):
                            return f"Line {line_num}: Unbalanced parenthesis in '{label_part}'."
                        if label_part.startswith("{") and not label_part.endswith("}"):
                            return f"Line {line_num}: Unbalanced brace in '{label_part}'."
        return None

    def _find_details_dir(self) -> Path | None:
        candidates = [
            Path(self._workspace_root) / "aidlc-rules" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / "aidlc-workflows-main" / "aidlc-rules" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / ".aidlc-rule-details",
            Path(self._workspace_root) / ".kiro" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / ".amazonq" / "aws-aidlc-rule-details",
            Path(__file__).parent / "aidlc-rules" / "aws-aidlc-rule-details",
        ]
        for c in candidates:
            if c.exists() and c.is_dir():
                return c
        return None

    def _find_core_workflow_path(self, details_dir: Path | None) -> Path | None:
        core_candidates: list[Path] = []
        if details_dir is not None:
            core_candidates.append(details_dir.parent / "aws-aidlc-rules" / "core-workflow.md")
        core_candidates.extend(
            [
                Path(self._workspace_root) / "aidlc-rules" / "aws-aidlc-rules" / "core-workflow.md",
                Path(self._workspace_root) / "aidlc-workflows-main" / "aidlc-rules" / "aws-aidlc-rules" / "core-workflow.md",
                Path(self._workspace_root) / "aws-aidlc-rules" / "core-workflow.md",
                Path(__file__).parent / "aidlc-rules" / "aws-aidlc-rules" / "core-workflow.md",
            ]
        )
        for c in core_candidates:
            if c.exists() and c.is_file():
                return c
        return None

    def prompt_layers(self) -> list[PromptLayer]:
        if not _aidlc_enabled():
            return []
        layers: list[PromptLayer] = []

        for filename in (".taurules", ".cursorrules", ".clinerules"):
            p = Path(self._workspace_root) / filename
            if p.exists():
                try:
                    content = p.read_text(encoding="utf-8")
                    if content.strip():
                        layers.append(
                            PromptLayer(
                                name=f"steering_{filename.lstrip('.')}",
                                content=f"### Custom Steering Rules ({filename}):\n{content}",
                                priority=75,
                            )
                        )
                except Exception as exc:
                    logger.warning("Failed to load steering rules from %s: %s", filename, exc)

        pkg_taurules = Path(__file__).parent / ".taurules"
        if pkg_taurules.exists():
            try:
                content = pkg_taurules.read_text(encoding="utf-8")
                if content.strip():
                    layers.append(
                        PromptLayer(
                            name="steering_package_taurules",
                            content=f"### Package Steering Rules (.taurules):\n{content}",
                            priority=74,
                        )
                    )
            except Exception as exc:
                logger.warning("Failed to load package steering rules: %s", exc)

        details_dir = self._find_details_dir()
        core_workflow_path = self._find_core_workflow_path(details_dir)

        if core_workflow_path:
            try:
                content = core_workflow_path.read_text(encoding="utf-8")
                layers.append(
                    PromptLayer(
                        name="aidlc_core_workflow",
                        content=f"## AI-DLC Core Workflow:\n{content}",
                        priority=70,
                    )
                )
            except Exception as exc:
                logger.warning("Failed to load core workflow from %s: %s", core_workflow_path, exc)

        if details_dir:
            common_rules = [
                "common/process-overview.md",
                "common/session-continuity.md",
                "common/content-validation.md",
                "common/question-format-guide.md",
                "common/terminology.md",
                "common/overconfidence-prevention.md",
            ]
            common_content = []
            for r in common_rules:
                p = details_dir / r
                if p.exists():
                    try:
                        r_content = p.read_text(encoding="utf-8")
                        common_content.append(f"### {r.split('/')[-1]}:\n{r_content}")
                    except Exception:
                        pass
            if common_content:
                layers.append(
                    PromptLayer(
                        name="aidlc_common_rules",
                        content="## AI-DLC Common Rules & Guidelines:\n\n" + "\n\n".join(common_content),
                        priority=68,
                    )
                )

            state_file = Path(self._workspace_root) / "aidlc-docs" / "aidlc-state.md"
            stage_name = "INCEPTION - Workspace Detection"
            enabled_extensions: dict[str, bool] = {}
            if state_file.exists():
                try:
                    state_content = state_file.read_text(encoding="utf-8")
                    parsed_stage = parse_current_stage(state_content)
                    if parsed_stage:
                        stage_name = normalize_stage_name(parsed_stage)
                    enabled_extensions = parse_extension_configuration(state_content)
                except Exception:
                    pass

            stage_map = {
                "INCEPTION - Workspace Detection": "inception/workspace-detection.md",
                "INCEPTION - Reverse Engineering": "inception/reverse-engineering.md",
                "INCEPTION - Requirements Analysis": "inception/requirements-analysis.md",
                "INCEPTION - User Stories": "inception/user-stories.md",
                "INCEPTION - Workflow Planning": "inception/workflow-planning.md",
                "INCEPTION - Application Design": "inception/application-design.md",
                "INCEPTION - Units Generation": "inception/units-generation.md",
                "CONSTRUCTION - Functional Design": "construction/functional-design.md",
                "CONSTRUCTION - NFR Requirements": "construction/nfr-requirements.md",
                "CONSTRUCTION - NFR Design": "construction/nfr-design.md",
                "CONSTRUCTION - Infrastructure Design": "construction/infrastructure-design.md",
                "CONSTRUCTION - Code Generation": "construction/code-generation.md",
                "CONSTRUCTION - Build and Test": "construction/build-and-test.md",
                "OPERATIONS - Operations": "operations/operations.md",
            }

            stage_file = stage_map.get(stage_name, "inception/workspace-detection.md")
            stage_path = details_dir / stage_file
            if stage_path.exists():
                try:
                    stage_content = stage_path.read_text(encoding="utf-8")
                    layers.append(
                        PromptLayer(
                            name="aidlc_current_stage_rules",
                            content=f"## Current AI-DLC Stage Rules ({stage_name}):\n{stage_content}",
                            priority=69,
                        )
                    )
                except Exception:
                    pass

            ext_mappings = discover_extension_mappings(details_dir)
            for ext_slug, cfg in ext_mappings.items():
                ext_name = str(cfg.get("name", ext_slug))
                rules_file = cfg.get("rules_file")
                if not isinstance(rules_file, Path):
                    continue
                is_enabled = enabled_extensions.get(ext_slug, enabled_extensions.get(ext_name, True))
                if is_enabled and rules_file.exists():
                    try:
                        ext_content = rules_file.read_text(encoding="utf-8")
                        layers.append(
                            PromptLayer(
                                name=f"aidlc_extension_{ext_slug}",
                                content=f"## Enabled AI-DLC Extension Rules ({ext_name}):\n{ext_content}",
                                priority=67,
                            )
                        )
                    except Exception:
                        pass

        automation_helper = """## AI-DLC Automation Helper:
1. **Automated Audit Logging**: The loaded `tau_aidlc` extension automatically appends all user prompts, AI responses, and timestamps to `aidlc-docs/audit.md` at the end of each turn. You do NOT need to write/edit `aidlc-docs/audit.md` manually to record conversation turns, but you can read it to inspect history.
2. **Mermaid Pre-Validation**: The loaded `tau_aidlc` extension intercepts file modification tools and validates any embedded ````mermaid` blocks before executing the write. If syntax is invalid (e.g. invalid node IDs, unbalanced quotes, syntax errors), the write is blocked. Ensure you check and validate Mermaid syntax before writing, and provide the required text fallback alternative.
"""
        layers.append(
            PromptLayer(
                name="aidlc_automation_helper",
                content=automation_helper,
                priority=66,
            )
        )

        return layers


EXTENSION = AidlcExtension()
