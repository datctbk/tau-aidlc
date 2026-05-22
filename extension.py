"""tau-aidlc extension for tau.

Implements:
1. Custom steering rules loading (.taurules, .cursorrules, .clinerules)
2. AI-DLC rules and stage-specific rules loading
3. Automated audit trails in aidlc-docs/audit.md
4. Mermaid diagram syntax pre-validation
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tau.core.extension import Extension, ExtensionContext
from tau.core.types import (
    ExtensionManifest,
    BeforeToolCallContext,
    BeforeToolCallResult,
    TextChunk,
    TextDelta,
    TurnComplete,
    Event,
)
from tau.core.prompt_layers import PromptLayer

logger = logging.getLogger(__name__)


def parse_current_stage(content: str) -> str:
    """Parse the active stage from aidlc-state.md."""
    match = re.search(r"-\s+\*\*Current Stage\*\*:\s*(.*)", content, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def parse_extension_configuration(content: str) -> dict[str, bool]:
    """Parse enabled/disabled extensions from aidlc-state.md table."""
    enabled_map = {}
    lines = content.splitlines()
    in_section = False
    for line in lines:
        if "## Extension Configuration" in line:
            in_section = True
            continue
        elif in_section and line.strip().startswith("## "):
            in_section = False
            
        if in_section:
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 4:
                    name = parts[1]
                    status = parts[2].lower()
                    if name in ("Extension", "---"):
                        continue
                    enabled_map[name] = (status == "yes" or status == "true")
    return enabled_map


def discover_extension_mappings(details_dir: Path) -> dict[str, Path]:
    """Map extension names from opt-in files to their rules files."""
    mappings = {}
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
                    mappings[ext_name] = rules_file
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
        self._current_user_input = user_input

    def event_hook(self, event: Event) -> None:
        # TurnComplete is fired when the agent finishes its response
        if isinstance(event, TurnComplete):
            self._flush_audit_record()

    def _flush_audit_record(self) -> None:
        if not self._current_user_input:
            return
        
        # Read current stage from aidlc-state.md
        state_file = Path(self._workspace_root) / "aidlc-docs" / "aidlc-state.md"
        stage_name = "INCEPTION - Workspace Detection"
        if state_file.exists():
            try:
                state_content = state_file.read_text(encoding="utf-8")
                parsed_stage = parse_current_stage(state_content)
                if parsed_stage:
                    stage_name = parsed_stage
            except Exception:
                pass

        # Get AI response from session context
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
        
        # Format the entry cleanly
        audit_entry = f"""## {stage_name}
**Timestamp**: {timestamp}
**User Input**: "{self._current_user_input.strip()}"
**AI Response**: "{ai_response.strip()}"
**Context**: Stage: {stage_name}

---
"""
        # Append to audit.md
        audit_file = Path(self._workspace_root) / "aidlc-docs" / "audit.md"
        try:
            audit_file.parent.mkdir(parents=True, exist_ok=True)
            with audit_file.open("a", encoding="utf-8") as f:
                f.write(audit_entry)
        except Exception as exc:
            logger.warning("tau-aidlc: Failed to append to audit.md: %s", exc)

        # Clear turn variables
        self._current_user_input = ""

    def before_tool_call(self, context: BeforeToolCallContext) -> BeforeToolCallResult | None:
        tool_name = context.tool_call.name
        args = context.tool_call.arguments
        
        # Determine the content to be written
        content_to_check = ""
        if tool_name == "write_to_file":
            content_to_check = args.get("CodeContent") or ""
        elif tool_name in ("replace_file_content", "multi_replace_file_content"):
            if tool_name == "replace_file_content":
                content_to_check = args.get("ReplacementContent") or ""
            else: # multi_replace_file_content
                chunks = args.get("ReplacementChunks") or []
                content_to_check = "\n".join(
                    chunk.get("ReplacementContent", "") for chunk in chunks if isinstance(chunk, dict)
                )

        if not content_to_check:
            return None

        # Scan for Mermaid blocks
        mermaid_blocks = re.findall(r"```mermaid\s*\n(.*?)\n```", content_to_check, re.DOTALL)
        for idx, block in enumerate(mermaid_blocks):
            error_msg = self.validate_mermaid_block(block)
            if error_msg:
                # Intercept and block execution!
                return BeforeToolCallResult(
                    block=True,
                    reason=f"Mermaid syntax validation failed for block {idx + 1}:\n{error_msg}\n"
                           f"Please correct the Mermaid syntax or provide the required text-based fallback."
                )

        return None

    def validate_mermaid_block(self, block: str) -> str | None:
        lines = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("%%")]
        if not lines:
            return "Mermaid block is empty."
            
        header = lines[0]
        valid_types = ("graph", "flowchart", "sequencediagram", "classdiagram", "statediagram", "erdiagram", "gantt", "pie", "requirementdiagram")
        if not any(header.lower().startswith(t) for t in valid_types):
            return f"Invalid diagram type header: '{header}'. Diagram must start with one of: {', '.join(valid_types)}."
            
        # Balancer check for quotes
        for line_num, line in enumerate(lines, 1):
            unescaped_quotes = 0
            escaped = False
            for char in line:
                if char == '\\':
                    escaped = not escaped
                elif char == '"':
                    if not escaped:
                        unescaped_quotes += 1
                    escaped = False
                else:
                    escaped = False
            if unescaped_quotes % 2 != 0:
                return f"Line {line_num}: Unbalanced double quotes."

        # Specific flowchart ID checks
        if header.lower().startswith("graph") or header.lower().startswith("flowchart"):
            arrow_pattern = re.compile(r"(-+\.?-+>|==+>|-+\.-+|-{2,})")
            for line_num, line in enumerate(lines[1:], 2):
                if line.startswith("subgraph ") or line == "end":
                    continue
                
                # Split line by arrows
                segments = arrow_pattern.split(line)
                for part in segments:
                    part = part.strip()
                    if not part or arrow_pattern.match(part):
                        continue
                    
                    label_start = -1
                    for i, char in enumerate(part):
                        if char in ('[', '(', '{', '"'):
                            label_start = i
                            break
                    
                    if label_start != -1:
                        node_id = part[:label_start].strip()
                        label_part = part[label_start:].strip()
                    else:
                        node_id = part
                        label_part = ""
                    
                    # Style/Class declarations skip
                    if node_id:
                        if (
                            node_id.startswith("style ")
                            or node_id.startswith("classDef ")
                            or node_id.startswith("class ")
                            or node_id.startswith("click ")
                        ):
                            continue
                        
                        if not re.match(r"^[a-zA-Z0-9_]+$", node_id):
                            return f"Line {line_num}: Node ID '{node_id}' contains invalid characters. Use alphanumeric + underscore only."
                    
                    if label_part:
                        if label_part.startswith('[') and not label_part.endswith(']'):
                            return f"Line {line_num}: Unbalanced bracket in '{label_part}'."
                        if label_part.startswith('(') and not label_part.endswith(')'):
                            return f"Line {line_num}: Unbalanced parenthesis in '{label_part}'."
                        if label_part.startswith('{') and not label_part.endswith('}'):
                            return f"Line {line_num}: Unbalanced brace in '{label_part}'."
        return None

    def prompt_layers(self) -> list[PromptLayer]:
        layers = []
        
        # 1. Load Custom Steering Rules from workspace root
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

        # Also load package-level .taurules if it exists in the extension directory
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

        # 2. Load AI-DLC Core Workflow and rules details
        details_dir = None
        core_workflow_path = None
        
        candidates = [
            Path(__file__).parent / "aidlc-rules" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / "aidlc-rules" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / ".aidlc-rule-details",
            Path(self._workspace_root) / ".kiro" / "aws-aidlc-rule-details",
            Path(self._workspace_root) / ".amazonq" / "aws-aidlc-rule-details",
            # Fallback to Downloads directory
            Path("/Users/trantandat/Downloads/aidlc-workflows-main/aidlc-rules/aws-aidlc-rule-details"),
        ]
        
        for c in candidates:
            if c.exists() and c.is_dir():
                details_dir = c
                break
                
        core_candidates = [
            Path(__file__).parent / "aidlc-rules" / "aws-aidlc-rules" / "core-workflow.md",
            Path(self._workspace_root) / "aidlc-rules" / "aws-aidlc-rules" / "core-workflow.md",
            Path(self._workspace_root) / "aws-aidlc-rules" / "core-workflow.md",
            Path("/Users/trantandat/Downloads/aidlc-workflows-main/aidlc-rules/aws-aidlc-rules/core-workflow.md"),
        ]
        if details_dir:
            core_candidates.insert(0, details_dir.parent / "aws-aidlc-rules" / "core-workflow.md")
            
        for c in core_candidates:
            if c.exists() and c.is_file():
                core_workflow_path = c
                break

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
            # Load common rules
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

            # Read state & load current stage rules
            state_file = Path(self._workspace_root) / "aidlc-docs" / "aidlc-state.md"
            stage_name = "INCEPTION - Workspace Detection"
            enabled_extensions = {}
            if state_file.exists():
                try:
                    state_content = state_file.read_text(encoding="utf-8")
                    parsed_stage = parse_current_stage(state_content)
                    if parsed_stage:
                        stage_name = parsed_stage
                    enabled_extensions = parse_extension_configuration(state_content)
                except Exception:
                    pass

            # Map stage name to details file path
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

            # Load enabled extensions rules
            ext_mappings = discover_extension_mappings(details_dir)
            for ext_name, rules_file in ext_mappings.items():
                is_enabled = enabled_extensions.get(ext_name, True)
                if is_enabled:
                    if rules_file.exists():
                        try:
                            ext_content = rules_file.read_text(encoding="utf-8")
                            layers.append(
                                PromptLayer(
                                    name=f"aidlc_extension_{ext_name.lower().replace(' ', '_')}",
                                    content=f"## Enabled AI-DLC Extension Rules ({ext_name}):\n{ext_content}",
                                    priority=67,
                                )
                            )
                        except Exception:
                            pass

        # 3. Add system prompt helper for audit & validation automation
        automation_helper = """## AI-DLC Automation Helper:
1. **Automated Audit Logging**: The loaded `tau_aidlc` extension automatically appends all user prompts, AI responses, and timestamps to `aidlc-docs/audit.md` at the end of each turn. You do NOT need to write/edit `aidlc-docs/audit.md` manually to record conversation turns, but you can read it to inspect history.
2. **Mermaid Pre-Validation**: The loaded `tau_aidlc` extension intercepts all file modification tools (e.g. `write_to_file`, `replace_file_content`, `multi_replace_file_content`) and validates any embedded ````mermaid` blocks before executing the write. If syntax is invalid (e.g. invalid node IDs, unbalanced quotes, syntax errors), the write is blocked. Ensure you check and validate Mermaid syntax before writing, and provide the required text fallback alternative.
"""
        layers.append(
            PromptLayer(
                name="aidlc_automation_helper",
                content=automation_helper,
                priority=66,
            )
        )

        return layers


# Expose EXTENSION instance for Tau's loader
EXTENSION = AidlcExtension()
