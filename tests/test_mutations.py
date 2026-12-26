#!/usr/bin/env python3
"""Prove the guards can fail: revert each fix and require a test to die.

Run: pytest tests/test_mutations.py

This exists because the recurring defect in this package is not a wrong guard, it is a
guard that CANNOT fail. Seven of them shipped green across a single review cycle — a
traversal fixture with no brief to traverse to, a hostile git config git never parsed,
exit-code assertions written against the module's own constants, a prompt test reading the
file the CLI wrote rather than what the runner received, an effort assertion whose expected
value was the default. Each was found by a reviewer running mutations by hand.

So the harness lives in the repository and runs as a check. Every entry below is a
one-line reversion of a real fix; the suite fails if the unit tests survive any of them.

THREE controls make this trustworthy rather than decorative, and it needs all three because
the first version of this file had none of them and was worthless in a way that read as a
perfect score — 23 kills in three seconds, every one a ModuleNotFoundError, because the
suite was copied to a path its own import bootstrap could not resolve. Two independent
reviewers found it. A harness that cannot fail is the exact defect it exists to catch, so:

  * **The scratch suite must PASS unmutated** before any kill is believed
    (`test_the_scratch_suite_runs_before_any_mutation_is_believed`). Without this, anything
    that stops the suite from running at all counts as every guard working.
  * **A mutation that merely breaks the code is not a kill**
    (`test_a_mutation_that_merely_breaks_the_code_is_not_counted_as_a_kill`). A syntax error
    exits non-zero without any guard firing; counting that would let a table of garbage
    report a perfect score. A run is a kill only if it actually executed tests and failed.
  * **Each probe must match EXACTLY once.** A pattern that silently stops matching reports a
    false kill; that happened twice while this was a scratch script, and once produced a
    "survivor" that was really a broken probe.

The reverted line is quoted in each entry, so a reader can see what is being undone.

TWO TIERS, because one tier was quietly covering two thirds of the package.

This file used to hold only mutations the UNIT suite could kill, and said the rest were
"swept manually". That left `cli.py` and `runner.py` — the run lock, the artifact clear,
both watchdogs, the process-group kill — with ZERO entries between them, backed by a
sentence in a docstring. A claim about coverage, in the one file whose whole job is to
replace claims about coverage with checks. Four modules had no entry at all.

  * **unit** — the whole unit suite per mutation, seconds each, run serially.
  * **process** — `tests/test_process.py` for the tests named in the entry's `selector`.
    Slower, because these mutations disable the very watchdogs whose tests then wait out
    their own timeouts, so the tier runs concurrently: it is bounded by stub sleeps rather
    than by CPU, and the mutations are fully independent. A selector matching nothing makes
    pytest exit 5, which `executed_tests` classifies as proving nothing rather than as a
    kill.

`test_every_module_is_represented_or_explicitly_exempt` stops a module having no entries
unnoticed: one with neither an entry nor a written exemption in `UNMUTATED_MODULES` fails
the suite. One module is exempt and says why.

WHAT THAT CHECK DOES NOT CLAIM. It is MODULE granularity, not guard granularity. cli.py and
validate.py each have fewer entries than raise sites. So "every
module is represented" is enforced, and "every guard can fail" is not — the table is a
growing floor, not a proof of completeness, and the honest way to extend it is still to ask
which guard has no entry and write one. Saying otherwise here would be the same
coverage-shaped claim this file exists to disbelieve.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

SRC = Path(__file__).resolve().parent.parent

# Which copy of the library gets mutated. The unit and process checks both run the BUILT
# package, so a harness that mutates the source tree proves the source's guards can fail —
# a claim about a different set of files from the ones that ship. They are the same modulo
# packaging, which is why this was only a P3, but "modulo packaging" is an assumption and
# this file is where assumptions go to be checked.
#
# PERSONA_REVIEW_PKG points at the installed site-packages; the flake checks set it. Falling
# back to the source tree keeps a bare `pytest` working in a checkout, and
# `test_the_mutated_library_is_the_one_that_ships` asserts the flake's copy is in use
# whenever the variable is set, so the fallback cannot silently become the default in CI.
PACKAGE_ROOT = Path(os.environ.get("PERSONA_REVIEW_PKG") or SRC)


@dataclass(frozen=True)
class Mutation:
    name: str
    path: str
    pattern: str
    replacement: str
    # Which suite is expected to kill it, and — for the process tier — the `-k` expression
    # naming the tests that should. A process mutation runs the whole process suite only for
    # the selected tests, because running all 85 per mutation would take hours.
    suite: str = "unit"
    selector: str = ""


# Modules with no mutation entry, and why. Checked by `test_every_module_is_represented`, so
# "swept manually" stops being a claim in a docstring and becomes a list someone had to
# write down. A new module with no entries fails that test until it is covered or listed.
UNMUTATED_MODULES: dict[str, str] = {
    # Probes a real authenticated `grok` binary for CLI drift. No automated check drives it —
    # the same reason it is omitted from the coverage gate — so there is no test to kill.
    "flags.py": "manual CLI-drift probe; no automated check exercises it",
}


MUTATIONS: list[Mutation] = [
    Mutation(
        # The P0 two model families found independently: allow anything around the answer
        # and a give-up that appends the brief's own empty example reads as a clean review.
        "object mode accepts prose around the answer again",
        "persona_review/validate.py",
        r"    try:\n        decoded = loads\(text\)\n    except ValueError as exc:",
        "    import re as _re\n"
        "    _m = _re.search(r'\\{.*\\}', text, _re.S)\n"
        "    text = _m.group(0) if _m else text\n"
        "    try:\n        decoded = loads(text)\n    except ValueError as exc:",
    ),
    Mutation(
        "numeric union loses the bool carve-out",
        "persona_review/validate.py",
        r'        numeric = any\(name in \("integer", "number"\) for name in names\)',
        '        numeric = all(name in ("integer", "number") for name in names)',
    ),
    Mutation(
        "unimplemented schema keywords silently ignored",
        "persona_review/validate.py",
        r"    unknown = sorted\(set\(spec\) - ENFORCED_KEYWORDS - IGNORED_KEYWORDS\)",
        "    unknown = []",
    ),
    Mutation(
        "nested object rules accepted but never enforced",
        "persona_review/validate.py",
        r'            for deeper in \("required", "properties"\):',
        "            for deeper in ():",
    ),
    Mutation(
        "tuple-form items accepted",
        "persona_review/validate.py",
        r"    if items is not None and not isinstance\(items, dict\):",
        "    if False:",
    ),
    Mutation(
        "minimum and maximum ignored",
        "persona_review/validate.py",
        r'        low_n, high_n = spec\.get\("minimum"\), spec\.get\("maximum"\)',
        "        low_n, high_n = None, None",
    ),
    Mutation(
        "array item types ignored",
        "persona_review/validate.py",
        r'        items = spec\.get\("items"\)\n        if isinstance\(items, dict\):',
        '        items = spec.get("items")\n        if False:',
    ),
    Mutation(
        "per-finding required keys unenforced",
        "persona_review/validate.py",
        r"        absent = \[k for k in required_fields "
        r"if isinstance\(k, str\) and k not in entry\]",
        "        absent = []",
    ),
    Mutation(
        "grok subtype treated as optional",
        "persona_review/validate.py",
        r"    if not isinstance\(subtype, str\) or subtype not in GOOD_SUBTYPES:",
        "    if subtype is not None and subtype not in GOOD_SUBTYPES:",
    ),
    Mutation(
        "grok stop_reason treated as optional",
        "persona_review/validate.py",
        r"    if not isinstance\(stop, str\):",
        "    if False:",
    ),
    Mutation(
        # Two HEALTHY terminal events: the second silently became the verdict, so a real P0
        # review reported clean. Every status check passes because it genuinely is healthy.
        "multiple grok result events resolve to one instead of being refused",
        "persona_review/validate.py",
        r"    if len\(results\) > 1:",
        "    if False:",
    ),
    Mutation(
        # U+2028, U+2029 and U+0085 ride raw inside JSON strings; a record cut at one parses
        # as neither half, and a successful read became a call that never finished.
        "an NDJSON stream is split at every Unicode line break",
        "persona_review/validate.py",
        r'    return text\.split\("\\n"\)$',
        "    return text.splitlines()",
    ),
    Mutation(
        "the grok answer is read from lines split at every Unicode line break",
        "persona_review/validate.py",
        r"objects\(ndjson_lines\(text\)\) if event",
        "objects(text.splitlines()) if event",
    ),
    Mutation(
        "the gate counts grok from lines split at every Unicode line break",
        "persona_review/validate.py",
        r"        objects\(ndjson_lines\(text\)\)\n        if evidence",
        "        objects(text.splitlines())\n        if evidence",
    ),
    Mutation(
        "the codex stream file is split at every Unicode line break",
        "persona_review/validate.py",
        r"        yield from objects\(handle\)$",
        "        yield from objects(handle.read().splitlines())",
    ),
    Mutation(
        "grok is_error accepted when absent",
        "persona_review/validate.py",
        r'    if result\.get\("is_error"\) is not False:',
        '    if result.get("is_error"):',
    ),
    Mutation(
        # Found by asking which guards had no entry here: mutating this left all 64 unit
        # tests green. An unguarded guard is exactly what this table exists to surface.
        "unknown extraction mode falls through to a real mode",
        "persona_review/validate.py",
        r'    fail\(f"unknown extraction mode \{mode!r\}"\)',
        "    return from_object_file(text)",
    ),
    Mutation(
        "a malformed structured_output falls through to the raw text",
        "persona_review/validate.py",
        r"        if not isinstance\(obj, dict\) or \(key is not None and key not in obj\):",
        "        if False:",
    ),
    Mutation(
        # The production incident: one turn, zero tool calls, 151 output tokens, a
        # schema-valid empty findings array, exit 0. Every schema rule above passes on that
        # answer, because the answer is fine — it is the RUN that never happened.
        "a run that made no tool calls certifies a clean review again",
        "persona_review/validate.py",
        r"    if inspects and stats\.local_tool_calls == 0:",
        "    if False:",
    ),
    Mutation(
        # A run whose only calls were web searches read the internet, not the repository.
        # Refusing on the total passes it, because searches are calls.
        "the refusal counts web searches as having inspected the repository",
        "persona_review/validate.py",
        r"    if inspects and stats\.local_tool_calls == 0:",
        "    if inspects and stats.tool_calls == 0:",
    ),
    Mutation(
        # The refusal names local calls; a run that made other calls has to say so, or the
        # message reads "3 tool calls" beside "made no local tool calls" with no way to see why.
        "the refusal's run description drops the local count",
        "persona_review/validate.py",
        r"    elif stats\.local_tool_calls != stats\.tool_calls:",
        "    elif False:",
    ),
    Mutation(
        # "(0 local)" alone describes a run that never tried, beside a refusal of one whose
        # every attempt failed.
        "the refusal's run description drops the attempts",
        "persona_review/validate.py",
        r"    if attempts is not None and attempts > stats\.local_tool_calls:",
        "    if False:",
    ),
    Mutation(
        # The c156 incident: every command failed, all five counted, exit 0 on nothing read.
        "a codex command counts whatever its exit code",
        "persona_review/validate.py",
        r'    return _whole_number\(item\.get\("exit_code"\)\) == 0',
        "    return True",
    ),
    Mutation(
        # `item.started` carries exit code null for every call, so reading it records a
        # failure that has not happened and quotes the wrong output.
        "codex success is read from the start event too",
        "persona_review/validate.py",
        r'            if not is_local or kind != "item\.completed":',
        "            if not is_local:",
    ),
    Mutation(
        "a codex call reported complete twice succeeds twice",
        "persona_review/validate.py",
        r"        if len\(kinds\[ident\]\) == 1 and all\(outcomes\):\n            local \+= 1",
        "        if len(kinds[ident]) == 1 and all(outcomes):\n            local += len(outcomes)",
    ),
    Mutation(
        # A command's start and a write's completion under one id read as one command that
        # completed.
        "a codex id two kinds share pairs anyway",
        "persona_review/validate.py",
        r"        if len\(kinds\[ident\]\) == 1 and all\(outcomes\):",
        "        if all(outcomes):",
    ),
    Mutation(
        "a codex id completed both ways counts",
        "persona_review/validate.py",
        r"        if len\(kinds\[ident\]\) == 1 and all\(outcomes\):",
        "        if len(kinds[ident]) == 1 and any(outcomes):",
    ),
    Mutation(
        "a codex call pairs its events on the id alone",
        "persona_review/validate.py",
        r"                if \(ident, item_kind\) not in seen:",
        "                if ident not in {seen_id for seen_id, _ in seen}:",
    ),
    Mutation(
        "an id-less codex call that worked is never counted as succeeded",
        "persona_review/validate.py",
        r"            elif succeeded:\n                local \+= 1",
        "            elif succeeded:\n                pass",
    ),
    Mutation(
        # Not 6: the model tried. Reverting this blames it with the status that invites a
        # retry, on every run of a provider that cannot start a command.
        "a run whose every local call failed is refused as vacuous",
        "persona_review/validate.py",
        r"        if stats\.local_tool_attempts:",
        "        if False:",
    ),
    Mutation(
        # False for a search that ran and matched nothing, which fails the rule too.
        "the exit-3 refusal claims nothing of the repository was read",
        "persona_review/validate.py",
        r'"not start and a call that ran and exited non-zero both count as failed, so no "\n'
        r'                "successful local call stands behind anything the run reported; the '
        r'evidence "\n                f"is \{provenance_out\}\."',
        '"not start and a call that ran and exited non-zero both count as failed, and "\n'
        '                "either way nothing of the repository was read, so nothing the run '
        'reported is "\n                f"founded; the evidence is {provenance_out}."',
    ),
    Mutation(
        "the exit-3 help row claims the run read nothing",
        "persona_review/errors.py",
        r'            "attempted local tool calls and none succeeded \(stderr gives the '
        r'counts\),",\n            "so its \{answer\} attest to nothing and the artifacts are '
        r'kept as evidence",',
        '            "attempted local tool calls and none succeeded: it read nothing, so its",\n'
        '            "{answer} attest to nothing, and the artifacts are kept as evidence",',
    ),
    Mutation(
        "the exit-3 refusal quotes nothing a codex call printed",
        "persona_review/validate.py",
        r'                failure = _first_line\(item\.get\("aggregated_output"\)\)',
        '                failure = ""',
    ),
    Mutation(
        "the exit-3 refusal quotes the last codex failure, not the first",
        "persona_review/validate.py",
        r"            if not succeeded and failure is None:",
        "            if not succeeded:",
    ),
    Mutation(
        "the exit-3 refusal quotes a failed call's output uncut",
        "persona_review/validate.py",
        r"    return line if len\(line\) <= FAILURE_LINE_CHARS else "
        r'line\[:FAILURE_LINE_CHARS\] \+ "\.\.\."',
        "    return line",
    ),
    Mutation(
        # The sidecar is what the reader refuses on, and all it could say without this is
        # "no local tool calls" about a run that made five.
        "provenance stops recording local attempts",
        "persona_review/validate.py",
        r'        "local_tool_attempts": stats\.local_tool_attempts,\n',
        "",
    ),
    Mutation(
        "web_search is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "web_search",\n    }\n)',
    ),
    Mutation(
        # An MCP server may be remote; a run whose only calls went to one has not been shown
        # to have read the tree, and counting it local passes it silently.
        "mcp_tool_call is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "mcp_tool_call",\n    }\n)',
    ),
    Mutation(
        "function_call is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "function_call",\n    }\n)',
    ),
    Mutation(
        "custom_tool_call is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "custom_tool_call",\n    }\n)',
    ),
    Mutation(
        # A write changes the tree without showing it was read; a run that only wrote
        # attempted no read and is the model's doing.
        "a codex file change is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "file_change",\n    }\n)',
    ),
    Mutation(
        "a codex patch is counted as a local tool call",
        "persona_review/validate.py",
        r'        "local_shell_call",\n    \}\n\)',
        '        "local_shell_call",\n        "patch_apply",\n    }\n)',
    ),
    Mutation(
        # The id-less arm carries the local tally too; without it an id-less local call
        # counts as a call and not as a local attempt, so its failure reads as exit 6.
        "an id-less codex call is never counted as a local attempt",
        "persona_review/validate.py",
        r"                calls \+= 1\n                attempts \+= is_local",
        "                calls += 1",
    ),
    Mutation(
        # Every grok call is local because the argv disables grok's web tools. Reporting
        # none as local would refuse every grok run, which is the refusal made meaningless.
        "grok calls that worked are not counted as local",
        "persona_review/validate.py",
        r"and all\(outcomes\):\n            local \+= 1\n        elif tools & ",
        "and all(outcomes):\n            pass\n        elif tools & ",
    ),
    Mutation(
        "grok calls are not counted as local attempts",
        "persona_review/validate.py",
        r"                    attempts \+= 1\n",
        "",
    ),
    Mutation(
        # Counting every content block rather than the tool_use ones counts thinking and
        # text as evidence of work, which is exactly what the dud run produced.
        "any content block counts as a tool call",
        "persona_review/validate.py",
        r'                if block\.get\("type"\) == GROK_TOOL_BLOCK:',
        "                if True:",
    ),
    Mutation(
        "a grok result reporting an error counts",
        "persona_review/validate.py",
        r'    if block\.get\("is_error"\) is not False:\n        return False',
        "    if False:\n        return False",
    ),
    Mutation(
        # grok returns a command that exited 2 with `is_error` false.
        "a grok command counts whatever its exit code",
        "persona_review/validate.py",
        r'    return "exit_code" not in report or _whole_number\(report\["exit_code"\]\) == 0',
        "    return True",
    ),
    Mutation(
        # A command moved to the background reports "running" before anything came back.
        "a grok report's status is not read",
        "persona_review/validate.py",
        r'    if report\.get\("status", GROK_COMPLETED\) != GROK_COMPLETED:',
        "    if False:",
    ),
    Mutation(
        # The denylist it replaced: "failed" with no exit code beside it counted.
        "the grok status allowlist is a denylist of running again",
        "persona_review/validate.py",
        r'    if report\.get\("status", GROK_COMPLETED\) != GROK_COMPLETED:',
        '    if report.get("status") == "running":',
    ),
    Mutation(
        # Content that is not a JSON object reports nothing, and an empty list of reports
        # passed every rule on it.
        "grok content that is not a JSON object counts",
        "persona_review/validate.py",
        r"    if not reports:\n        return False",
        "    if not reports:\n        return True",
    ),
    Mutation(
        "a batch poll's command that exited 0 counts whatever its status",
        "persona_review/validate.py",
        r"        and _grok_report_ok\(child\)\n",
        "",
    ),
    Mutation(
        "a batch poll's command counts without an exit code",
        "persona_review/validate.py",
        r'        and _whole_number\(child\.get\("exit_code"\)\) == 0\n',
        "",
    ),
    Mutation(
        # A background command's own status and exit code arrive one level down.
        "a background command's own report is not read",
        "persona_review/validate.py",
        r"    return \[content, nested\] if isinstance\(nested, dict\) else \[\]",
        "    return [content]",
    ),
    Mutation(
        # Dropped, it leaves the outer object, which carries no status or exit code.
        "a background command's report that is not an object is passed over",
        "persona_review/validate.py",
        r"    return \[content, nested\] if isinstance\(nested, dict\) else \[\]",
        "    return [content, nested] if isinstance(nested, dict) else [content]",
    ),
    Mutation(
        # The outer object of a batch poll carries no status or exit code, so reading only
        # it counted a poll of commands that all failed as a successful read.
        "a grok batch poll is judged by its outer object alone",
        "persona_review/validate.py",
        r"    return all\(_grok_batch_ok\(batch\) for batch in batches\)",
        "    return True",
    ),
    Mutation(
        # A child that exited 0 outvoted the poll's own failed status, or a failed sibling.
        "a grok batch poll skips the rule every other report passes",
        "persona_review/validate.py",
        r"    if not all\(_grok_report_ok\(report\) for report in reports\):",
        "    if GROK_BATCH_REPORT not in reports[0] and not all(\n"
        "        _grok_report_ok(report) for report in reports\n"
        "    ):",
    ),
    Mutation(
        "a grok batch poll inside a background command's report skips the batch rule",
        "persona_review/validate.py",
        r"for report in reports if GROK_BATCH_REPORT in report\]",
        "for report in reports[:1] if GROK_BATCH_REPORT in report]",
    ),
    Mutation(
        # `is_error` false beside a report saying it is an error.
        "a grok report's error key is not read",
        "persona_review/validate.py",
        r"    if GROK_ERROR_KEY in report or ",
        "    if ",
    ),
    Mutation(
        # A renamed exit-code field passed, where a renamed status was already refused.
        "a grok command result counts without an exit code",
        "persona_review/validate.py",
        r'    if command and not batches and all\(_whole_number\(r\.get\("exit_code"\)\) != 0 '
        r"for r in reports\):",
        "    if False:",
    ),
    Mutation(
        "a grok result is never judged as a command's",
        "persona_review/validate.py",
        r"block, bool\(GROK_COMMAND_TOOLS\.intersection\(called\[ident\]\)\)",
        "block, False",
    ),
    Mutation(
        "a grok report of the error type is not read",
        "persona_review/validate.py",
        r' or report\.get\("type"\) == GROK_ERROR_TYPE:',
        ":",
    ),
    Mutation(
        "a grok result for a call this run never made counts",
        "persona_review/validate.py",
        r"                if ident not in called:\n                    continue\n",
        "",
    ),
    Mutation(
        "a grok call answered twice succeeds twice",
        "persona_review/validate.py",
        r"and all\(outcomes\):\n            local \+= 1\n        elif tools & ",
        "and all(outcomes):\n            local += len(outcomes)\n        elif tools & ",
    ),
    Mutation(
        # A todo reusing a command's id lent the command the todo's result.
        "a grok id two calls share pairs anyway",
        "persona_review/validate.py",
        r"        if len\(tools\) == 1 and tools <= GROK_INSPECTING_TOOLS and ",
        "        if tools & GROK_INSPECTING_TOOLS and ",
    ),
    Mutation(
        "a grok result answering a bookkeeping call counts",
        "persona_review/validate.py",
        r"        if len\(tools\) == 1 and tools <= GROK_INSPECTING_TOOLS and ",
        "        if len(tools) == 1 and ",
    ),
    Mutation(
        # An echoed `tool_use` names one tool twice; judged as two calls, a real read of the
        # tree is refused.
        "a grok id one tool is named under twice is judged as two calls",
        "persona_review/validate.py",
        r"        if len\(tools\) == 1 and tools <= ",
        "        if len(called[ident]) == 1 and tools <= ",
    ),
    Mutation(
        "a grok id answered both ways counts",
        "persona_review/validate.py",
        r"<= GROK_INSPECTING_TOOLS and all\(outcomes\):",
        "<= GROK_INSPECTING_TOOLS and any(outcomes):",
    ),
    Mutation(
        "the exit-3 refusal quotes nothing a grok call printed",
        "persona_review/validate.py",
        r"                    failure = _first_line\(_grok_output\(block\)\)",
        '                    failure = ""',
    ),
    Mutation(
        "the exit-3 refusal quotes a failed grok bookkeeping call",
        "persona_review/validate.py",
        r"                if any\(tool in GROK_INSPECTING_TOOLS for tool in called\[ident\]\):",
        "                if True:",
    ),
    Mutation(
        "the exit-3 refusal quotes the last grok failure, not the first",
        "persona_review/validate.py",
        r"                if succeeded or failure is not None:",
        "                if succeeded:",
    ),
    Mutation(
        # A run whose only success came under an ambiguous id then reads "none of them
        # finished", about a call that finished and reported success.
        "the exit-3 refusal is silent on a grok success an ambiguous id set aside",
        "persona_review/validate.py",
        r"        elif tools & GROK_INSPECTING_TOOLS and any\(outcomes\) and ambiguous is None:",
        "        elif False:",
    ),
    Mutation(
        # A todo's success is not a local call's, so its id is no local call's either.
        "a grok bookkeeping call's success is named as an ambiguous id",
        "persona_review/validate.py",
        r"        elif tools & GROK_INSPECTING_TOOLS and any\(outcomes\)",
        "        elif any(outcomes)",
    ),
    Mutation(
        "the exit-3 refusal is silent on a codex success an ambiguous id set aside",
        "persona_review/validate.py",
        r"        elif any\(outcomes\) and ambiguous is None:",
        "        elif False:",
    ),
    Mutation(
        # Every command failing then reads as a success set aside under the first id.
        "a codex id with no success is named as an ambiguous id",
        "persona_review/validate.py",
        r"        elif any\(outcomes\) and ambiguous is None:",
        "        elif ambiguous is None:",
    ),
    Mutation(
        "the exit-3 refusal does not name the ambiguous id it was given",
        "persona_review/validate.py",
        r"    if stats\.ambiguous_id is None:",
        "    if True:",
    ),
    Mutation(
        # `exit_code` 0 beside a status that says the command did not complete.
        "a codex command that exited 0 counts whatever its status",
        "persona_review/validate.py",
        r'    if item\.get\("status", CODEX_COMPLETED\) != CODEX_COMPLETED:',
        "    if False:",
    ),
    Mutation(
        # A renamed status refuses every run, and the refusal would not say which status.
        "the exit-3 refusal does not name the status a grok call reported",
        "persona_review/validate.py",
        r"                    failure_status = _grok_status\(block\)",
        "                    failure_status = None",
    ),
    Mutation(
        "the exit-3 refusal does not name the status a codex call reported",
        "persona_review/validate.py",
        r"                failure_status = _refused_status\(item, CODEX_COMPLETED\)",
        "                failure_status = None",
    ),
    Mutation(
        # A background command's own status is in its nested report, where drift would land.
        "the exit-3 refusal names only a grok result's outer status",
        "persona_review/validate.py",
        r"    for report in _grok_reports\(block\):\n        status = _refused_status",
        "    for report in _grok_reports(block)[:1]:\n        status = _refused_status",
    ),
    Mutation(
        "the exit-3 refusal names an allowed status as refused",
        "persona_review/validate.py",
        r'    if report\.get\("status", allowed\) == allowed:\n        return None',
        '    if "status" not in report:\n        return None',
    ),
    Mutation(
        # The rule refuses a null status, which is not a missing one, so the refusal names it.
        "the exit-3 refusal takes a null status for a missing one",
        "persona_review/validate.py",
        r'    if report\.get\("status", allowed\) == allowed:\n        return None',
        '    if report.get("status") in (None, allowed):\n        return None',
    ),
    Mutation(
        "the exit-3 refusal names the last ambiguous grok id, not the first",
        "persona_review/validate.py",
        r"GROK_INSPECTING_TOOLS and any\(outcomes\) and ambiguous is None:",
        "GROK_INSPECTING_TOOLS and any(outcomes):",
    ),
    Mutation(
        "the exit-3 refusal names the last ambiguous codex id, not the first",
        "persona_review/validate.py",
        r"        elif any\(outcomes\) and ambiguous is None:",
        "        elif any(outcomes):",
    ),
    Mutation(
        "the exit-3 refusal drops the status it was given",
        "persona_review/validate.py",
        r"        if stats\.first_status is not None:",
        "        if False:",
    ),
    Mutation(
        # For a file read the serialized report is the file, which says nothing of why.
        "the exit-3 refusal quotes the report a refused grok status came in",
        "persona_review/validate.py",
        r'    if _grok_status\(block\) is not None:\n        return ""',
        '    if False:\n        return ""',
    ),
    Mutation(
        # `agent_message` and `reasoning` are items too. Taking every item as a tool call
        # certifies a codex run that only ever thought and answered.
        "every codex item counts as a tool call, not just the tool ones",
        "persona_review/validate.py",
        r"            if item_kind not in CODEX_TOOL_ITEMS:",
        "            if False:",
    ),
    Mutation(
        # codex emits `item.started` and `item.completed` for the same call, so counting
        # events rather than items doubles every total — a difference that only matters when
        # the real answer is small, which is the case this whole guard is about.
        "codex tool calls are counted twice, once per event",
        "persona_review/validate.py",
        r"                if \(ident, item_kind\) not in seen:",
        "                if True:",
    ),
    Mutation(
        # The other half of that rule, and the one that used to fail OPEN: an item with no
        # usable id fell past the dedupe entirely and was counted once per event.
        "an id-less codex item is counted on both of its events",
        "persona_review/validate.py",
        r'            elif kind == "item\.completed":',
        "            else:",
    ),
    Mutation(
        # Without this the wrapper reports "the model never opened the diff" on every run
        # after a provider-CLI rename — a falsehood about the one component that was working.
        "a renamed codex vocabulary is blamed on the model instead of the wrapper",
        "persona_review/validate.py",
        r"    if attempts == 0 and unknown:\n        # THE MISDIAGNOSIS",
        "    if False:\n        # THE MISDIAGNOSIS",
    ),
    Mutation(
        # Recovering by the tool list alone silences the drift check for a renamed
        # tree-reading kind, and every run then exits 6: the outage the check exists to stop.
        "the drift recovery stops naming the local-kind list",
        "persona_review/validate.py",
        r'            "A kind that reads the working tree also goes in "\n'
        r'            "validate\.CODEX_LOCAL_TOOL_ITEMS: added only to the first, it silences this '
        r'error "\n'
        r'            "and every run then exits 6\."\n',
        "",
    ),
    Mutation(
        # The refusal reads the local counts, so a web search beside a renamed local kind
        # has to be reported as drift rather than as a model that never opened the diff.
        "a web search hides a renamed codex vocabulary from the drift check",
        "persona_review/validate.py",
        r"    if attempts == 0 and unknown:\n        # THE MISDIAGNOSIS",
        "    if calls == 0 and unknown:\n        # THE MISDIAGNOSIS",
    ),
    Mutation(
        # Recognized commands that all failed are not a renamed vocabulary, and saying so
        # sends someone to add kinds to a list that already has them.
        "failed commands beside an unrecognized kind are reported as drift",
        "persona_review/validate.py",
        r"    if attempts == 0 and unknown:\n        # THE MISDIAGNOSIS",
        "    if local == 0 and unknown:\n        # THE MISDIAGNOSIS",
    ),
    Mutation(
        # The poster-stopgap bypass: a todo, which returns no error and no exit code, beside
        # commands that all failed read as one successful inspection.
        "a grok bookkeeping call counts as inspection",
        "persona_review/validate.py",
        r"                    if tool not in GROK_INSPECTING_TOOLS:",
        "                    if False:",
    ),
    Mutation(
        # The control side: known bookkeeping names reported as drift would make every
        # run of nothing but a todo exit 3, and exit 6 dead for grok.
        "grok tools skipped on purpose are reported as drift",
        "persona_review/validate.py",
        r"                        if tool not in GROK_QUIET_TOOLS:",
        "                        if True:",
    ),
    Mutation(
        # A renamed inspecting tool would otherwise make every grok run exit 6, blaming the
        # model for the wrapper's stale list.
        "a renamed grok tool is blamed on the model instead of the wrapper",
        "persona_review/validate.py",
        r"    if attempts == 0 and unknown:\n        # The codex drift check's reason",
        "    if False:\n        # The codex drift check's reason",
    ),
    Mutation(
        "an unfamiliar grok tool beside an inspecting call is reported as drift",
        "persona_review/validate.py",
        r"    if attempts == 0 and unknown:\n        # The codex drift check's reason",
        "    if unknown:\n        # The codex drift check's reason",
    ),
    Mutation(
        # The control side of the same guard: if the kinds we skip on purpose counted as
        # unrecognized, every genuine dud would report drift and exit 6 would be dead code.
        "kinds this wrapper skips on purpose are reported as drift",
        "persona_review/validate.py",
        r"                if item_kind not in CODEX_QUIET_ITEMS:",
        "                if True:",
    ),
    Mutation(
        "an empty codex stream reads as a model that did nothing",
        "persona_review/validate.py",
        r"    if total == 0:",
        "    if False:",
    ),
    Mutation(
        # grok's answer arrives inside its event stream, so the gate counts from the text it
        # has already read. Reverting this reads the same ~1.4 MB a second time; the unit
        # test proves it by making the file source unusable.
        "the gate opens grok's stream a second time to count it",
        "persona_review/validate.py",
        r"        if evidence\.events_file == answer_file",
        "        if False",
    ),
    Mutation(
        # The reader's half of the refusal. Without it the package launders its own verdict:
        # the artifact exit 6 kept as EVIDENCE comes back as an ordinary listing at exit 0.
        "a refused artifact is rendered anyway by the retrieval command",
        "persona_review/findings.py",
        r"    vacuous = validate\.refused_run\(Path\(path\)\)",
        "    vacuous = None",
    ),
    Mutation(
        # Only a POSITIVE reading of zero refuses. Reverting this refuses every artifact that
        # has a sidecar at all, which is every artifact this package writes.
        "the reader refuses on any provenance rather than on a counted zero",
        "persona_review/validate.py",
        r"    if calls != 0 and local != 0:",
        "    if False:",
    ),
    Mutation(
        # A sidecar recording zero calls in all was refused before `local_tool_calls`
        # existed; a local count beside it, well-formed or not, must not render it now.
        "a zero total no longer refuses when a local count is recorded",
        "persona_review/validate.py",
        r"    if calls != 0 and local != 0:",
        "    if local != 0:",
    ),
    Mutation(
        # The artifact exit 6 kept from a run that only searched the web records calls, so
        # reading the total renders it at exit 0 — the laundering the reader exists to stop.
        "the reader refuses on the total count instead of the local one",
        "persona_review/validate.py",
        r'    local = _whole_number\(stats\.get\("local_tool_calls"\)\) '
        r'if "local_tool_calls" in stats else calls',
        "    local = calls",
    ),
    Mutation(
        # A sidecar from before the field existed must still be refused on the rule it was
        # written under; treating the absent field as a zero refuses every one of them.
        "a sidecar without local_tool_calls is read as recording zero",
        "persona_review/validate.py",
        r'    local = _whole_number\(stats\.get\("local_tool_calls"\)\) '
        r'if "local_tool_calls" in stats else calls',
        '    local = _whole_number(stats.get("local_tool_calls")) '
        'if "local_tool_calls" in stats else 0',
    ),
    Mutation(
        # The reader's banner would then tell the c156 run's refusal as exit 6.
        "the reader drops the recorded local attempts",
        "persona_review/validate.py",
        r"        local_tool_attempts=attempts if attempts is not None and attempts >= 0 "
        r"else None,",
        "        local_tool_attempts=None,",
    ),
    Mutation(
        # A 0.3.4 sidecar's zero meant nothing local was attempted; reading its total as the
        # attempts retells that refusal as a run that tried and failed.
        "a sidecar without local_tool_attempts is read as having attempted its total",
        "persona_review/validate.py",
        r'    attempts = _whole_number\(stats\.get\("local_tool_attempts"\)\)',
        '    attempts = _whole_number(stats.get("local_tool_attempts", calls))',
    ),
    Mutation(
        "a negative attempts count is read as a count",
        "persona_review/validate.py",
        r"attempts if attempts is not None and attempts >= 0 else None",
        "attempts",
    ),
    Mutation(
        "the reader's banner tells a run whose calls all failed as exit 6",
        "persona_review/findings.py",
        r"    if stats\.local_tool_attempts:",
        "    if False:",
    ),
    Mutation(
        "the reader's exit-3 banner claims nothing of the repository was read",
        "persona_review/findings.py",
        r'        why = "no successful local call stands behind it"',
        '        why = "nothing of the repository was read"',
    ),
    Mutation(
        "a zero local count beside a malformed total is read as a refusal",
        "persona_review/validate.py",
        r"    if calls is None or calls < 0:\n        return None\n    local =",
        "    if False:\n        return None\n    local =",
    ),
    Mutation(
        "a negative total is read as a count",
        "persona_review/validate.py",
        r"    if calls is None or calls < 0:\n        return None\n    local =",
        "    if calls is None:\n        return None\n    local =",
    ),
    Mutation(
        # `[]` is valid JSON with no fields: every reader of the sidecar raises on it, and
        # both run before any output mode, `--anchors` included.
        "a sidecar that is not an object is returned as the record",
        "persona_review/validate.py",
        r"    return record if isinstance\(record, dict\) else None",
        "    return record",
    ),
    Mutation(
        "persona name may be a path again",
        "persona_review/assets.py",
        r'    if not persona or persona != Path\(persona\)\.name or persona\.startswith\("\."\):',
        "    if False:",
    ),
    Mutation(
        "version ties fall back to filesystem order",
        "persona_review/assets.py",
        r"    return \(numeric, pure, name\)",
        '    return (numeric, 0, "")',
    ),
    Mutation(
        "a digit-like non-integer version crashes again",
        "persona_review/assets.py",
        r"    return int\(part\) if part\.isascii\(\) and part\.isdigit\(\) else 0",
        "    return int(part) if part.isdigit() else 0",
    ),
    Mutation(
        # The batch is another model's text and may name the template's own slots. Reverting
        # this re-scans it, so a placeholder inside the batch is rewritten by a later
        # substitution and the validator judges a document the caller never assembled.
        "a placeholder inside the batch is rewritten by a later substitution",
        "persona_review/assets.py",
        r"    body = _PLACEHOLDER\.sub\(lambda m: "
        r"values\[m\.group\(1\)\], validator_body\(assets\)\)",
        '    body = validator_body(assets).replace("{findings_json}", values["findings_json"])'
        '.replace("{diff}", values["diff"])'
        '.replace("{scope_mode_and_remote_refs}", values["scope_mode_and_remote_refs"])',
    ),
    Mutation(
        "the rubric never reaches the prompt",
        "persona_review/assets.py",
        r"    parts\.append\(rubric\(assets\)\)",
        '    parts.append("")',
    ),
    Mutation(
        "the adversarial prompt names no properties to attack",
        "persona_review/assets.py",
        r"    return before \+ ATTACK_PROPERTIES \+ after",
        "    return before + sentence + after",
    ),
    Mutation(
        "a reworded adversarial brief is sent without the properties",
        "persona_review/assets.py",
        r'        return f"\{text\}\\n\\n\{ATTACK_PROPERTIES\}"',
        "        return text",
    ),
    Mutation(
        "the adversarial prompt asks for a green-while-red attack again",
        "persona_review/assets.py",
        r'"full green-while-red check"\)',
        '"full green-while-red attack")',
    ),
    Mutation(
        "every persona gets the adversarial properties",
        "persona_review/assets.py",
        r'    if persona == "adversarial-reviewer":',
        "    if True:",
    ),
    Mutation(
        "tier 2 collapses into tier 1",
        "persona_review/findings.py",
        r"def render_detail\(n: int, finding: Finding\) -> str:"
        r"\n    lines = \[render_row\(n, finding\)\]",
        "def render_detail(n: int, finding: Finding) -> str:\n"
        "    return render_row(n, finding)\n    lines = [render_row(n, finding)]",
    ),
    Mutation(
        "tier 1 drops the quoted motivating line",
        "persona_review/findings.py",
        r'    return f"\{head\}\\n    \{_text\(evidence\)\}" if evidence else head',
        "    return head",
    ),
    Mutation(
        "severity ordering removed from the listing",
        "persona_review/findings.py",
        r"    return sorted\(rows, key=key\)",
        "    return rows",
    ),
    Mutation(
        # Retargeted when `load` learned the verdicts shape: ONE refusal line now decides
        # whether a file is an artifact at all, and this is that line.
        "any JSON file accepted as a findings artifact",
        "persona_review/findings.py",
        r"    if not kinds:",
        "    if False:",
    ),
    Mutation(
        # A file with both keys is two half-written artifacts. Rendering it as findings
        # reports a complete result for the half the caller did not ask about.
        "an artifact carrying both shapes is rendered as one of them",
        "persona_review/findings.py",
        r"    if len\(kinds\) > 1:",
        "    if False:",
    ),
    Mutation(
        # --return is the merge helper's shape, and the helper reads findings. A verdict
        # projected into it arrives with no title, file or line -- which makes the helper
        # drop the whole return, taking a real reviewer's pass down with it.
        "--return is projected off a verdicts artifact instead of refused",
        "persona_review/findings.py",
        r"    if as_return:\n        return _usage_error\(",
        "    if False:\n        return _usage_error(",
    ),
    Mutation(
        "--show off by one",
        "persona_review/findings.py",
        r"            if n == show:",
        "            if n == show + 1:",
    ),
    Mutation(
        # The mode exists so a caller relaying every finding pays for one fence. Reverting
        # it to the per-finding path makes `all` an unknown finding number.
        "--show all is read as a finding number",
        "persona_review/findings.py",
        r"    if show == SHOW_ALL:\n        if not rows:",
        "    if False:\n        if not rows:",
    ),
    Mutation(
        # One fence per finding costs two lines each and hands the consumer N nonces to
        # track, which is the per-finding cost the mode was added to remove.
        "--show all fences each finding separately",
        "persona_review/findings.py",
        r"        print\(fence\(separator\.join\(render_detail\(n, finding\) "
        r"for n, finding in rows\)\)\)",
        "        print(separator.join(fence(render_detail(n, finding)) for n, finding in rows))",
    ),
    Mutation(
        # Every tier-2 render already holds blank lines, so without the separator line a
        # reader cannot tell where one finding's fix ends and the next finding begins.
        "--show all runs the findings together without the separator line",
        "persona_review/findings.py",
        r'        separator = f"\\n\{SHOW_ALL_SEPARATOR\}\\n"',
        r'        separator = "\\n"',
    ),
    Mutation(
        # `#` order is what lines the entries up with the numbers the caller already holds.
        "--show all renders in display order instead of # order",
        "persona_review/findings.py",
        r"render_detail\(n, finding\) for n, finding in rows\)",
        "render_detail(n, finding) for n, finding in ordered(rows))",
    ),
    Mutation(
        # An empty fence at exit 0 reads as "rendered, and here it is" where `--all` says
        # plainly that there is nothing.
        "--show all on an empty artifact prints an empty fence",
        "persona_review/findings.py",
        r'        if not rows:\n            print\("no findings"\)',
        '        if False:\n            print("no findings")',
    ),
    Mutation(
        "--show all on a verdicts artifact is read as a verdict number",
        "persona_review/findings.py",
        r"    if isinstance\(show, int\):",
        "    if show is not None:",
    ),
    Mutation(
        # The whole reason --return exists: the merge helper demotes a 75/100 finding with no
        # `first_evidence` to 50, where its confidence gate suppresses it, so a lens that
        # filled only the evidence array reads as having found nothing.
        "a lens that filled only evidence[0] is projected as having quoted nothing",
        "persona_review/findings.py",
        r"    return _quote\(items\[0\]\) if isinstance\(items, list\) and items else None",
        "    return None",
    ),
    Mutation(
        # The helper drops a malformed return WITH every finding in it and says nothing, so
        # emitting one turns a whole reviewer's pass into silence downstream.
        "a return the merge helper would drop whole is emitted anyway",
        "persona_review/findings.py",
        r"    if not isinstance\(reviewer, str\) or not reviewer\.strip\(\):",
        "    if False:",
    ),
    Mutation(
        # Verification that cannot fail is worse than none: it certifies quotes it never
        # checked, and the merge then treats a fabricated line as founded evidence.
        "--verify-quotes keeps a quote the reviewed tree does not carry",
        "persona_review/findings.py",
        r'    if quoted not in _normalized\("\\n"\.join\(window\)\):',
        "    if False:",
    ),
    Mutation(
        # A quote is model-written text, so the path inside it is an input and not a
        # destination. Reverting this lets `/etc/passwd:1 -- root:x:0:0` make the reader
        # confirm a line in a file the caller never pointed it at.
        #
        # On the RESOLVED path, and the kill cases say why: the string check this replaced
        # refused `..` and absolute paths — the only two vectors the old kill cases used — and
        # admitted a symlink inside the tree pointing out of it, so this very entry passed
        # with the escape wide open.
        "a quote can steer the verifier at a file outside the reviewed tree",
        "persona_review/findings.py",
        r"                if not target\.is_relative_to\(repo\):",
        "                if False:",
    ),
    Mutation(
        # `_resolve`'s contract is that an unresolvable citation is dropped, never fatal. The
        # line number is model-written text, and CPython refuses to int() 5000 digits; the
        # narrow except let that leave as a traceback and exit 1, which already means "not a
        # findings artifact".
        "a citation the reader cannot parse crashes instead of dropping",
        "persona_review/findings.py",
        r"            except \(OSError, ValueError\):",
        "            except OSError:",
    ),
    Mutation(
        # The backticked span is read only when the remainder IS one. Searching for it
        # anywhere chose the branch by the presence of a token: a parenthesized aside was
        # checked instead of the quote, certifying prose and dropping verbatim lines.
        "a backtick anywhere in the quote redirects the check at a fragment",
        "persona_review/findings.py",
        r"    span = _BACKTICKED\.fullmatch\(rest\)",
        "    span = _BACKTICKED.search(rest)",
    ),
    Mutation(
        # The evidence contract asks for the motivating LINE(S). A quote spanning the two
        # lines the finding turns on, tested against one line, can never match — and the
        # helper then demotes the finding to 50, where its gate suppresses it.
        "a multi-line quote is tested against a single line again",
        "persona_review/findings.py",
        r'    span = compared\.count\("\\n"\) \+ 1',
        "    span = 1",
    ),
    Mutation(
        # Without the floor, `account` and `r` both "verify" against `return bill(account)`,
        # and a surviving first_evidence is what unlocks cross-model promotion.
        "the substring test loses its specificity floor",
        "persona_review/findings.py",
        r"^_QUOTE_FLOOR = 12$",
        "_QUOTE_FLOOR = 0",
    ),
    Mutation(
        # Markdown decoration and a `:col` suffix are shapes lenses write every day. Without
        # them in the match, the path carried `**` or a backtick, nothing resolved, and a true
        # quote was dropped with a reason indistinguishable from a fabricated citation.
        "a decorated citation is unparseable again",
        "persona_review/findings.py",
        r"^_REFERENCE = re\.compile\(.*$",
        r"""_REFERENCE = re.compile(r"([^\\s`'\\"]+?):(\\d+)\\b")""",
    ),
    Mutation(
        # Committing to the first citation that resolves drops a quote the tree does carry
        # when a lens annotates it with a second one.
        "only the first resolving citation may corroborate a quote",
        "persona_review/findings.py",
        r"    for cite in cited:",
        "    for cite in cited[:1]:",
    ),
    Mutation(
        # A surviving first_evidence is what makes the finding's LOCATION trustworthy, and
        # every tree holds some real twelve-character line elsewhere. Without the own-file
        # rule a quote of any README line founds a finding reported in another file.
        "a citation of any file may found a finding reported in another one",
        "persona_review/findings.py",
        r"    if not isinstance\(own, str\):\n        return True",
        "    if True:\n        return True",
    ),
    Mutation(
        # A citation of the finding's own file by an in-tree absolute path or through `..`
        # names some other location when the two are compared lexically, so a quote verbatim
        # from the file the finding is reported at is dropped as founding somewhere else.
        "a citation founds a finding only when it spells the path the same way",
        "persona_review/findings.py",
        r"        return \(repo / ref\.path\)\.resolve\(strict=True\) == "
        r"\(repo / own\)\.resolve\(strict=True\)",
        "        return PurePosixPath(ref.path) == PurePosixPath(own)",
    ),
    Mutation(
        # `__init__.py` names one file per package and the bare one at the repository root
        # resolves first, so the citation is checked against a file the finding is not at
        # and a quote verbatim from the finding's own file is dropped.
        "a basename citation is resolved against the root before the finding's own file",
        "persona_review/findings.py",
        r"            candidates = \[own, cited\]",
        "            candidates = [cited, own]",
    ),
    Mutation(
        # Each snippet of a multi-citation quote is a claim about its own line. Compared as
        # one remainder, every snippet carries the others' text too, so a quote whose
        # snippets are all true on their lines is dropped.
        "a quote citing several locations is compared as one claim again",
        "persona_review/findings.py",
        r"    if len\(cited\) < 2:\n        return None",
        "    if True:\n        return None",
    ),
    Mutation(
        # The whole quote is one claim about the location it cites. Read as segments first,
        # a quoted source line that is itself citation-shaped -- a fixture, a log line -- is
        # split, and the finding's own citation is left a fragment under the floor.
        "a quote is split on its citations before being read whole",
        "persona_review/findings.py",
        r"        if ref is None or not _founds\(ref, own, repo\):",
        "        if True:",
    ),
    Mutation(
        # Segmenting on the citations that resolved skips the one that resolved to nothing,
        # so a fabricated location prefixed to true snippets is never checked at all.
        "a citation that resolves to nothing is left out of the segments",
        "persona_review/findings.py",
        r"    segments = _segments\(quote, cited\)",
        "    segments = _segments(quote, [c for c in cited if c.ref is not None])",
    ),
    Mutation(
        # What makes a quote segmented: each citation owning a snippet long enough to check,
        # and nothing outside them. Without it `a.py:1 and b.py:2 -- code` is segmented on
        # the connector `and`, which decides the quote on text that answers for nothing.
        "a connector between two citations counts as a snippet of its own",
        "persona_review/findings.py",
        r"    if _segment\(outside\) or "
        r"any\(len\(_normalized\(t\)\) < _QUOTE_FLOOR for _, t in segments\):\n        return None",
        "    if False:\n        return None",
    ),
    Mutation(
        # A location cited twice is one claim about it. Removing only the citation being
        # checked leaves its twin in the remainder, where the line does not carry it.
        "a doubled citation is two claims, so each leaves the other in the remainder",
        "persona_review/findings.py",
        r"    same = \[c for c in cited if c\.path == target\.path and c\.line == target\.line\]",
        "    same = [target]",
    ),
    Mutation(
        # A backticked path closes before the colon in a shape lenses write, and without the
        # optional backtick the whole citation resolves to nothing.
        "a backtick between the path and the line number is unparseable again",
        "persona_review/findings.py",
        r"^_REFERENCE = re\.compile\(.*`\?:.*$",
        r'''_REFERENCE = re.compile(r"""[(\\[*<`]*([^\\s`'"(\\[*<]+?):'''
        r'''(\\d+)(?::\\d+)?\\b[*)\\]>`]*""")''',
    ),
    Mutation(
        # Half the citations lenses write are ranges. Read as `path:first`, the rest of the
        # range stays in the compared text and every range-cited true quote is dropped.
        "a line range ends the citation at its first number again",
        "persona_review/findings.py",
        r"^(_REFERENCE = re\.compile\(.*)\(\?:\[-–—\]\\d\+\)\?",
        r"\1",
    ),
    # The citation scanner and the frozen claim and keys. A moved claim or key orphans every
    # comment a poster already wrote, so each rule of the grammar is reverted here and a
    # golden vector must die.
    Mutation(
        # `_REFERENCE` first reads `app/[id]/page.tsx:12` from offset 4 as `id]/page.tsx`,
        # and the claim keeps the line number the key exists to leave out.
        "the generic citation pattern is read before the finding's own path",
        "persona_review/findings.py",
        r"    patterns\.append\(\(_REFERENCE, False\)\)",
        "    patterns.insert(0, (_REFERENCE, False))",
    ),
    Mutation(
        # Two readings of one citation cut the quote in two different places.
        "a citation overlapping the finding's own path is kept beside it",
        "persona_review/findings.py",
        r"            if any\(start < c\.end and c\.start < end for c in found\):",
        "            if False:",
    ),
    Mutation(
        # In pattern order the finding's own path comes first wherever it stands, and a line
        # opening with another file's citation keeps it.
        "citations come back in pattern order, not text order",
        "persona_review/findings.py",
        r"    return sorted\(found, key=lambda c: c\.start\)",
        "    return found",
    ),
    Mutation(
        # `lib/a.py:5` would read as a citation of `a.py`, the basename a finding at
        # `src/a.py` tries, and a quote of another file would be claimed as this one's.
        "the finding's own path is read inside a longer path",
        "persona_review/findings.py",
        r"\(\?<!\[\^\\s\(\\\[\*<`\]\)",
        "",
    ),
    Mutation(
        # An empty name compiles to a pattern matching every `:N` after whitespace.
        "an empty own path is read as a citation",
        "persona_review/findings.py",
        r"    patterns = \[\(_literal\(name\), True\) "
        r"for name in dict\.fromkeys\(names\) if name\]",
        "    patterns = [(_literal(name), True) for name in dict.fromkeys(names)]",
    ),
    Mutation(
        "the finding's basename is not read as its own path",
        "persona_review/findings.py",
        r'    names = \[\*paths, \*\(path\.rsplit\("/", 1\)\[-1\] for path in paths\)\]',
        "    names = list(paths)",
    ),
    Mutation(
        # `./app/[id]/page.tsx` as the finding's `file` is the file `app/[id]/page.tsx`
        # cites, and `_REFERENCE` cannot read that citation for it.
        "the finding's own path is read only as its file spells it",
        "persona_review/findings.py",
        r"    paths = \(own, norm_path\(own\)\) if own is not None else \(\)",
        "    paths = (own,) if own is not None else ()",
    ),
    Mutation(
        "a `./` before the finding's own path in a quote is not part of its citation",
        "persona_review/findings.py",
        r"\(\?:\\\./\)\?",
        "",
    ),
    Mutation(
        # The own path's literal has to wear what `_REFERENCE` does, or `(a.py:12)` leaves
        # its `)` and `a.py:12:5` its column in the claim.
        "the own path's literal loses the column, the range and the closing decoration",
        "persona_review/findings.py",
        r'^        r"`\?:\(\\d\+\).*$',
        r'        r":(\\d+)\\b"',
    ),
    Mutation(
        # `timeout:30 -- seconds` is what the line says, not a citation of a file `timeout`.
        "a citation-shaped token that is not a path is stripped as one",
        "persona_review/findings.py",
        r"    return \[c for c in citations\(text, own\) if c\.own or _path_like\(c\.path\)\]",
        "    return citations(text, own)",
    ),
    Mutation(
        "a URL's port is read as a line number",
        "persona_review/findings.py",
        r'    if "://" in text:\n        return False',
        "    if False:\n        return False",
    ),
    Mutation(
        "a path is recognized only by a slash or a backslash",
        "persona_review/findings.py",
        r'    return "/" in text or "\\\\" in text or bool\(_EXTENSION\.search\(text\)\)',
        r'    return "/" in text or "\\\\" in text',
    ),
    Mutation(
        "a path is recognized only by a backslash or an extension",
        "persona_review/findings.py",
        r'    return "/" in text or "\\\\" in text or bool\(_EXTENSION\.search\(text\)\)',
        r'    return "\\\\" in text or bool(_EXTENSION.search(text))',
    ),
    Mutation(
        "a Windows path without an extension is not a path",
        "persona_review/findings.py",
        r'    return "/" in text or "\\\\" in text or bool\(_EXTENSION\.search\(text\)\)',
        r'    return "/" in text or bool(_EXTENSION.search(text))',
    ),
    Mutation(
        # A citation inside a line is what the line says: a log line, a comment, a fixture.
        # Only one starting the line is a locator, on the first line or any other.
        "a citation mid-quote is stripped as a leading one",
        "persona_review/findings.py",
        r"    if cites and cites\[0\]\.start == 0:",
        "    if cites:",
    ),
    Mutation(
        # `f.py:81: a = 1` then `f.py:82: b = 2`: the second locator stays in the claim, and
        # the key moves whenever lines are inserted above the quoted code.
        "only the quote's first line is read for a leading citation",
        "persona_review/findings.py",
        r'    for line in text\.split\("\\n"\):',
        "    for line in [text]:",
    ),
    Mutation(
        # An indented line's locator starts after its indentation, not at column 0.
        "a line's locator is read only at column 0",
        "persona_review/findings.py",
        r"        body = line\.strip\(\)",
        "        body = line",
    ),
    Mutation(
        # A backticked line no citation came off is code, and its backticks are part of it.
        "a backticked line is unwrapped though no citation came off it",
        "persona_review/findings.py",
        r"        else:\n            lines\.append\(line\)",
        "        else:\n"
        "            _m = _BACKTICKED.fullmatch(line.strip())\n"
        "            lines.append(_m.group(1) if _m else line)",
    ),
    Mutation(
        # A first line that was only a citation leaves a newline before the backticks.
        "the uncited lines are not re-stripped before the whole rest is unwrapped",
        "persona_review/findings.py",
        r"        rest = uncited\.strip\(\)",
        "        rest = uncited",
    ),
    Mutation(
        "a citation followed by prose is stripped as a trailing one",
        "persona_review/findings.py",
        r"    elif cites and cites\[-1\]\.end == len\(text\):",
        "    elif cites:",
    ),
    Mutation(
        # `# see docs/setup.md:40` ends in a citation that is part of the line.
        "a bare trailing citation is stripped with no separator joining it",
        "persona_review/findings.py",
        r'    return rest if text\[cite\.start\] == "\(" '
        r'and text\[cite\.end - 1\] == "\)" else text',
        "    return rest",
    ),
    Mutation(
        "a parenthesized trailing citation is kept in the claim",
        "persona_review/findings.py",
        r'    return rest if text\[cite\.start\] == "\(" '
        r'and text\[cite\.end - 1\] == "\)" else text',
        "    return text",
    ),
    Mutation(
        # `code (src/f.py:30` is not set apart from the code, so it may be what the line says.
        "a trailing citation after an unclosed parenthesis is stripped as a parenthesized one",
        "persona_review/findings.py",
        r'    return rest if text\[cite\.start\] == "\(" '
        r'and text\[cite\.end - 1\] == "\)" else text',
        '    return rest if text[cite.start] == "(" else text',
    ),
    Mutation(
        # Taken off anywhere, `(verbatim)` after the code is dropped from a claim the lens
        # wrote with it.
        "(verbatim) is taken off wherever it appears",
        "persona_review/findings.py",
        r"    if rest\[: len\(_VERBATIM\)\]\.lower\(\) == _VERBATIM:\n"
        r"        rest = rest\[len\(_VERBATIM\) :\]\.strip\(\)",
        '    rest = rest.replace(_VERBATIM, "").strip()',
    ),
    Mutation(
        "a (verbatim) before a trailing citation is kept",
        "persona_review/findings.py",
        r"    if rest\[-len\(_VERBATIM\) :\]\.lower\(\) == _VERBATIM:",
        "    if False:",
    ),
    Mutation(
        "a (verbatim) before a trailing citation is matched only in lower case",
        "persona_review/findings.py",
        r"(    if rest\[-len\(_VERBATIM\) :\])\.lower\(\)",
        r"\1",
    ),
    Mutation(
        "an en dash before a trailing citation is not a separator",
        "persona_review/findings.py",
        r'(_TRAIL_SEPARATOR = re\.compile\(r"\(\?:--\|:\|—\|)–\|',
        r"\1",
    ),
    Mutation(
        # `-- SELECT id FROM users` is a line of SQL, not a separator after a citation.
        "a separator is taken off a quote no citation was taken off",
        "persona_review/findings.py",
        r"^    rest = text$",
        '    rest = _LEAD_SEPARATOR.sub("", text).strip()',
    ),
    Mutation(
        "a backtick span anywhere in the claim replaces the claim",
        "persona_review/findings.py",
        r"    wrapped = _BACKTICKED\.fullmatch\(rest\)",
        "    wrapped = _BACKTICKED.search(rest)",
    ),
    Mutation(
        "the text after a leading citation is not stripped before its separator is read",
        "persona_review/findings.py",
        r"^    rest = rest\.strip\(\)$",
        "    pass",
    ),
    Mutation(
        # `f.py:12 -- `code`` leaves a space before the backticks, and the unwrap misses.
        "the claim is not re-stripped before it is unwrapped",
        "persona_review/findings.py",
        r'    return _LEAD_SEPARATOR\.sub\("", rest, count=1\)\.strip\(\)',
        '    return _LEAD_SEPARATOR.sub("", rest, count=1)',
    ),
    Mutation(
        "the text before a trailing citation is not re-stripped before it is unwrapped",
        "persona_review/findings.py",
        r"        return rest\[: joined\.start\(\)\]\.strip\(\)",
        "        return rest[: joined.start()]",
    ),
    Mutation(
        # Every citation-only quote would share one key, and a thread withdrawn for one
        # finding would be adopted by an unrelated one.
        "a citation-only quote gets a key",
        "persona_review/findings.py",
        r"    if not claim:\n        return None",
        "    if False:\n        return None",
    ),
    Mutation(
        "a blank line inside the span moves the evidence key",
        "persona_review/findings.py",
        r'    text = "\\n"\.join\(line for line in map\(_normalized, lines\) if line\)',
        r'    text = "\\n".join(map(_normalized, lines))',
    ),
    Mutation(
        "a hyphen fused to the code is taken off as a separator",
        "persona_review/findings.py",
        r"-\(\?=\\s\)",
        "-",
    ),
    Mutation(
        "a hyphen fused to the code before a trailing citation is taken off as a separator",
        "persona_review/findings.py",
        r"\(\?<=\\s\)-",
        "-",
    ),
    Mutation(
        # JSON decodes `"\ud800"` to a lone surrogate, which strict UTF-8 refuses to encode.
        "a claim holding a lone surrogate raises instead of getting a key",
        "persona_review/findings.py",
        r'\.encode\("utf-8", "surrogatepass"\)',
        '.encode("utf-8")',
    ),
    # Where each quote is. A poster places and deduplicates comments by these states, spans
    # and keys, so each rule of `locate` is reverted here and a `TestAnchors` case must die.
    Mutation(
        "a quote under the floor is searched for",
        "persona_review/findings.py",
        r"    return \[\(text, n\) for text, n in dict\.fromkeys\(texts\) "
        r"if len\(text\) >= _QUOTE_FLOOR\]",
        "    return [(text, n) for text, n in dict.fromkeys(texts) if text]",
    ),
    Mutation(
        # A one-line quote of code the file wraps over two lines covers both.
        "a match's span stops at its first line",
        "persona_review/findings.py",
        r"        found\[\(stream\.line_at\(at\), "
        r"stream\.line_at\(at \+ len\(claim\) - 1\)\)\] = None",
        "        found[(stream.line_at(at), stream.line_at(at))] = None",
    ),
    Mutation(
        "a blank line inside the quoted code breaks the match",
        "persona_review/findings.py",
        r"        if part:\n            parts\.append\(part\)",
        "        if True:\n            parts.append(part)",
    ),
    Mutation(
        # The finding's own line is corroborated when the code is there, whatever line the
        # lens wrote beside the quote.
        "the line a quote cites wins over the finding's own line",
        "persona_review/findings.py",
        r"(    if on_line:\n        return .*\n)(    if on_cite:\n        return .*\n)",
        r"\2\1",
    ),
    Mutation(
        "a search wins over the line the quote cites",
        "persona_review/findings.py",
        r"(    if on_cite:\n        return .*\n)"
        r"(    if searched is not None and len\(searched\) == 1:\n        return .*\n)",
        r"\2\1",
    ),
    Mutation(
        # Placed at its first occurrence, a quote on two lines lands on a guess.
        "a quote occurring more than once is placed by search",
        "persona_review/findings.py",
        r"    if searched is not None and len\(searched\) == 1:",
        "    if searched:",
    ),
    Mutation(
        # Held in the order the quote cites, so the lens's first citation decides between
        # two cited places that both hold the code.
        "a relocation via citation takes the last candidate",
        "persona_review/findings.py",
        r"on_cite\[0\]",
        "on_cite[-1]",
    ),
    Mutation(
        # A snippet is a claim about the line its citation names. Found anywhere, a fragment
        # verifies on text the lens never cited.
        "a snippet is looked for off the line its citation names",
        "persona_review/findings.py",
        r"        held\.extend\(s for s in spans if lines is None or _overlaps\(s, lines\)\)",
        "        held.extend(spans)",
    ),
    Mutation(
        "a snippet's occurrences are counted as the quote's",
        "persona_review/findings.py",
        r"        if lines is None:\n            searched = spans",
        "        if True:\n            searched = spans",
    ),
    Mutation(
        # Placed on the one snippet that holds, the comment publishes the other beside it as
        # code the tree holds.
        "one true snippet places a quote whose other snippet is not where it cites",
        "persona_review/findings.py",
        r'    if refuted:\n        return _Place\(\n            "not_found"',
        '    if False:\n        return _Place(\n            "not_found"',
    ),
    Mutation(
        "a snippet citing a line too long to parse holds",
        "persona_review/findings.py",
        r"        if lines is None or not any\(",
        "        if lines is not None and not any(",
    ),
    Mutation(
        "a snippet of another file is not checked",
        "persona_review/findings.py",
        r"        if not is_own:\n            read = _read\(cite\.path, repo\)",
        "        if not is_own:\n            continue\n            read = _read(cite.path, repo)",
    ),
    Mutation(
        "a snippet of another file is looked for in the finding's file",
        "persona_review/findings.py",
        r"            where = _stream\(read\[1\]\)",
        "            where = stream",
    ),
    Mutation(
        # Half of all quotes cite a range, and the code is as often on its last line as on
        # its first.
        "a cited range counts only its first line",
        "persona_review/findings.py",
        r"    return first, first if last is None or last < first else last",
        "    return first, first",
    ),
    Mutation(
        "a place counts as cited only when it holds the range's first line",
        "persona_review/findings.py",
        r"    return span\[0\] <= lines\[1\] and lines\[0\] <= span\[1\]",
        "    return span[0] <= lines[0] <= span[1]",
    ),
    Mutation(
        # Read as written, `21-20` is a range no single line lies inside, so it cites nothing.
        "a range written backwards is read as written",
        "persona_review/findings.py",
        r"    return first, first if last is None or last < first else last",
        "    return first, first if last is None else last",
    ),
    Mutation(
        "a cited range's end too long to parse raises",
        "persona_review/findings.py",
        r"    last = None if end is None else _line_number\(end\.group\(1\)\)",
        "    last = None if end is None else int(end.group(1))",
    ),
    Mutation(
        # Only a placed quote names lines of the file, and a key the poster dedupes by.
        "an ambiguous quote gets a span and an evidence key",
        "persona_review/findings.py",
        r'"ambiguous", None, None, many',
        '"ambiguous", None, searched[0], many',
    ),
    Mutation(
        "an ambiguous quote lists every place it occurs",
        "persona_review/findings.py",
        r"        some = tuple\(searched\[:_CANDIDATE_CAP\]\)",
        "        some = tuple(searched)",
    ),
    Mutation(
        # A form feed or U+2028 is a line break to `splitlines` and not to a diff.
        "a file's lines are numbered as splitlines numbers them",
        "persona_review/findings.py",
        r'    return text\.split\("\\n"\)',
        "    return text.splitlines()",
    ),
    Mutation(
        # Through a link or a `..` the file read is not the one a poster places the finding on.
        "a file reached by another path is read as the finding's",
        "persona_review/findings.py",
        r"    if path != norm_path\(own\):",
        "    if False:",
    ),
    Mutation(
        "a padded path segment keeps its padding",
        "persona_review/findings.py",
        r"    segments = \(segment\.strip\(\) for segment in ",
        "    segments = (segment for segment in ",
    ),
    Mutation(
        "a backslash is not read as a path separator",
        "persona_review/findings.py",
        r'path\.replace\("\\\\", "/"\)\.split\("/"\)',
        'path.split("/")',
    ),
    Mutation(
        # An empty claim has no key, and a poster refuses any state but no_evidence without
        # one: checked after the cited file, `src/g.py:5` became unverifiable.
        "a citation-only quote is located as though it claimed code",
        "persona_review/findings.py",
        r'    if not claim:\n        return entry \| \{"reason": "the quote is only a citation"\}',
        '    if False:\n        return entry | {"reason": "the quote is only a citation"}',
    ),
    Mutation(
        "a finding with no file is looked for at the tree's root",
        "persona_review/findings.py",
        r'    if own is None:\n        return entry \| \{"reason": "no file"\}',
        '    if False:\n        return entry | {"reason": "no file"}',
    ),
    Mutation(
        # Every tree holds some twelve-character line that matches a quote of another file.
        "a quote citing only another file is searched for in this one",
        "persona_review/findings.py",
        r"    if cites and not any\(mine\):",
        "    if False:",
    ),
    Mutation(
        "a citation of the finding's own path spelled another way names another file",
        "persona_review/findings.py",
        r"    return cite\.own or _founds\(_Reference\(cite\.path, \(\), 0, cite\.start, "
        r"cite\.end\), own, repo\)",
        "    return cite.own",
    ),
    Mutation(
        "a basename citation names another file",
        "persona_review/findings.py",
        r"    return cite\.own or _founds\(_Reference\(cite\.path, \(\), 0, cite\.start, "
        r"cite\.end\), own, repo\)",
        "    return _founds(_Reference(cite.path, (), 0, cite.start, cite.end), own, repo)",
    ),
    Mutation(
        "a citation line too long to parse raises",
        "persona_review/findings.py",
        r"    try:\n        return int\(digits\)\n    except ValueError:\n        return None",
        "    return int(digits)",
    ),
    Mutation(
        "a doubly escaped quote is never read as the lines it escaped",
        "persona_review/findings.py",
        r"    if spans or not escaped:\n        return spans",
        "    if True:\n        return spans",
    ),
    Mutation(
        # Beside a real newline, a literal `\n` is the code's own: a string, a format.
        "an escape beside a real newline is unescaped too",
        "persona_review/findings.py",
        r"    if spans or not escaped:",
        "    if spans:",
    ),
    Mutation(
        "a newline ending the quote is read as one inside it",
        "persona_review/findings.py",
        r'"\\n" not in quote\.strip\(\)',
        r'"\\n" not in quote',
    ),
    Mutation(
        "an escaped tab is left as written",
        "persona_review/findings.py",
        r'\.replace\("\\\\t", " "\)',
        "",
    ),
    Mutation(
        # Unescaped, `\n\n\n\n\n\n` is empty, and an empty string occurs everywhere.
        "an unescaped quote is not held to the floor",
        "persona_review/findings.py",
        r"    if len\(plain\) < _QUOTE_FLOOR:\n        return \[\]",
        "    if False:\n        return []",
    ),
    Mutation(
        "a boolean is read as a line number",
        "persona_review/findings.py",
        r"given if isinstance\(given, int\) and not isinstance\(given, bool\) else None",
        "given if isinstance(given, int) else None",
    ),
    Mutation(
        # `locate` is total: one finding naming a missing file cannot sink the document.
        "a missing file raises instead of being unverifiable",
        "persona_review/findings.py",
        r"        target = \(repo / own\)\.resolve\(strict=True\)\n"
        r"    except \(OSError, ValueError\):",
        "        target = (repo / own).resolve(strict=True)\n    except ValueError:",
    ),
    Mutation(
        "a file outside the tree is read",
        "persona_review/findings.py",
        r'    if not target\.is_relative_to\(repo\):\n        return "outside the tree"',
        '    if False:\n        return "outside the tree"',
    ),
    Mutation(
        "a directory is read as a file",
        "persona_review/findings.py",
        r'    if not target\.is_file\(\):\n        return "not a file"',
        '    if False:\n        return "not a file"',
    ),
    Mutation(
        "an unreadable file raises instead of being unverifiable",
        "persona_review/findings.py",
        r'        data = target\.read_bytes\(\)\n    except OSError:\n        return "unreadable"',
        '        data = target.read_bytes()\n    except ValueError:\n        return "unreadable"',
    ),
    Mutation(
        # Containment compares resolved paths, so a root reached through a link holds nothing.
        "the tree is not resolved before a file is contained in it",
        "persona_review/findings.py",
        r"    repo = repo\.resolve\(\)\n    read = _read",
        "    read = _read",
    ),
    Mutation(
        "the document names the tree as given rather than resolved",
        "persona_review/findings.py",
        r"    tree = repo\.resolve\(\)\n    return \{",
        "    tree = repo\n    return {",
    ),
    Mutation(
        # The hash attests the bytes given; parsed from the path, the entries need not match.
        "the artifact is parsed from disk rather than from the bytes hashed",
        "persona_review/findings.py",
        r'if data is None else data\.decode\("utf-8"\)',
        'if data is None else Path(path).read_text(encoding="utf-8")',
    ),
    Mutation(
        # An empty list would read as a review that found nothing.
        "a verdicts artifact is located as an empty review",
        "persona_review/findings.py",
        r'    if not isinstance\(parsed\.get\("findings"\), list\):',
        "    if False:",
    ),
    Mutation(
        # A poster compares the head with the one it posts against, and only an object id
        # can be equal to it for the right reason.
        "any string recorded as the head is trusted",
        "persona_review/validate.py",
        r"    if not isinstance\(head, str\) or _OBJECT_ID\.fullmatch\(head\) is None:",
        "    if not isinstance(head, str):",
    ),
    Mutation(
        "a SHA-256 head is unresolved",
        "persona_review/validate.py",
        r"\[0-9a-f\]\{40\}\(\?:\[0-9a-f\]\{24\}\)\?",
        "[0-9a-f]{40}",
    ),
    Mutation(
        "an artifact with no provenance raises instead of being unresolved",
        "persona_review/validate.py",
        r'    if record is None:\n        return "unresolved: no provenance"',
        '    if False:\n        return "unresolved: no provenance"',
    ),
    Mutation(
        # A newline inside the backticks decorates the quote rather than belonging to it.
        # Counted as a line, it widens the window past the line the citation names, and the
        # text on the NEXT line then certifies the citation.
        "padding inside the backticks widens the window past the cited line",
        "persona_review/findings.py",
        r"    return span\.group\(1\)\.strip\(\) if span else rest",
        "    return span.group(1) if span else rest",
    ),
    Mutation(
        # The twin of the reviewer-name guard above. A non-list `residual_risks` makes the
        # helper drop the whole return into a silent counter, so a reviewer's entire pass
        # becomes silence downstream.
        "a return whose list fields are the wrong shape is emitted anyway",
        "persona_review/findings.py",
        r"        if not isinstance\(out\.setdefault\(key, \[\]\), list\):",
        "        if False:",
    ),
    Mutation(
        # Merge state is the orchestrator's to stamp on its own reconciled returns. A truthy
        # `settled_conflict` copied out of a lens artifact exempts the finding from the
        # helper's confidence gate — carrying one whose quote --verify-quotes just dropped
        # past the very gate this projection exists to feed.
        "merge state is copied out of a lens artifact again",
        "persona_review/findings.py",
        r'^    "first_evidence",$',
        '    "first_evidence", "settled_conflict",',
    ),
    Mutation(
        # Silently discarding a -C nobody could use emits the plain projection at exit 0,
        # byte-identical to a verified one, on the mode whose only reader is a machine.
        "-C without --verify-quotes is discarded instead of refused",
        "persona_review/findings.py",
        r"    elif repo_spec is not None:",
        "    elif False:",
    ),
    Mutation(
        # --return and the rendering modes project the same artifact for different readers,
        # so ranking them silently hands a caller a shape it did not ask for.
        "--return together with --json or --show is ranked instead of refused",
        "persona_review/findings.py",
        r"    if as_return and \(as_json or show is not None\):",
        "    if False:",
    ),
    Mutation(
        "--verify-quotes is accepted without the --return it modifies",
        "persona_review/findings.py",
        r"        if not as_return:",
        "        if False:",
    ),
    Mutation(
        # Defaulting the reviewed tree to the working directory verifies the quotes against
        # whatever happens to be checked out there, and says nothing.
        "--verify-quotes falls back to the current directory when -C is missing",
        "persona_review/findings.py",
        r'^            return _usage_error\("--verify-quotes wants -C.*$',
        '            repo_spec = "."',
    ),
    Mutation(
        "a -C that is not a directory is accepted",
        "persona_review/findings.py",
        r"        if not repo\.is_dir\(\):",
        "        if False:",
    ),
    Mutation(
        # `Path("~nosuchuser/x").expanduser()` raises RuntimeError — not OSError, and not a
        # type a caller would think to catch — so an unknown user leaves as a traceback and an
        # unmapped status instead of exit 2.
        "an unknown home directory in -C leaves as a traceback",
        "persona_review/findings.py",
        r"    except RuntimeError:",
        "    except SystemError:",
    ),
    Mutation(
        # The laundering route in the mode a machine consumes. --return feeds a merge
        # directly, so a refused run reaching it is the refusal being undone by a reader.
        "the vacuous-run refusal stops preceding --return",
        "persona_review/findings.py",
        r"^    vacuous = validate\.refused_run\(Path\(path\)\)$",
        "    vacuous = None if as_return else validate.refused_run(Path(path))",
    ),
    Mutation(
        # A poster places and keys comments from --anchors with nobody reading them, so a
        # refused run reaching it is posted as a review that happened.
        "the vacuous-run refusal stops preceding --anchors",
        "persona_review/findings.py",
        r"^    vacuous = validate\.refused_run\(Path\(path\)\)$",
        "    vacuous = None if as_anchors else validate.refused_run(Path(path))",
    ),
    Mutation(
        # Each prints a different document on the same stdout, so ranking them hands a
        # parser a shape it did not ask for.
        "--anchors together with --json is ranked instead of refused",
        "persona_review/findings.py",
        r'\("--json", as_json\)',
        '("--json", False)',
    ),
    Mutation(
        "--anchors together with --show is ranked instead of refused",
        "persona_review/findings.py",
        r'\("--show", show is not None\)',
        '("--show", False)',
    ),
    Mutation(
        "--anchors together with --return is ranked instead of refused",
        "persona_review/findings.py",
        r'\("--return", as_return\)',
        '("--return", False)',
    ),
    Mutation(
        # The quotes would be located in whatever happens to be checked out there, and the
        # document would not say so.
        "--anchors falls back to the current directory when -C is missing",
        "persona_review/findings.py",
        r'^            return _usage_error\("--anchors wants -C.*$',
        '            repo_spec = "."',
    ),
    Mutation(
        # A verdict carries no quote, so the listing it falls through to exits 0 as if the
        # document had been written.
        "--anchors on a verdicts artifact is not refused",
        "persona_review/findings.py",
        r'^    if as_anchors:\n        return _usage_error\(\n            f"--anchors locates',
        '    if False:\n        return _usage_error(\n            f"--anchors locates',
    ),
    Mutation(
        "usage errors collapse back onto the data exit code",
        "persona_review/findings.py",
        r"^EXIT_USAGE = 2$",
        "EXIT_USAGE = 1",
    ),
    Mutation(
        "the untrusted-output fence is dropped",
        "persona_review/findings.py",
        r"    nonce = secrets\.token_hex\(8\)\n    return \(",
        '    nonce = ""\n    return "" + (',
    ),
    Mutation(
        # `0` was accepted, and `_watch` guarded each deadline with `if secs > 0`, so a typo
        # left a full-effort model run with nothing watching it and nothing to read it.
        "a zero timeout is accepted again, switching the watchdog off",
        "persona_review/config.py",
        r"    if value <= 0:\n        raise UsageError\(\n"
        r"            f\"\{name\}=\{text!r\} must be greater than zero",
        "    if value < 0:\n        raise UsageError(\n"
        '            f"{name}={text!r} must be greater than zero',
    ),
    Mutation(
        "a non-finite timeout is accepted again",
        "persona_review/config.py",
        r"    if not math\.isfinite\(value\):",
        "    if False:",
    ),
    Mutation(
        # The idea taken from pydantic-settings' extra="forbid". Without it a misspelled
        # variable is ignored and the setting it was meant to change keeps its default.
        "a misspelled CE_PERSONA_* setting is silently ignored again",
        "persona_review/config.py",
        r"        unknown = sorted\(k for k in source "
        r"if k\.startswith\(PREFIX\) and k not in KNOWN_VARS\)",
        "        unknown = []",
    ),
    Mutation(
        # RuntimeError, not OSError: `~nosuchuser` reached the top of the process as a
        # traceback with an unmapped exit status instead of a usage error.
        "an unknown home directory escapes as a traceback again",
        "persona_review/config.py",
        r"    except RuntimeError as exc:\n"
        r"        raise UsageError\(f\"\{name\}=\{raw!r\} names a home directory "
        r"that does not exist\"\) from exc",
        "    except ValueError as exc:\n"
        '        raise UsageError(f"{name}={raw!r} names a home directory that does not exist")'
        " from exc",
    ),
    Mutation(
        # The exit status lives on the exception so the mapping cannot drift. Collapsing two
        # kinds onto one code is what made "codex exited 2" indistinguishable from "you
        # called this wrongly".
        "two error kinds collapse onto one exit status",
        "persona_review/errors.py",
        r"^    exit_code = 3$",
        "    exit_code = 2",
    ),
    Mutation(
        # --help renders this table rather than restating it. A stale second copy is how a
        # published contract and its documentation come apart.
        "the documented exit table drifts from the classes",
        "persona_review/errors.py",
        r'    \(RunnerError\.exit_code, \("\{runner\} itself exited non-zero",\)\),',
        '    (RunnerError.exit_code, ("{runner} exited with some other status",)),',
    ),
    Mutation(
        # Without substitution the table still lists every number, so only a control that
        # looks for the provider name catches it.
        "the provider name is never substituted into the exit table",
        "persona_review/errors.py",
        r"\{head\.format\(runner=runner\)\}",
        "{head}",
    ),
    Mutation(
        # findings-schema.json is the plugin's file, read fresh every run, so its top-level
        # shape is an input. Dropping this guard turns a schema that is an array or null into
        # an AttributeError traceback and an unmapped exit status instead of a refusal.
        # The guard shipped with no test at all until a property test went looking.
        "the findings schema is used without checking it is an object",
        "persona_review/validate.py",
        r'            schema = _as_object\(loads\(schema_path\.read_text\(encoding="utf-8"\)\),'
        r' f"\{noun\} schema"\)',
        '            schema = cast(JSONObject, loads(schema_path.read_text(encoding="utf-8")))',
    ),
    Mutation(
        # The rule the whole mode exists for. A batch that comes back one verdict short
        # reads as a completed validation, and the finding nobody judged is then carried as
        # if it had been -- which is the validation-degraded state this replaces.
        "a batch with a finding nobody judged passes as a complete validation",
        "persona_review/verdicts.py",
        r"    if problems:",
        "    if False:",
    ),
    Mutation(
        # `#` is the only address a verdict has. Two findings claiming one number makes a
        # verdict unattributable, and the coverage check above would then report a count
        # that happens to match while one finding is unjudged.
        "a batch may address two findings with one number",
        "persona_review/verdicts.py",
        r"        if number in seen:",
        "        if False:",
    ),
    Mutation(
        # An empty batch buys a full-effort model run whose only correct answer is `[]`.
        "an empty batch is dispatched instead of refused",
        "persona_review/verdicts.py",
        r"    if not numbers:",
        "    if False:",
    ),
    Mutation(
        # The producer's copy of the reader's rule. Without it an answer carrying a findings
        # list beside its verdicts passes the gate and is written, while the only reader this
        # package documents refuses the file -- success reported for verdicts nothing renders.
        "an answer carrying both shapes is certified instead of refused",
        "persona_review/verdicts.py",
        r"    if len\(findings\.artifact_kinds\(found\)\) > 1:",
        "    if False:",
    ),
    Mutation(
        # Provenance must attest what the run USED. Re-reading the path at write time attests
        # whatever is on disk afterwards, so a batch replaced while the model worked is
        # recorded as the one the validator saw -- the one thing the sidecar is for.
        "provenance re-hashes the path instead of the bytes the run was given",
        "persona_review/validate.py",
        r'        record\[f"\{key\}_sha256"\] = \(digests or \{\}\)'
        r"\.get\(key\) or _sha256\(filename\)",
        '        record[f"{key}_sha256"] = _sha256(filename)',
    ),
    Mutation(
        # The codex/object site of the same fail-open guard the grok entry above covers, and
        # a separate one because neither site's pattern can reach the other: without the key
        # check the gate believes whatever top-level key the answer happens to carry.
        "the object answer's top-level key is never checked",
        "persona_review/validate.py",
        r"    if key is not None and key not in decoded:",
        "    if False:",
    ),
    Mutation(
        # The fix itself: codex answers whose findings all lack the routing flag were
        # refused whole, turning a review that found things into no verdict.
        "a finding that omits pre_existing refuses the whole answer again",
        "persona_review/validate.py",
        r'        filled = fill_pre_existing\(found, schema\) if key == "findings" else None',
        "        filled = None",
    ),
    Mutation(
        # A decision's schema is the caller's; filling there answers for the model.
        "the pre_existing fill reaches a decision's answer",
        "persona_review/validate.py",
        r'        filled = fill_pre_existing\(found, schema\) if key == "findings" else None',
        "        filled = fill_pre_existing(found, schema)",
    ),
    Mutation(
        # Only an ABSENT key is filled: a model's own true must survive.
        "the pre_existing fill overwrites a value the model gave",
        "persona_review/validate.py",
        r"        if isinstance\(entry, dict\) and DEFAULTED_FINDING_KEY not in entry:",
        "        if isinstance(entry, dict):",
    ),
    Mutation(
        # A null is a malformed answer, not an omission, and stays refused.
        "the pre_existing fill also launders a null",
        "persona_review/validate.py",
        r"        if isinstance\(entry, dict\) and DEFAULTED_FINDING_KEY not in entry:",
        "        if isinstance(entry, dict) and entry.get(DEFAULTED_FINDING_KEY) is None:",
    ),
    Mutation(
        # A supplied value nobody can see is the model's answer as far as a reader knows.
        "a filled pre_existing goes unrecorded in the provenance",
        "persona_review/validate.py",
        r"        defaulted=None if filled is None else \(\{DEFAULTED_FINDING_KEY: filled\} "
        r"if filled else \{\}\),",
        "        defaulted=None,",
    ),
    Mutation(
        "a filled pre_existing goes unannounced on stderr",
        "persona_review/validate.py",
        r"^    if filled:$",
        "    if False:",
    ),
    Mutation(
        # The filler must ask the schema: a schema that stops requiring the key, or stops
        # typing it boolean, gets no supplied value.
        "the pre_existing fill ignores what the schema requires",
        "persona_review/validate.py",
        r"        and DEFAULTED_FINDING_KEY in required\n",
        "        and True\n",
    ),
    Mutation(
        "the pre_existing fill ignores the type the schema declares",
        "persona_review/validate.py",
        r'        and "boolean" in _type_names\(f"findings\.\{DEFAULTED_FINDING_KEY\}", spec\)\n',
        "        and True\n",
    ),
    # ----------------------------------------------------------------------------------
    # PROCESS TIER. cli.py and runner.py had no entries at all, because the unit suite
    # cannot reach them: both are driven through subprocesses by tests/test_process.py. That
    # made the module docstring's "swept manually" the only thing standing behind four
    # modules — which is a claim, not a mechanism, and this file exists because claims about
    # coverage are exactly what keeps turning out to be false here.
    #
    # Each entry names the tests that should kill it, so one mutation runs a handful of
    # process tests rather than all 85. The selector is itself checked: a mutation whose
    # tests all pass is a survivor, and a selector matching NOTHING is reported as broken.
    Mutation(
        # The documented way to consume --return pipes it into `jq -s .`. Without the handler
        # a reader that stops early leaves the interpreter's shutdown flush to raise where
        # nothing can catch it, reporting failure for a document that was completed. One
        # handler serves --return and --anchors, and a test of each dies.
        "a broken pipe turns a completed --return or --anchors into a failure",
        "persona_review/findings.py",
        r"^    except BrokenPipeError:$",
        "    except SystemError:",
        suite="process",
        selector="piped_into_a_reader_that_stops_early",
    ),
    Mutation(
        # Two concurrent runs of one persona through one provider address the same files.
        # Not a lost race — a silently wrong answer, which is the failure this package is for.
        "concurrent runs are allowed to interleave again",
        "persona_review/runner.py",
        r"            fcntl\.flock\(handle\.fileno\(\), fcntl\.LOCK_EX \| fcntl\.LOCK_NB\)",
        "            pass",
        suite="process",
        selector="(concurrent or sequential_rerun) and grok",
    ),
    Mutation(
        # The writing end of the same guard: without the precomputed digest the sidecar falls
        # back to re-reading the caller's file, so the batch is attested as whatever is on
        # disk once the run is over rather than as the bytes that went into the prompt.
        "the batch digest is dropped, so provenance hashes the file after the run",
        "persona_review/cli.py",
        r'        prov_digests=\{"batch": batch_digest\},',
        "        prov_digests=None,",
        suite="process",
        selector="attested_as_the_bytes",
    ),
    Mutation(
        # Ordering, not presence: locking after the clear still lets the second run delete
        # the first run's event stream out from under a provider still writing to it.
        "the run lock is taken after the clear instead of before",
        "persona_review/cli.py",
        r"    with runner\.exclusive_run\(stem\):\n        _clear_run_dir\(run_dir, stem\)",
        "    _clear_run_dir(run_dir, stem)\n"
        "    with runner.exclusive_run(stem):\n        pass\n"
        "    if True:",
        suite="process",
        selector="(concurrent or sequential_rerun) and grok",
    ),
    Mutation(
        "the run directory is never cleared, so stale findings survive a refusal",
        "persona_review/cli.py",
        r"    for suffix in ARTIFACT_SUFFIXES:",
        "    for suffix in ():",
        suite="process",
        selector="refusal_before_dispatch and grok",
    ),
    Mutation(
        "a stale anchors file survives the run directory's clear",
        "persona_review/cli.py",
        r'^    "-anchors\.json",$',
        "",
        suite="process",
        selector="stale_anchors_file and grok",
    ),
    Mutation(
        # The idle watchdog. Its `if secs > 0` guard is gone because config makes the value
        # positive, so what remains to revert is the comparison itself.
        "the idle watchdog never fires",
        "persona_review/runner.py",
        r"        if now - last_change >= idle_secs:",
        "        if False:",
        suite="process",
        selector="silent_runner_is_killed and grok",
    ),
    Mutation(
        "the hard deadline never fires",
        "persona_review/runner.py",
        r"        if now - started >= hard_secs:",
        "        if False:",
        suite="process",
        selector="chatty_runner and grok",
    ),
    Mutation(
        # Provenance recorded WHICH brief ran but never WHAT IT RAN AGAINST, so a finding at
        # f.py:42 could not be tied to the code it was about.
        "provenance stops recording the commit that was reviewed",
        "persona_review/cli.py",
        r"^        f\"head_sha=\{runner\.resolve_revision\(repo, 'HEAD'\)\}\",$",
        '        f"head_sha=",',
        suite="process",
        selector="provenance and grok",
    ),
    Mutation(
        # The validate flow's own wiring of the shared gate. `evidence=evidence,` alone now
        # appears in both flows' gate calls, so this anchors on the validate-only label
        # beside it: pointing the gate at the prompt file makes every validation look like a
        # run that inspected nothing -- and the reverse mis-wiring would make one that
        # inspected nothing look fine, which is the direction that ships.
        "the validate gate is pointed at the wrong file for its evidence",
        "persona_review/cli.py",
        r"        evidence=sent\.evidence,\n        label=provider\.validate_command,",
        "        evidence=validate.Evidence(\n"
        "            events_file=sent.prompt_file,\n"
        "            mode=provider.events_mode,\n"
        "            duration_s=sent.evidence.duration_s,\n"
        "        ),\n"
        "        label=provider.validate_command,",
        suite="process",
        # Both validate cases the wiring decides between: the mis-wire reads a prompt as an
        # event stream, counts nothing in it, and reports every validation as vacuous.
        selector="(complete_verdicts_object or inspected_nothing) and grok",
    ),
    Mutation(
        # The wiring, not the counter: the gate can count correctly and still count the wrong
        # thing if the CLI points it at another file. The unit tier cannot reach this — it
        # drives `run_stats` and `gate` directly.
        "the gate is pointed at the wrong file for its evidence",
        "persona_review/cli.py",
        r"^        events_file=events_file,$",
        "        events_file=prompt_file,",
        suite="process",
        selector="one_tool_call_is_enough and grok",
    ),
    Mutation(
        # start_new_session is what lets the watchdog signal the provider's whole group. A
        # provider CLI spawns helpers that ignore SIGTERM; killing only the parent leaves a
        # full-effort model run going with nothing watching it.
        "the provider is no longer run in its own process group",
        "persona_review/runner.py",
        # Anchored to the CODE line. Unanchored, this matched the docstring above it first.
        r"^                start_new_session=True,$",
        "                start_new_session=False,",
        suite="process",
        selector="ignore_sigterm and grok",
    ),
    Mutation(
        # A value outside the levels reaches the provider; for codex, as the value of its
        # `-c model_reasoning_effort` override, which it accepts as a custom level.
        "an effort outside the provider's levels reaches the provider again",
        "persona_review/cli.py",
        r"    if args\.effort not in provider\.effort_levels:",
        "    if False:",
        suite="process",
        selector="effort_the_provider_does_not_parse and review and codex",
    ),
    Mutation(
        "a model that is empty or option-shaped reaches the provider again",
        "persona_review/cli.py",
        r'    if not args\.model or args\.model\.startswith\("-"\):',
        "    if False:",
        suite="process",
        selector="model_the_cli_would_misread and review",
    ),
    Mutation(
        # The half argparse does not already cover: `--model=-x` and `-m-x`.
        "a model starting with a dash reaches the provider again",
        "persona_review/cli.py",
        r'    if not args\.model or args\.model\.startswith\("-"\):',
        "    if not args.model:",
        suite="process",
        selector="model_the_cli_would_misread and review and grok",
    ),
    Mutation(
        # Ordering: checked after the clear, a typo in -e deletes the last good review.
        "the -m/-e check runs after the artifact clear",
        "persona_review/cli.py",
        r"    _check_model_and_effort\(provider, args\)\n"
        r"([\s\S]*?        _clear_run_dir\(run_dir, stem\)\n)",
        r"\1        _check_model_and_effort(provider, args)\n",
        suite="process",
        selector="previous_run_s_artifacts",
    ),
    Mutation(
        # The per-provider set, not the check: grok's builds reject `max` although its enum
        # carries it.
        "grok accepts the max effort its builds reject",
        "persona_review/providers.py",
        r'    effort_levels=\("low", "medium", "high", "xhigh"\),',
        '    effort_levels=("low", "medium", "high", "xhigh", "max"),',
        suite="process",
        selector="levels_are_each_provider_s_own",
    ),
    Mutation(
        # grok then sits out its 600 s background-wait default after the answer is written.
        "grok waits on background work after the turn ends",
        "persona_review/providers.py",
        r'        "--no-wait-for-background",\n',
        "",
    ),
    Mutation(
        # A watchdog firing after grok's terminal `result` fails a review that had finished.
        "a grok run killed after its result is a timeout again",
        "persona_review/cli.py",
        r"    if result\.timed_out and not answered:",
        "    if result.timed_out:",
        suite="process",
        selector="judged_from_that_result",
    ),
    Mutation(
        "codex leaves the effort to ~/.codex/config.toml again",
        "persona_review/providers.py",
        r"""    argv \+= \["-c", f'model_reasoning_effort="\{inv\.effort\}"'\]\n""",
        "",
    ),
    Mutation(
        "codex leaves the approval policy to ~/.codex/config.toml again",
        "persona_review/providers.py",
        r"""    argv \+= \["-c", 'approval_policy="never"'\]\n""",
        "",
    ),
    Mutation(
        # `2.75` is not a build of `2.7`: without the dash the prefix rule matches siblings
        # that are other models.
        "the served-model match loses its dash boundary",
        "persona_review/validate.py",
        r'name\.startswith\(requested \+ "-"\)',
        "name.startswith(requested)",
    ),
    Mutation(
        "every served model matches the requested one",
        "persona_review/validate.py",
        r"    return any\(name == requested or name\.startswith\(requested \+ \"-\"\) "
        r"for name in served\)",
        "    return True",
    ),
    Mutation(
        # A modelUsage that is a list or a string is read as names, or crashes the gate.
        "a modelUsage that is not an object is believed",
        "persona_review/validate.py",
        r"    if not isinstance\(usage_by_model, dict\):\n        return None\n",
        "",
    ),
    Mutation(
        "an unnamed modelUsage entry counts as a served model",
        "persona_review/validate.py",
        r"for name in usage_by_model if name\)",
        "for name in usage_by_model)",
    ),
    Mutation(
        "a run served by another model is not warned about",
        "persona_review/validate.py",
        r"    if match is False or \(evidence\.reports_model and stats\.served_models is None\):",
        "    if False:",
        suite="process",
        selector="another_model_serving_the_run",
    ),
    Mutation(
        # The default grok run serves `grok-4.7-build` for `grok-4.7`, so a warning on a match
        # fires on every default run.
        "a matching grok run is warned about",
        "persona_review/validate.py",
        r"    if match is False or \(",
        "    if match is not None or (",
        suite="process",
        selector="writes_nothing_to_stderr and grok",
    ),
    Mutation(
        # codex never names a model, so a warning on null fires on every codex run.
        "a provider that never reports a model is warned about",
        "persona_review/validate.py",
        r"    if match is False or \(",
        "    if match is not True or (",
        suite="process",
        selector="writes_nothing_to_stderr and codex",
    ),
    Mutation(
        "codex is expected to name the model that served it",
        "persona_review/providers.py",
        r"    reports_served_model=False,",
        "    reports_served_model=True,",
        suite="process",
        selector="writes_nothing_to_stderr and codex",
    ),
    Mutation(
        "grok is no longer expected to name the model that served it",
        "persona_review/providers.py",
        r"    reports_served_model=True,",
        "    reports_served_model=False,",
        suite="process",
        selector="naming_no_usable_model",
    ),
    Mutation(
        # The data is right and the wiring drops it: the gate never learns grok should report.
        "the gate is not told the provider reports its served model",
        "persona_review/cli.py",
        r"        reports_model=provider\.reports_served_model,",
        "        reports_model=False,",
        suite="process",
        selector="naming_no_usable_model",
    ),
    Mutation(
        # Printed before the refusal, a refused run has two stderr lines and a caller reading
        # the first reads a warning as the reason.
        "the served-model warning is printed on a refused run",
        "persona_review/validate.py",
        r"(    if inspects and stats\.local_tool_calls == 0:\n[\s\S]*?\n)"
        r"(    warning = served_model_warning\(label, evidence, stats, match\)\n"
        r"    if warning is not None:\n        _warn\(warning\)\n)",
        r"\2\1",
        suite="process",
        selector="refused_run_keeps_its_one_reason",
    ),
    Mutation(
        "the gate does not record whether the served model matched",
        "persona_review/validate.py",
        r"        prov_digests,\n        match,\n",
        "        prov_digests,\n",
        suite="process",
        selector="records_the_build_that_served_it",
    ),
    Mutation(
        # `-m` is the tactical override; checked against the default instead, a run that
        # pinned another model reads as matching whenever the default's build serves it.
        "the served model is checked against the default rather than -m",
        "persona_review/cli.py",
        r"^        model=args\.model,(?=\n        reports_model=)",
        "        model=provider.default_model,",
        suite="process",
        selector="checked_against_the_m_override",
    ),
    Mutation(
        "a model holding a non-printable character reaches the provider again",
        "persona_review/cli.py",
        r"    if not args\.model\.isprintable\(\) or any",
        "    if any",
        suite="process",
        selector="model_the_cli_would_misread and review and grok",
    ),
    Mutation(
        "a model holding whitespace reaches the provider again",
        "persona_review/cli.py",
        r"    if not args\.model\.isprintable\(\) or any\(ch\.isspace\(\) for ch in args\.model\):",
        "    if not args.model.isprintable():",
        suite="process",
        selector="model_the_cli_would_misread and review and grok",
    ),
    Mutation(
        # A served id carrying a line break would print a second stderr line of its own
        # choosing, one that can read as the command's summary.
        "a served id is printed raw in the warning",
        "persona_review/validate.py",
        r'        ch if ch\.isprintable\(\) else ch\.encode\("unicode_escape"\)\.decode\("ascii"\) '
        r"for ch in text",
        "        ch for ch in text",
        suite="process",
        selector="cannot_break_the_warning",
    ),
    Mutation(
        "served_models is recorded in stream order rather than sorted",
        "persona_review/validate.py",
        r"tuple\(sorted\(name for name in usage_by_model if name\)\)",
        "tuple(name for name in usage_by_model if name)",
    ),
    Mutation(
        # Escaping a fixed list of separators leaves the rest of `splitlines`' breaks raw.
        "only some line breaks are escaped in the warning",
        "persona_review/validate.py",
        r'        ch if ch\.isprintable\(\) else ch\.encode\("unicode_escape"\)\.decode\("ascii"\) '
        r"for ch in text",
        r'        ch if ch not in "\\n\\u2028\\x85" else ch.encode("unicode_escape")'
        r'.decode("ascii") for ch in text',
        selector="WarningIsOneLine",
    ),
    Mutation(
        # The CLI refuses a non-printable `-m`, so only a direct caller of the warning reaches
        # this call site.
        "the requested model is printed raw in the warning",
        "persona_review/validate.py",
        r"requested \{_printable\(evidence\.model\)\}",
        "requested {evidence.model}",
        selector="WarningIsOneLine",
    ),
    Mutation(
        "the warning falls back to stdout when stderr is closed",
        "persona_review/validate.py",
        r"    if sys\.stderr is None:\n        return\n",
        "",
        suite="process",
        selector="stderr_cannot_take",
    ),
    Mutation(
        # The failed line stays buffered, so the shutdown flush fails again and exits 120.
        "a read-only stderr fails the run the warning is about",
        "persona_review/validate.py",
        r"                os\.dup2\(devnull, sys\.stderr\.fileno\(\)\)",
        "                pass",
        suite="process",
        selector="stderr_cannot_take",
    ),
    # The decide mode. Each entry reverts one of its guards; the unit tier kills the ones the
    # library decides, the process tier the ones only an installed command shows.
    Mutation(
        "a decision's provider is handed the caller's API keys",
        "persona_review/runner.py",
        r'    return "API_KEY" in upper or "APIKEY" in upper',
        "    return False",
    ),
    Mutation(
        "grok's own switch refusing key auth is no longer set for a decision",
        "persona_review/providers.py",
        r'    subscription_env=\(\("GROK_DISABLE_API_KEY_AUTH", "true"\),\),',
        "    subscription_env=(),",
    ),
    Mutation(
        "a decision's hard deadline follows CE_PERSONA_HARD_SECS past the cap",
        "persona_review/decide.py",
        r"    return min\(configured, HARD_SECS_CAP\)",
        "    return configured",
    ),
    Mutation(
        "codex is not told the empty directory is intended, and refuses to start",
        "persona_review/providers.py",
        r"    if not inv\.in_repository:",
        "    if False:",
    ),
    Mutation(
        "a nested object's required fields go unchecked",
        "persona_review/decide.py",
        r"            missing = \[k for k in required if isinstance\(k, str\) and k not in value\]",
        "            missing = []",
    ),
    Mutation(
        "a closed object accepts keys its schema does not allow",
        "persona_review/decide.py",
        r'            elif spec\.get\("additionalProperties"\) is False:',
        "            elif False:",
    ),
    Mutation(
        "an enum lets True stand for 1",
        "persona_review/decide.py",
        r"        return isinstance\(left, bool\) and isinstance\(right, bool\) and left == right",
        "        return left == right",
    ),
    Mutation(
        "a nested keyword the walk does not enforce is accepted",
        "persona_review/decide.py",
        r"    unknown = sorted\(set\(spec\) - DECIDE_KEYWORDS\)",
        "    unknown = []",
    ),
    Mutation(
        "the schema is not checked before the model is called",
        "persona_review/decide.py",
        r"^        check_root\(parsed\)$",
        "        pass",
    ),
    Mutation(
        "the model's own text is read for a refused login",
        "persona_review/decide.py",
        r'        if event\.get\("type"\) in \("error", "turn\.failed"\)',
        "        if True",
    ),
    Mutation(
        "a successful run's stderr is read for a refused login",
        "persona_review/decide.py",
        r"    texts = \[_tail_text\(stderr_file\)\] if include_stderr else \[\]",
        "    texts = [_tail_text(stderr_file)]",
    ),
    Mutation(
        "a number in an error event is read as a status",
        "persona_review/decide.py",
        r"    if isinstance\(value, str\):\n        return \[value\]",
        "    if isinstance(value, (str, int)):\n        return [str(value)]",
    ),
    Mutation(
        "a review that inspected nothing is no longer refused",
        "persona_review/validate.py",
        r"    inspects: bool = True,",
        "    inspects: bool = False,",
    ),
    Mutation(
        "a decision that made no tool call is refused like a review",
        "persona_review/cli.py",
        r"^        inspects=False,$",
        "        inspects=True,",
        suite="process",
        selector="TestDecideMode and valid_decision",
    ),
    Mutation(
        "a refused login on a failed run is reported as a runner failure",
        "persona_review/cli.py",
        r"            _refuse_if_unsubscribed\(provider, stem, failed=True\)\n            raise",
        "            raise",
        suite="process",
        selector="TestDecideMode and refused_login",
    ),
    Mutation(
        "grok's result reporting a 402 is judged as an answer",
        "persona_review/cli.py",
        r"^    _refuse_if_unsubscribed\(provider, stem, failed=False\)$",
        "    pass",
        suite="process",
        selector="TestDecideMode and grok_result_reporting",
    ),
    Mutation(
        "a decision inherits the caller's environment",
        "persona_review/cli.py",
        r"^                env=env,$",
        "                env=None,",
        suite="process",
        selector="TestDecideMode and no_api_key",
    ),
    Mutation(
        "a decision's provider starts in the caller's directory",
        "persona_review/cli.py",
        r"        cwd=None if in_repository else repo,",
        "        cwd=None,",
        suite="process",
        selector="TestDecideMode and empty_directory",
    ),
    Mutation(
        "a decision is gated against the caller's schema path after the run",
        "persona_review/cli.py",
        r"^        schema_path=schema_copy,$",
        "        schema_path=Path(args.schema),",
        suite="process",
        selector="TestDecideMode and shown",
    ),
    Mutation(
        "a decision's deadline is not capped",
        "persona_review/cli.py",
        r"    capped = dataclasses\.replace\("
        r"settings, hard_secs=decide\.hard_secs\(settings\.hard_secs\)\)",
        "    capped = settings",
        suite="process",
        selector="TestDecideMode and capped",
    ),
]


@dataclass(frozen=True)
class Run:
    """What happened when the scratch suite ran."""

    code: int
    output: str

    @property
    def executed_tests(self) -> bool:
        """pytest collected tests and reached a verdict on them.

        Read from the exit STATUS, not from the output text. pytest documents 0 as "all
        passed" and 1 as "tests failed"; every other code is the suite failing to judge
        anything — 2 interrupted, 3 internal error, 4 usage error, 5 nothing collected. A
        mutation that produces one of those must not be counted as a guard firing, which is
        precisely the lie this file exists to catch.
        """
        return self.code in (0, 1)

    @property
    def passed(self) -> bool:
        return self.code == 0


SUITE_FILE = {"unit": "test_unit.py", "process": "test_process.py"}

# Generous: a mutation that disables a watchdog makes that watchdog's own tests wait out
# their own timeouts, which is the slowest legitimate case here and lands around 90s.
RUN_TIMEOUT_SECS = 300.0

# Not a pytest status. pytest uses 0-5, so this cannot be mistaken for one, and
# `executed_tests` (which admits only 0 and 1) classifies it as proving nothing.
TIMED_OUT = -1

# The process tier is bounded by wall clock, not CPU: nearly all of it is spent waiting for
# stub runners to sleep. The mutations are fully independent — separate scratch trees,
# separate temp dirs, separate processes — so running them concurrently turns the sum of
# their timeouts into the slowest single one. Four at a time, because each spawns a pytest
# that itself spawns review subprocesses that fork helpers.
PROCESS_WORKERS = 4


def _scratch_tree(tmp: Path, suite: str = "unit") -> Path:
    """A runnable copy of the package and one of its suites.

    The suite bootstraps its import with `Path(__file__).resolve().parent.parent`, so it
    MUST sit at `<root>/tests/<file>` for that to land on the scratch tree. Copying it
    flat to `<root>/test_unit.py` pointed the bootstrap one directory too high, every run
    died with ModuleNotFoundError, and every mutation was recorded as killed — the harness
    built to catch guards that cannot fail could not itself fail.
    """
    # The LIBRARY comes from PACKAGE_ROOT (the built package under the flake checks); the
    # SUITE always comes from the source tree, because the package does not ship its tests.
    shutil.copytree(PACKAGE_ROOT / "persona_review", tmp / "persona_review")
    (tmp / "tests").mkdir()
    name = SUITE_FILE[suite]
    shutil.copy(SRC / "tests" / name, tmp / "tests" / name)
    # The source may be a read-only Nix store path, and copytree preserves mode.
    for path in tmp.rglob("*"):
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    return tmp


def _run_suite(root: Path, suite: str = "unit", selector: str = "") -> Run:
    if suite == "unit":
        # A closed environment: the unit suite touches no binary, so nothing needs to leak in.
        env = {"PATH": "/usr/bin:/bin", "HOME": str(root)}
        # Inherited so `-m pytest` resolves the same pytest this harness is running under;
        # the scratch tree deliberately carries no pyproject.toml, so nothing else supplies it.
        for passthrough in ("PYTHONPATH", "VIRTUAL_ENV"):
            if passthrough in os.environ:
                env[passthrough] = os.environ[passthrough]
    else:
        # The process suite builds its own restricted PATH for every review it launches, and
        # symlinks a real `git` into its stub directory — so it needs to find one here. It
        # never reaches a real `grok` or `codex`: the PATH it hands each subprocess contains
        # only its stubs, which is what stops a unit test starting a billed model run.
        env = {**os.environ, "HOME": str(root)}
        env.pop("PERSONA_REVIEW_BIN", None)  # drive the local shim, not an installed build

    argv = [
        sys.executable,
        "-m",
        "pytest",
        f"tests/{SUITE_FILE[suite]}",
        "-q",
        "--no-header",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:cov",
    ]
    # -x only for the unit tier. In the process tier a selector picks a handful of tests and
    # the run is short, while stopping at the first failure would hide which of them died.
    if suite == "unit":
        # -x only for the unit tier: it runs the whole suite, and the first failure is a
        # kill. The process tier already runs a handful of selected tests.
        argv.append("-x")
    if selector:
        argv += ["-k", selector]
    # No PYTHONSAFEPATH here. The scratch tree is ours, not a repository under review, and
    # dropping sys.path[0] is what broke the import bootstrap.
    #
    # The timeout is reported as its own outcome rather than raised. Disabling a watchdog
    # makes that watchdog's own tests run to THEIR timeouts, so slowness here is expected;
    # what must not happen is a hang being silently counted either way. A run that does not
    # finish is neither a kill nor a survivor — it is a probe nobody can conclude from.
    try:
        proc = subprocess.run(
            argv, cwd=root, capture_output=True, env=env, check=False, timeout=RUN_TIMEOUT_SECS
        )
    except subprocess.TimeoutExpired:
        return Run(TIMED_OUT, f"the scratch suite did not finish within {RUN_TIMEOUT_SECS}s")
    return Run(proc.returncode, (proc.stdout + proc.stderr).decode("utf-8", "replace"))


# The files a pull request changed, as a JSON list of repository paths. CI sets it on pull
# requests only; unset, empty or malformed runs every entry, so a selection that could not be
# computed never narrows the suite.
CHANGED_ENV = "PERSONA_MUTATION_CHANGED"

# A change to any of these can alter what every entry proves, so it runs them all.
HARNESS_FILES = frozenset(
    {
        "tests/test_mutations.py",
        "flake.nix",
        "flake.lock",
        "pyproject.toml",
        ".github/workflows/check.yml",
    }
)


def _changed_files(changed: str) -> set[str] | None:
    """The paths in a change set, or None when it is not a non-empty JSON list of strings."""
    try:
        decoded: object = json.loads(changed)
    except ValueError:
        return None
    if not isinstance(decoded, list) or not decoded:
        return None
    items = cast(list[object], decoded)
    names = {name for name in items if isinstance(name, str)}
    return names if all(isinstance(name, str) for name in items) else None


def select(mutations: list[Mutation], changed: str | None) -> tuple[list[Mutation], str]:
    """The entries a change set runs, and one line saying why.

    An entry runs when its target file changed, or when the suite expected to kill it
    changed: a deleted or weakened test lets a mutation survive without its target moving.
    """
    everything = list(mutations)
    every = f"all {len(everything)} mutations"
    if not changed:
        return everything, f"{every}: no change set given"
    names = _changed_files(changed)
    if names is None:
        return everything, f"{every}: the change set is not a non-empty JSON list of paths"
    harness = sorted(HARNESS_FILES & names)
    if harness:
        return everything, f"{every}: the harness changed ({', '.join(harness)})"
    suites = {suite for suite, name in SUITE_FILE.items() if f"tests/{name}" in names}
    chosen = [m for m in everything if m.path in names or m.suite in suites]
    if not chosen:
        return chosen, "no mutations: the change touches no mutated file and no suite"
    targets = {m.path for m in chosen if m.path in names}
    targets |= {f"tests/{SUITE_FILE[suite]}" for suite in suites}
    return chosen, f"{len(chosen)} of {len(everything)} mutations, for {', '.join(sorted(targets))}"


SELECTED, SELECTION = select(MUTATIONS, os.environ.get(CHANGED_ENV))


class TestGuardsCanFail:
    def test_the_scratch_suite_runs_before_any_mutation_is_believed(self):
        """The control. Without it every 'kill' could be an import error.

        This is not ceremony: the first version of this harness failed exactly here and
        reported 23 kills that were all ModuleNotFoundError.
        """
        with tempfile.TemporaryDirectory() as tmp:
            control = _run_suite(_scratch_tree(Path(tmp)))
        assert control.passed, (
            "the unmutated scratch suite does not pass, so no kill below means anything:\n"
            + control.output[-2000:]
        )

    @staticmethod
    def _verdict(mutation: Mutation, suite: str) -> tuple[str, str] | None:
        """Revert one fix and classify the result. Returns (kind, detail) or None for a kill."""
        with tempfile.TemporaryDirectory() as tmp:
            root = _scratch_tree(Path(tmp), suite)
            target = root / mutation.path
            text = target.read_text(encoding="utf-8")
            # COUNT FIRST, with findall. `subn(..., count=1)` can never report more than one,
            # so the "exactly once" rule this file claims to enforce was never enforced at
            # all: a pattern matching five places substituted the first and reported 1.
            #
            # That is not hypothetical. The `start_new_session=True` probe matched the
            # DOCSTRING three dozen lines above the code, mutated a sentence, changed no
            # behavior, and was duly reported as a surviving guard. The finding was a
            # harness defect wearing the costume of a code defect.
            matches = len(re.findall(mutation.pattern, text, flags=re.M))
            if matches != 1:
                # A probe that stopped matching reports a false "killed"; one that matches
                # several places mutates whichever came first. Both are the same class of lie
                # this whole file exists to catch.
                return (
                    "broken",
                    f"{mutation.name} (pattern matched {matches} times, want exactly 1)",
                )
            mutated = re.sub(mutation.pattern, mutation.replacement, text, count=1, flags=re.M)
            assert mutated != text, f"{mutation.name}: substitution changed nothing"
            target.write_text(mutated, encoding="utf-8")

            run = _run_suite(root, suite, mutation.selector)
            if run.code == 0:
                return ("survivor", mutation.name)
            if not run.executed_tests:
                # Non-zero, but the suite never reached a verdict — a syntax error, a broken
                # import, a selector matching nothing (pytest exits 5), or a timeout.
                # Counting any of those as a kill is how a harness flatters itself.
                return ("broken", f"{mutation.name} (suite reached no verdict: {run.code})")
            return None

    def _sweep(self, suite: str) -> tuple[list[str], list[str]]:
        """Revert each fix in this tier and report (survivors, broken)."""
        assert any(m.suite == suite for m in MUTATIONS), (
            f"no mutations in the {suite!r} tier, so this sweep proves nothing"
        )
        entries = [m for m in SELECTED if m.suite == suite]
        if not entries:
            pytest.skip(f"{suite} tier not selected; {SELECTION}")

        def verdict(mutation: Mutation) -> tuple[str, str] | None:
            """A named function, not a lambda: strict mode cannot infer a lambda's parameter."""
            return self._verdict(mutation, suite)

        if suite == "unit":
            results = [verdict(m) for m in entries]
        else:
            with ThreadPoolExecutor(max_workers=PROCESS_WORKERS) as pool:
                results = list(pool.map(verdict, entries))

        survivors = [d for kind, d in filter(None, results) if kind == "survivor"]
        broken = [d for kind, d in filter(None, results) if kind == "broken"]
        return survivors, broken

    def test_every_reverted_fix_kills_a_unit_test(self):
        survivors, broken = self._sweep("unit")
        assert broken == [], f"mutations that proved nothing: {broken}"
        assert survivors == [], (
            "the unit suite survived these reverted fixes, so nothing guards them: "
            + "; ".join(survivors)
        )

    def test_every_reverted_fix_kills_a_process_test(self):
        """cli.py and runner.py, which the unit suite cannot reach.

        Both are driven through subprocesses, so before this tier existed they had ZERO
        entries between them while the module docstring said their guards were "swept
        manually" — a claim, not a mechanism, in the one file whose entire job is to replace
        claims about coverage with checks.
        """
        survivors, broken = self._sweep("process")
        assert broken == [], f"mutations that proved nothing: {broken}"
        assert survivors == [], (
            "the process suite survived these reverted fixes, so nothing guards them: "
            + "; ".join(survivors)
        )

    def test_the_mutated_library_is_the_one_that_ships(self):
        """When the flake sets PERSONA_REVIEW_PKG, the built package must be what is mutated.

        Otherwise this harness proves the SOURCE tree's guards can fail while the unit and
        process checks run the built package — the same "tested a different copy from the one
        that ships" defect the unit check's own negative control exists to catch. The
        source-tree fallback is for a bare `pytest` in a checkout, and this makes it
        impossible for that fallback to be silently in force under CI.
        """
        declared = os.environ.get("PERSONA_REVIEW_PKG")
        if not declared:
            pytest.skip("no PERSONA_REVIEW_PKG; running against the source tree")
        assert Path(declared) == PACKAGE_ROOT
        assert (PACKAGE_ROOT / "persona_review" / "validate.py").is_file()
        assert PACKAGE_ROOT != SRC, "PERSONA_REVIEW_PKG points back at the source tree"

    def test_every_module_is_represented_or_explicitly_exempt(self):
        """No module may quietly have no entries.

        Four did: cli.py, runner.py, providers.py and flags.py. Three now have entries, and
        flags.py is listed in UNMUTATED_MODULES with a written reason. The point is that adding a
        module with guards and no entries fails HERE rather than going unnoticed for a
        release, which is how the first four accumulated.
        """
        covered = {m.path.split("/")[-1] for m in MUTATIONS}
        modules = {p.name for p in (PACKAGE_ROOT / "persona_review").glob("*.py")} - {"__init__.py"}
        unexplained = sorted(modules - covered - set(UNMUTATED_MODULES))
        assert unexplained == [], (
            f"modules with no mutation entry and no stated exemption: {unexplained}. "
            "Add an entry, or add the module to UNMUTATED_MODULES with the reason."
        )
        stale = sorted(set(UNMUTATED_MODULES) - modules)
        assert stale == [], f"UNMUTATED_MODULES names modules that no longer exist: {stale}"
        both = sorted(covered & set(UNMUTATED_MODULES))
        assert both == [], f"listed as exempt but also mutated: {both}"

    def test_a_mutation_that_merely_breaks_the_code_is_not_counted_as_a_kill(self):
        """The classifier's own control.

        A syntax error makes the suite exit non-zero without any guard firing. If that
        counted, a mutation table full of garbage would report a perfect score.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = _scratch_tree(Path(tmp))
            target = root / "persona_review/validate.py"
            target.write_text(target.read_text(encoding="utf-8") + "\nthis is not python(\n")
            run = _run_suite(root)
        assert run.code != 0, "a syntax error should stop the suite"
        assert not run.executed_tests, "a syntax error must not be classified as a kill"


class TestSelection:
    """Which entries a pull request's change set runs. Narrowing must fail closed."""

    def test_no_change_set_runs_everything(self):
        assert select(MUTATIONS, None)[0] == MUTATIONS
        assert select(MUTATIONS, "")[0] == MUTATIONS

    @pytest.mark.parametrize("changed", ["not json", '{"a": 1}', "[]", "[1, 2]", '"README.md"'])
    def test_a_change_set_that_cannot_be_read_runs_everything(self, changed: str):
        chosen, why = select(MUTATIONS, changed)
        assert chosen == MUTATIONS, why

    @pytest.mark.parametrize("harness", sorted(HARNESS_FILES))
    def test_a_harness_change_runs_everything(self, harness: str):
        chosen, why = select(MUTATIONS, json.dumps(["README.md", harness]))
        assert chosen == MUTATIONS
        assert harness in why

    def test_a_change_to_no_mutated_file_runs_none_and_says_so(self):
        chosen, why = select(MUTATIONS, json.dumps(["README.md", "persona_review/flags.py"]))
        assert chosen == []
        assert why.startswith("no mutations")

    def test_a_target_change_runs_only_that_targets_entries(self):
        chosen, why = select(MUTATIONS, json.dumps(["persona_review/runner.py"]))
        assert chosen == [m for m in MUTATIONS if m.path == "persona_review/runner.py"]
        assert chosen, "runner.py has entries, so this case selects something"
        assert "persona_review/runner.py" in why

    @pytest.mark.parametrize("suite", sorted(SUITE_FILE))
    def test_a_suite_change_runs_every_entry_that_suite_must_kill(self, suite: str):
        chosen, _ = select(MUTATIONS, json.dumps([f"tests/{SUITE_FILE[suite]}"]))
        assert chosen == [m for m in MUTATIONS if m.suite == suite]

    def test_every_target_is_a_repository_path(self):
        # A path the diff can never name would make its entry unselectable on a pull request.
        missing = sorted({m.path for m in MUTATIONS if not (SRC / m.path).is_file()})
        assert missing == []


if __name__ == "__main__":
    print(f"mutation selection: {SELECTION}")
