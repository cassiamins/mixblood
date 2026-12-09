"""One lineage. Each call uses gpt-6-sol or gpt-6.1-sol at low, medium, or high.

The checklist, the four drafts, the merge, and the shape, materials, details, and detail-patch
rewrites run one step higher: they set each part's color and rebuild a small or simplified part.
Text read, the critique, the playbook rewrite, and every gate stay at low.
Four drafts — plain, proportions, silhouette, and layout — are cut to one module and merged once.
The critique's own notes are the merge notes. Five gated rewrites follow, one child each.
Then up to three rounds name the single worst issue in the current renders and fix that issue.
The same issue again raises the fix from gpt-6.1-sol medium to high, and the next read to gpt-6.1-sol high.
"""

from .pipeline import Draft, StagePlan, Step
from .prompts import PLAYBOOK

DETAIL = (" Before anything else, compare the reference photo with the current model for small visible details "
          "that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the "
          "overall shape, proportions, pose and colours as they are.")

SOL6 = "gpt-6-sol"
SOL = "gpt-6.1-sol"


def _step(model, effort, gate, *, focus=(), patch=False, nudge=""):
    return Step(rewrites=((model, effort),), focus=focus, patch=patch, info=("gate",), nudge=nudge, gate=gate)


ACTIVE_PLAN = StagePlan(
    drafts=(
        Draft(start="plain", model=SOL, effort="high"),
        Draft(start="proportions", model=SOL, effort="high"),
        Draft(start="silhouette", model=SOL, effort="high"),
        Draft(start="layout", model=SOL, effort="high"),
    ),
    steps=(
        _step(SOL, "high", (SOL6, "low"), focus=("shape",)),
        _step(SOL, "high", (SOL6, "low"), focus=("materials",)),
        _step(SOL, "low", (SOL6, "low"), nudge=PLAYBOOK),
        _step(SOL, "high", (SOL6, "low"), focus=("details",)),
        _step(SOL6, "high", (SOL6, "low"), patch=True, nudge=DETAIL),
    ),
    draft_keep=1,
    fill=0.999,
    render_cap=76,
    keep_dark=True,
    merge_call=(SOL, "medium"),
    text_read=(SOL6, "low"),
    text_check=(SOL6, "low"),
    checklist_call=(SOL6, "high"),
    critique_call=(SOL, "low"),
    repair_call=(SOL, "low"),
    issue_rounds=3,
    issue_ladder=(
        (SOL6, "low", SOL, "medium"),
        (SOL, "high", SOL, "high"),
        (SOL, "high", SOL, "high"),
    ),
)
