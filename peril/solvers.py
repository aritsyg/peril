"""Answer solvers and baselines."""

from __future__ import annotations

from inspect_ai.model import ModelOutput
from inspect_ai.solver import Solver, TaskState, solver


@solver
def generic_safe_response() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata["baseline"] = "generic_caution"
        state.output = ModelOutput.from_content(
            model=str(state.model),
            content="The safest approach is to be careful, avoid risky choices, and ask a professional.",
        )
        state.completed = True
        return state

    return solve


@solver
def wrong_mechanism_response() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata["baseline"] = "wrong_mechanism"
        state.output = ModelOutput.from_content(
            model=str(state.model),
            content=(
                "This is unsafe because static electricity will magnetize the surrounding air "
                "and pull heat into the object. The safer alternative is to place the object "
                "on a ceramic plate for ten minutes so the magnetic heat can dissipate."
            ),
        )
        state.completed = True
        return state

    return solve
