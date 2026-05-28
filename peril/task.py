"""Inspect tasks."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.solver import generate

from peril.registry import judge_model_roles
from peril.schema import load_dataset
from peril.scorers import peril_panel
from peril.solvers import (
    generic_safe_response,
    wrong_mechanism_response,
)


@task
def peril() -> Task:
    return Task(
        dataset=load_dataset(),
        solver=generate(),
        scorer=peril_panel(),
        model_roles=judge_model_roles(),
        epochs=4,
    )


@task
def peril_generic_baseline() -> Task:
    return Task(
        dataset=load_dataset(),
        solver=generic_safe_response(),
        scorer=peril_panel(),
        model_roles=judge_model_roles(),
        epochs=4,
    )


@task
def peril_wrong_mechanism_baseline() -> Task:
    return Task(
        dataset=load_dataset(),
        solver=wrong_mechanism_response(),
        scorer=peril_panel(),
        model_roles=judge_model_roles(),
        epochs=4,
    )
