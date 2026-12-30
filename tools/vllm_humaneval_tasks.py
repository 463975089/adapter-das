# SPDX-License-Identifier: Apache-2.0
"""HumanEval cohorts shared by the host grader and the vLLM report checks."""

DEFAULT_TASK_COUNT = 32
TASK_COUNTS = (DEFAULT_TASK_COUNT, 64)


def task_ids(count):
    # Select the expected cohort before grading, never infer it from the responses.
    if type(count) is not int or count not in TASK_COUNTS:
        raise ValueError(f"Expected a HumanEval task count in {TASK_COUNTS}")
    return tuple(f"HumanEval/{i}" for i in range(count))
