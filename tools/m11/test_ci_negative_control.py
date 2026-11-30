"""Temporary negative control for PR #68 — must never reach `main`.

The PR adds ``python3 -m unittest discover tools/m11 -v`` to the existing Rust CI
job. This module exists only to prove that the step is a gate and not an
ornament: discovery must import it, and its failure must turn the job red. It is
deleted by the commit that follows, so the final head of the PR contains the
workflow change alone.
"""

from __future__ import annotations

import unittest


class NegativeControl(unittest.TestCase):
    def test_ci_must_fail_while_this_file_exists(self) -> None:
        self.fail("negative control: the tools/m11 CI step must report this failure")


if __name__ == "__main__":
    unittest.main()
