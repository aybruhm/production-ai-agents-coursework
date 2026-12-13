from typing import Literal

from pydantic import BaseModel, model_validator


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        """
        Require at least one problem and a fix when the verdict is RETRY.

        Returns:
            Review: The validated review.

        Exceptions:
            ValueError: If a RETRY has no problem or no fix.
        """
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self
