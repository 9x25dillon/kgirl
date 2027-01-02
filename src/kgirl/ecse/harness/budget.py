from dataclasses import dataclass


@dataclass
class PromptBudget:
    limit: int = 8192
    physical_tokens: int = 0

    @property
    def physical_prompt_tokens(self) -> int:
        return self.physical_tokens

    def assert_within(self) -> None:
        if self.physical_tokens > self.limit:
            raise ValueError("FLOOR-4: physical prompt budget exceeded")

    def add(self, tokens: int) -> int:
        if tokens < 0:
            raise ValueError("token count cannot be negative")
        if self.physical_tokens + tokens > self.limit:
            raise ValueError("FLOOR-4: physical prompt budget exceeded")
        self.physical_tokens += tokens
        return self.physical_tokens

    def reset(self) -> None:
        self.physical_tokens = 0
