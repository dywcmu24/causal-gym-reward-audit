from pydantic import ValidationError

import verifiers.v1 as vf
from causal_gym.contracts import ANSWER_SCHEMAS


class CausalGymState(vf.State):
    family: str | None = None
    answer: dict[str, object] | None = None


class CausalGymToolset(vf.Toolset[vf.ToolsetConfig, CausalGymState]):
    TOOL_PREFIX = None

    @vf.tool
    def submit_answer(self, answer_json: str) -> str:
        """Submit the final answer as JSON matching the current task family."""
        if self.state.answer is not None:
            return "Answer already submitted."
        if self.state.family not in ANSWER_SCHEMAS:
            return "Task family is not initialized."
        try:
            answer = ANSWER_SCHEMAS[self.state.family].model_validate_json(answer_json)
        except ValidationError as error:
            return "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'answer'}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            )
        self.state.answer = answer.model_dump()
        return "Answer submitted."


if __name__ == "__main__":
    CausalGymToolset.run()
