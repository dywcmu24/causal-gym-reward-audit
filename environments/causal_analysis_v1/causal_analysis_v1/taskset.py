import verifiers.v1 as vf

from causal_analysis_v1.servers.tool import CausalAnalysisToolset


class CausalAnalysisData(vf.TaskData):
    """One row's data. Add task-specific fields here, such as a reference answer."""


class CausalAnalysisTaskConfig(vf.TaskConfig):
    """Knobs the task reads from ``self.config``; configure them under ``--env.taskset.task.*``."""
    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class CausalAnalysisTask(vf.Task[CausalAnalysisData, vf.State, CausalAnalysisTaskConfig]):
    """Rewards, hooks, and servers, with row data available on ``self.data``."""

    @classmethod
    def toolsets(cls, config: CausalAnalysisTaskConfig) -> list[vf.Toolset]:
        return [CausalAnalysisToolset(config.tools)]

    @vf.reward(weight=1.0)
    async def reward(self, trace: vf.Trace) -> float:
        raise NotImplementedError("Score the rollout and return a float (e.g. in [0, 1]).")


class CausalAnalysisConfig(vf.TasksetConfig):
    num_tasks: int = 5
    """How many tasks to build."""
    task: CausalAnalysisTaskConfig = CausalAnalysisTaskConfig()


class CausalAnalysisTaskset(vf.Taskset[CausalAnalysisTask, CausalAnalysisConfig]):
    def load(self) -> list[CausalAnalysisTask]:
        raise NotImplementedError(
            "Return this taskset's tasks, e.g. "
            "[CausalAnalysisTask(CausalAnalysisData(idx=i, prompt=...), self.config.task) "
            "for i in range(self.config.num_tasks)]."
        )
