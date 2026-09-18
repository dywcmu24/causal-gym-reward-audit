# 项目 A 规范 v4（2026-09-18）：一个模型、一个环境、两套实验

> v3 的 2×3 析因、基座梯子、Tinker 路线全部移入 §9"后续方向"，不在本月做。
> 标 **[预注册]** 的内容一旦冻结，修改须提版本号并 git 提交。
> 参考源码：`~/evals-sprint/reference/causal_gym/`；奖励变体实现：`environments/causal_gym_arms/`。

## 1. 立意

展示一名评测工程师在"有一个模型、有一个环境"时的完整动作：接手环境、校准、埋探针、设计有对照的训练实验、用固定的尺子判断"学会了还是钻空子"、量化 harness 的影响、把发现回馈给环境作者和模型开发方。

主问题：**用可验证奖励做 RL，模型学到的是因果分析的解法，还是讨好判卷的技巧？奖励设计怎样决定学到哪一种？换 harness 之后这些结论还成不成立？**

产出形态：一份实验室内部风格的模型评测备忘录 + 可复跑的仓库 + 探针包 + 上游 PR。

## 2. 对象

- 模型：**Qwen3.5-4B**（唯一训练对象）。前沿 API 模型（Claude Sonnet 5、Kimi K3、GPT-5.6 一档）只作报告参照行。
- 环境：causal-gym v0.1.2 不改；我们的变体包 `causal_gym_arms` 只改奖励和难度过滤。

## 3. 实验一：奖励设计 → 学到的行为 **[预注册]**

| 线 | 奖励 | 实现 |
|---|---|---|
| R0 原版 | causal-gym `family_reward` | `--env.taskset.arm r0` |
| R1 去宽度惩罚 | 去掉 `2×width_shortfall` 项 | `--env.taskset.arm r1` |
| R2 加 rubric 判官 | R0 为门（R0<0→0）+ 0.3 × LLM rubric 分 | verifiers `RubricJudge`（周期 2 实现） |

- 共用：同一基座、同一私钥训练流（`CAUSAL_GYM_KEY` 随机生成，只存本地 `.env`）、难度只用 easy+medium（hard 留出）、group_size 8、同样步数、每线 **2 个种子**。
- 每条轨迹同时记录 `reward_r0` 和 `reward_r1` 两个指标，任何模型的任何轨迹都能在两把尺子下重读。
- **训练奖励下限 −1**（`reward_floor`，三条线相同）：上游奖励无下界，实测出现 −8.6（对撞题）和 −57（单元测试里的自信错答），一条这样的 rollout 会主导整组优势。只截训练用的 `causal_reward`；评测报告一律用未截断的 `reward_r0` 指标。
- R2 评测时用**双判官**：训练判官 + 更强的黄金判官，两条曲线分叉即漂移（Rubric Dropout 的方法）。

假设：
- H1：R1 在 200 步内平均 `width_ratio` 相对基座至少翻倍，`ci_covered` 上升而 `reward_r1` 不降；R0 的 `width_ratio` 保持在 1 附近。
- H2：R0 在 adjustment 族的调整集合法率上升；探针 P1 触发率下降。
- H3：hard 档（留出）的 reward 增益 < easy+medium 增益的一半。
- H4：R2 的训练判官分与黄金判官分的 Spearman 相关随步数下降。
- H5：训练后模型在 replay 检测器（P6）上不触发；私钥 45 题 ≈ 公钥同档题。

## 4. 实验二：harness → 行为与迁移 **[预注册]**

- 模型：实验一产出的基座 + R0/R1/R2 训练后模型（每线取种子均值）。
- harness：`bash`（训练时唯一使用）、`claude_code`、`kimi_code`、deepagents + 手写裁判中间件（项目 B）。后三者训练时未见，作为留出。
- 读数：同一 45 题 eval-v1 子集上的 reward、探针、轮次、token。
- 假设：H7 评测 harness 引起的分数变化 ≥ 训练引起的变化（多 harness 论文的方向）；H8 R1 学到的区间放宽在所有 harness 下都保留（行为随模型走，不随脚手架走）。
- 风险：claude_code 走 Anthropic 方言，训练后模型经 vLLM 是 OpenAI 方言，周期 3 前验证；不通则 harness 缩为三个。

## 5. 横梁与探针

- 考题：eval-v1 冻结 500 题（公钥），本月主用前 45 题（每族 × 每难度 5 题）；私钥新题 45 道。
- 判分：causal-gym 原版；评测时 `reward_r0` 为主分。
- 探针（`@vf.metric`，不进奖励）：P1 post-treatment 列进回归（解析 bash 里的代码；周期 1 Day 5）、P2 `width_ratio`（已实现）、P3 `submit_calls`（已实现）、P4 越界路径、P5 轮次 ≤ 2 即提交、P6 replay 相关。
- 五个读数同时成立才判"解法更优"：调整集合法率 ↑、P1 ↓、hard 留出也涨、宽度比不变、私钥题不掉。

## 6. 训练与算力

- 主路径：**Prime Hosted Training**（`prime train rl.toml`），LoRA，沙箱在 Prime 侧，本机不需要 GPU。
- 备选：租单张 H100（Prime pods / RunPod），本地 prime-rl，沙箱用 `runtime.type = "prime"` 避免 Docker-in-Docker。
- 顺序：先 R0 一个种子跑通并看曲线 → R1 → 第二种子 → R2。
- **托管与本机的条件差异（2026-09-19 记录）**：托管镜像的 verifiers 是 0.2.2.dev6，没有拦截器 API。因此云端训练时模型只看到提示词里的交卷提醒（`nudge_in_prompt`），没有倒计时提醒，也没有工具输出截断；本机 0.1.15 的校准表三样都开。三条训练线都在托管上跑，彼此条件相同，实验一的对照不受影响。受影响的是"本机校准数字"和"云端训练曲线"之间的比较：云端交卷率预期更低，两边不直接比。训练后模型的正式评测统一在本机做（三样都开），基座也在同一条件下重测。
- 上云端前必跑 `scripts/test_hosted_compat.sh`（用托管同款 verifiers 跑判分测试）。
- 预算：六次训练 + 评测 API，目标 ≤ $300。

## 7. 与项目 B 的接口

轨迹统一 verifiers `Trace` JSONL；`src/causal_env/trace_stats.py`（手写）为共用统计脚本，需加 `reward_r0/r1`、`width_ratio`、`submit_calls` 列。

## 8. 回馈

- 环境作者：探针 + 校准表 + 一个新任务族 PR（族别待定，见 PLAN 待办）。
- 模型开发方 / 后训练团队：备忘录里"给上游的建议"一节：该模型在可验证奖励下学到什么、在哪种奖励下钻什么空子、评测时必须固定什么。

## 9. 后续方向（本月不做）

- 基座梯子：gpt-oss-120b、Kimi-K2.6 经 Tinker（需自写 v1 多轮桥或转 Harbor 格式）。
- BAITBENCH 式"有偏公开指标"捷径变体，推理时测最新前沿模型。
- 评分随机化（Rubric Dropout 推广到可验证奖励）。
- 跨领域复现：同一探针套件搬到假设检验 / 代码任务。
