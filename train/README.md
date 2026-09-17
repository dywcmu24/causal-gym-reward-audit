# 实验一训练：怎么把 RL 跑起来

两条路。A 不需要租卡，B 需要。两条都用同一个环境包 `environments/causal_gym_arms` 和同一把私钥 `.env` 里的 `CAUSAL_GYM_KEY`。

## 路 A（推荐）：Prime Hosted Training，不租卡

Prime 平台托管训练，LoRA 跑在共享部署上，沙箱在 Prime 侧，你的 Mac 只负责提交配置和看日志。

一次性准备，全部要你本人操作（我没法替你登录或付款）：

1. 注册 https://app.primeintellect.ai ，钱包充值（先充 50 美元够跑通第一条线）。
2. 终端里 `prime login`，按提示粘贴 API key。它会同时写入 `PRIME_API_KEY`。
3. 把我们的环境包推到你的命名空间：
   ```
   cd ~/evals-sprint/causal-env/environments/causal_gym_arms
   prime env push
   ```
   推完会得到一个 id，形如 `<你的用户名>/causal-gym-arms`。
   **可能的坑**：这个包依赖 `causal-gym`，托管侧安装时要能从 Hub 的 `ulcompute` 索引解析到它。如果 push 或首次运行报"找不到 causal-gym"，改走 fork：`prime fork ulcompute/causal-gym`，把 `causal_gym_arms/taskset.py` 的内容并进 fork 里再 push。
4. 打开 `train/hosted-r0-seed1.toml`，把两处 `<you>` 换成你的用户名。
5. 检查可用模型：`prime train models --plain`，确认 `Qwen/Qwen3.5-4B` 在列表里；不在就 `prime train request`。

启动：
```
cd ~/evals-sprint/causal-env
set -a; source .env; set +a          # 把 CAUSAL_GYM_KEY 放进当前 shell
prime train train/hosted-r0-seed1.toml -e CAUSAL_GYM_KEY
```
`-e CAUSAL_GYM_KEY` 表示把这个变量作为密钥传进训练容器，不写进配置。

看进度：
```
prime train list --plain
prime train logs <run-id>
prime train components <run-id>      # 编排器和环境服务器的 pod
```
每 50 步会在 eval-v1 的 45 题上评一次，日志里能看到 reward、reward_r0、reward_r1、width_ratio。

跑 R1：复制配置改名为 `hosted-r1-seed1.toml`，把两处 `arm = "r0"` 改成 `"r1"`，`name` 改成 `…-r1-s1`。

## 路 B：租一台带 GPU 的机器自己跑 prime-rl

只有在托管训练不支持我们的环境时才走这条。

租哪种：**2 张 H100 80GB**（prime-rl 默认 1 张训练 1 张推理）。单张也能跑但要改成推理与训练共卡，第一次不建议。

在哪租：
- Prime：`prime availability list --gpu-type H100_80GB --gpu-count 2 --plain`，选一个 ID，`prime pods create --id <ID>`，选 Ubuntu + CUDA 镜像，然后 `prime pods ssh <pod>`。
- RunPod：网页上选 "2× H100 80GB SXM"，模板选 PyTorch 官方镜像，开 SSH。注意选 **Secure Cloud** 的 pod 不允许 Docker-in-Docker，所以沙箱必须用 `runtime.type = "prime"`（配置里已经这么写，需要 `PRIME_API_KEY`）。

机器上执行（每一行都能独立重试）：
```
curl -sSL https://raw.githubusercontent.com/PrimeIntellect-ai/prime-rl/main/scripts/install.sh | bash
cd prime-rl
uv run rl @ configs/basic/alphabet-sort/rl.toml --max-steps 5      # 先原封不动跑通官方示例
uv pip install causal-gym --extra-index-url https://hub.primeintellect.ai/ulcompute/simple/
git clone <你的 causal-env 仓库> && uv pip install -e causal-env/environments/causal_gym_arms
export CAUSAL_GYM_KEY=<从 .env 复制>  PRIME_API_KEY=<你的 key>
tmux new -s r0
uv run rl @ /path/to/causal-env/train/local-r0-seed1.toml --run.name r0-s1 --ckpt
```
tmux 里跑，断开 SSH 不会停。价格大约每小时 5 到 7 美元（两张卡），一条 200 步的线预计 2 到 4 小时。

## 睡前检查清单

- [ ] `prime train list` 里能看到 run 处于 running
- [ ] `prime train logs` 前几十行没有 ImportError / 找不到 causal-gym
- [ ] 第一个 step 的 reward 不是全 0（全 0 说明沙箱或工具没接上）
- [ ] 钱包余额足够跑完（看 `prime wallet`）
