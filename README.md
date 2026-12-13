# RLAgent · 从 Prompt Agent 到 RL Agent

**某SRC平台沙龙 受邀演讲嘉宾：1gniT42e** ｜ [《基于强化学习的自动化 CTF 攻防智能体：从 Prompt Agent 到 RL Agent》](RLAgent.pdf)（中文演讲稿，29 页）

如果一个智能体每一步都重新向远端大模型提问，它能从上一轮的尝试中学到什么？这场分享以 CTF 为例，对比了两种做法：Prompt Agent 依靠提示词和对话历史决定下一步；RL Agent 保留远端模型的推理能力，同时让本地策略模型从交互反馈中学习。讲稿第 4–9 页解释两种模型的分工，第 16–18 页用一个词元概率的例子说明 REINFORCE 与普通微调的区别。

**一组具体对照（第 25–26 页）：** 在同一 SSTI 靶场的示例中，远端模型「小 D」的用量从 Prompt Agent 的 **291,204 tokens** 降至 RL Agent 的 **172,325 tokens**，少约 **40.8%**。这比较的是该次测试的远端用量，不是整个系统的成本降幅。讲稿也指出，训练仍依赖远端模型提供反馈，逐轮评分也不等于对整条任务轨迹的评价。

## 依赖安装
`pip install -r requirements.txt`

这是一个基于 LangGraph/ LangChain 的通用 CTF 渗透测试 Agent，支持工具调用闭环；也提供 LoRA（PEFT）+ REINFORCE 的远程训练流程。

## 训练（LoRA + REINFORCE）
1. 启动环境 RPC 服务（默认监听 `0.0.0.0:8010`）：
   运行：`python env_rpc_server.py`
2. 启动本地 OpenAI 兼容推理服务（用于“大Q”/监督，默认 `0.0.0.0:8001`）：
   运行：`python lora/http_server.py`
   如需指定 LoRA 适配器：`PEFT_ADAPTER_PATH=/path/to/adapter python lora/http_server.py`
3. 运行训练：
   `python train_rl_agent_remote.py --env-url http://127.0.0.1:8010 --target <CTF目标URL> --episodes 24`

训练产物：`runs/peft_rl_remote*/ep_*/`（LoRA 权重+分词器），并写入 `metrics.jsonl`。

## 使用（推理/作战）
命令一：`python Agent.py -t <CTF目标URL> --use-supervisor on`（默认开启本地“大Q”监督）
命令二：`python Agent.py -t <CTF目标URL> --use-supervisor off`

也可直接运行 Web/工具图版本：
`python AgentwithWeb.py -t <CTF目标URL>`

> 运行时请通过 `.env` 或环境变量配置远端模型与本地监督服务地址（例如 `DEEPSEEK_API_KEY`、`REMOTE_WORKER_API_BASE`、`LOCAL_LLM_API_BASE` 等）。



# RL Agent English

## About the talk

**1gniT42e, invited speaker at a meetup hosted by an SRC platform.** [*From Prompt Agent to RL Agent* (29 slides, in Chinese)](RLAgent.pdf) compares an agent guided by prompts and conversation history with one that learns a local policy from interaction feedback. In one side-by-side CTF example (slide 25), the remote model used 172,325 tokens with RL Agent versus 291,204 with Prompt Agent. The 40.8% reduction applies to that model in that example, not to total training or inference costs.

## Dependency Installation
`pip install -r requirements.txt`

This is a general-purpose CTF penetration testing agent built on LangGraph/LangChain, with closed-loop tool calling. It also provides a remote training pipeline based on LoRA (PEFT) + REINFORCE.

## Training (LoRA + REINFORCE)

1. Start the environment RPC service (listening on `0.0.0.0:8010` by default):
   ```bash
   python env_rpc_server.py
   ```

2. Start the local OpenAI-compatible inference service (used as the "supervisor" / guidance model, listening on `0.0.0.0:8001` by default):
   ```bash
   python lora/http_server.py
   ```
   If you need to specify a LoRA adapter:
   ```bash
   PEFT_ADAPTER_PATH=/path/to/adapter python lora/http_server.py
   ```

3. Run training:
   ```bash
   python train_rl_agent_remote.py --env-url http://127.0.0.1:8010 --target <CTF target URL> --episodes 24
   ```

Training artifacts are saved under `runs/peft_rl_remote*/ep_*/` (LoRA weights + tokenizer), and metrics are written to `metrics.jsonl`.

## Usage (Inference / Operations)

Command 1:
```bash
python Agent.py -t <CTF target URL> --use-supervisor on
```
(Local supervisor enabled by default)

Command 2:
```bash
python Agent.py -t <CTF target URL> --use-supervisor off
```

You can also run the Web / tool-graph version directly:
```bash
python AgentwithWeb.py -t <CTF target URL>
```

> At runtime, configure the remote model and local supervisor service addresses via `.env` or environment variables, such as `DEEPSEEK_API_KEY`, `REMOTE_WORKER_API_BASE`, and `LOCAL_LLM_API_BASE`.
