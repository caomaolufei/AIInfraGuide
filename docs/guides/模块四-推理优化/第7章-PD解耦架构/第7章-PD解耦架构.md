---
title: "第7章：Prefill/Decode 解耦架构"
description: "理解 P/D 混合 Batching 的问题、DistServe/Splitwise 等解耦方案、KV Cache 传输、Goodput 与 SLO 感知调度，并在 vLLM 上用 NixlConnector 部署和测量"
pubDate: 2026-04-16
updatedDate: 2026-12-19
category: "inference-optimization"
order: 36
tags: ["P/D解耦", "DistServe", "Splitwise", "KV Cache传输", "Goodput", "SLO"]
---

## 📖 本章简介

大模型推理包含两个性格截然相反的阶段：Prefill 一次吞下整段 Prompt，是典型的**算力受限**；Decode 每步只吐出 1 个 Token，是典型的**显存带宽受限**。把这两类任务硬塞在同一组 GPU 上合并运行，不仅会在同一步前向里彼此拖慢，还会强迫两边共用同一套并行策略与硬件配置。**P/D 解耦（Prefill/Decode Disaggregation）**把这两个阶段拆到不同的 GPU 集群上各自优化；相应付出的代价，则是必须在两组 GPU 之间高速搬运 KV Cache，并多出一层跨实例路由与实例配比难题。

本章沿着"为什么拆、怎么拆、怎么搬、以什么为目标、拆完的代价、怎么落地"六步逐层展开：

- **病根剖析（7.1 节）**：用算术强度与屋脊点解释两阶段争夺的资源差异，结合 DistServe 实测与成本模型量化干扰幅度——在 13B 模型上混入一个 1024 Token 的 Prefill 会把小 Batch Decode 单步从约 10 ms 拖到 120 ms；vLLM 官方博客实测合并部署的 P99 ITL 在 0.4 req/s 时飙到 169 ms，而 P/D 解耦稳在 29 ms。
- **架构设计（7.2 节）**：横向剖析四条代表性路线——DistServe（OSDI'24）以每卡 Goodput 为目标分阶段搜索并行与放置；Splitwise（ISCA'24）按阶段划分异构 GPU 机器池；TaiChi 在聚合与解耦之间连续调节；MLC Microserving 通过细粒度 API 把编排权交给可编程路由器。
- **KV 传输（7.3 节）**：定量估算 KV 数据量与网络带宽需求，对比串行与逐层、推送与拉取，并深入 vLLM v0.32.0 的 KV Connector 双侧接口与 NixlConnector 的握手、租约心跳和异构 TP 支持。
- **目标与调度（7.4 节）**：厘清每卡 Goodput 的精确定义与 `vllm bench --goodput` 的区别，讲清不同业务的 SLO 设定，以及路由、条件解耦、实例内排序和扩缩容等 SLO 感知调度手段。
- **代价与配比（7.5 节）**：系统盘点解耦引入的新增工程挑战，推导 $x$P$y$D 配比与每卡 Goodput 的关系，并给出从单实例容量估算配比以及判断何时该用、何时不该用的依据。
- **实战对照（7.6 节）**：在 vLLM 上搭建合并部署与 1P1D 解耦两组对照，先验通 NIXL 传输路径，再通过双客户端实验量化干扰、扫速率比拼 Goodput，并从实测数据反推最优配比。

## 📑 本章小节

- [**7.1 混合 Batching 的问题**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/71-混合batching的问题/)：算术强度与屋脊点、DistServe 的干扰测量、成本模型、尾延迟、Chunked Prefill 的局限与资源耦合
- [**7.2 解耦架构设计**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/72-解耦架构设计/)：DistServe 的 M/D/1 分析与放置算法、Splitwise 的机器池、TaiChi 的延迟转移、Microserving 的三个 API
- [**7.3 KV Cache 传输与 Connector**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/73-kv-cache传输与connector/)：KV 数据量与带宽、逐层与串行、推送与拉取、vLLM KV Connector 接口、NixlConnector 与其他 Connector
- [**7.4 Goodput 与 SLO 感知调度**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/74-goodput与slo感知调度/)：每卡 Goodput 定义、`vllm bench --goodput`、SLO 的设定、SLO 感知调度、Goodput 的测量流程
- [**7.5 解耦架构的挑战与配比**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/75-解耦架构的挑战与配比/)：新增的系统问题、$x$P$y$D 配比公式、从单实例容量估算配比、动态调整与适用场景
- [**7.6 vLLM Disaggregated Prefill 实战**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第7章-pd解耦架构/76-vllm-disaggregated-prefill实战/)：环境与传输路径检查、1P1D 部署、双客户端干扰实验、Goodput 对比与配比推导
