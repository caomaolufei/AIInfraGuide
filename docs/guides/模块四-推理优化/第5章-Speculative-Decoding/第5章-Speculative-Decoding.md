---
title: "第5章：Speculative Decoding"
description: "理解 Draft + Verify 与保分布采样，比较独立 Draft、N-gram/Suffix、Medusa/EAGLE/MTP，并掌握收益边界与 vLLM 对照实验"
pubDate: 2026-04-16
updatedDate: 2026-12-17
category: "inference-optimization"
order: 34
tags: ["Speculative Decoding", "投机解码", "Medusa", "EAGLE", "MTP", "N-gram"]
---

## 📖 本章简介

大模型在 Decode 阶段生成慢，核心原因在于每把几十 GB 权重完整读一遍，却只写出一个 Token。投机解码（Speculative Decoding）换了一种分工思路：先让便宜、轻量级的 Draft 快速写出一小段草稿，再让 Target 通过一次前向批量验收——猜对的部分直接保留，遇到第一个猜错的位置就由 Target 重新采样替换。只要验收与修正的规则设计正确，最终生成的概率分布就会和 Target 自己逐个生成时**完全一致**。

本章按照"为什么对、怎么猜、什么时候值、怎么测"四个递进问题展开：

- **核心原理（5.1 节）**：拆解一轮 Draft + Verify 的完整流程，推导接受概率与残差分布的无损证明，讲清 KV Cache 回退，并将常见验收规则按是否保分布整理成谱系。
- **草稿来源（5.2–5.3 节）**：先建立所有草稿来源的全景图，再分两节展开——5.2 节讲独立小模型、并行 Draft（PARD）以及基于历史复用的 N-gram 与 Suffix Decoding；5.3 节讲复用 Target 内部表示的 Medusa、EAGLE 系列、原生 MTP 与 DFlash，以及树状草稿背后的 Tree Attention。
- **收益边界（5.4 节）**：先统一接受率、平均接受长度与候选覆盖三个口径，再用"每轮提交多少 Token / 每轮花多久"建立性能账本，系统分析投机长度、并发、长上下文、动态调整、量化叠加与流式输出对真实收益的影响。
- **工程实战（5.5 节）**：汇总 vLLM 各投机方法的配置写法与版本差异，再基于同一个 Target 依次对比普通 Decode、N-gram、独立 Draft 与 EAGLE-3，同步采集接受指标、输出内容与延迟吞吐。

## 📑 本章小节

- [**5.1 投机解码核心原理：先猜一段，再让大模型验收**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第5章-speculative-decoding/51-投机解码核心原理/)：Draft + Verify 流程、保分布证明、one-hot Draft、首个拒绝、KV 回退，验收规则谱系（Block Verification、Typical Acceptance 等）
- [**5.2 Draft 模型与无模型方案：怎样便宜地猜得更准**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第5章-speculative-decoding/52-draft模型与无模型方案/)：草稿来源全景、独立小模型与 PARD 并行草稿、Tokenizer 兼容、N-gram/Suffix 与选型
- [**5.3 Medusa、EAGLE 与 MTP：复用大模型信息生成更好的草稿**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第5章-speculative-decoding/53-medusa与eagle/)：方法演进主线、Medusa 多头、Draft Tree 与 Tree Attention、EAGLE-1/2/3、DeepSeek-V3 MTP、DFlash，以及框架实现与论文的差异
- [**5.4 投机解码的收益边界：接受率高，为什么仍可能变慢**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第5章-speculative-decoding/54-收益边界与限制/)：接受指标口径、提交长度与轮耗时、投机长度的收益递减、并发与抢占、Dynamic SD 与 Adaptive Verification、量化与流式延迟
- [**5.5 vLLM 投机解码实战：配置、接受率与性能一起测**](https://caomaolufei.github.io/AIInfraGuide/inference/模块四-推理优化/第5章-speculative-decoding/55-vllm投机解码实战/)：配置速查与 v0.32–v0.34 版本差异，基线、N-gram、Draft、EAGLE-3 对照，逐请求接受指标与 Benchmark
