# User protocol amendment v2 — exploration request cap

Effective immediately from the explicit user instruction on2026-10-10.
This amendment takes precedence over this campaign’s earlier per-task full-suite
acceptance requirements and performance schedules wherever they conflict with
the request cap. It does not change output correctness semantics.

- Each exploration, screening or intermediate verification round may issue at
  most20actual model requests TOTAL. Count warmups, repeated measurements,
  correctness calls, baseline calls, worker calls and supervisor calls together.
  Splitting a round into processes, scripts or batches does not reset its budget.
- Reuse the immutable542case original output corpus. Never recollect the full
  stock baseline or replace originals with an accepted candidate’s outputs.
- Exploration tasks must use a compiled small-sample protocol and a shared
  per-round request ledger. The supervisor must not invoke the542case gate for
  these tasks. CPU comparison of saved outputs and corruption controls may be
  repeated without model calls; actual inference always consumes the same cap.
- The complete542case suite is reserved for final independent delivery
  qualification of the selected best implementation. Preserve complete vectors,
  question/option order, normalization/finiteness, max/mean probability error,
  high-margin labels, per-language/type agreement and task-quality protections.
- Intermediate results are evidence on their declared small sample. They do not
  certify full-suite quality or final target delivery. Final qualification must
  remain independent and bind the exact selected source and frozen originals.
- Stop the currently running full stock qualification, preserve all partial
  evidence, and classify it as interrupted due to this user protocol change.
  Do not automatically restart or independently repeat that stock full run.
- Historical dispatched TASKs/compiled contracts stay immutable. New tasks bind
  this amendment and the new protocol. The12hour campaign deadline, single Metal
  lease, model/weights/precision/inputs and Astra/xhigh actor requirement remain.

User instruction (verbatim):

> 用户新指令：优化的时候，最多跑20条。立即将该明确授权写入 OBJECTIVE、PLAN 及后续任务合约，优先于原有每任务全量验收规则。探索、筛选和中间验证每轮最多20次实际模型请求（包含预热、重复测量和正确性请求，总计不超过20；不能分批绕过）。复用已冻结542条原版输出；禁止探索任务触发监督器重复542条验收。完整542条只保留最终最佳实现交付资格验证，不改变输出正确性语义。检查当前原版资格任务进度：若仍在全量采集，安全停止并保存部分证据为用户变更协议导致的中断；不要再启动原版全量复核。通过仓库合规的协议更新进入小样本MLX/MSL优化，保留最终独立验证。当前用户要求缩减探索开销，请尽快落实并记录新协议，不能仅回复计划。
