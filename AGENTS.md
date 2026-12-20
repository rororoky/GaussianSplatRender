# Agent 指南：GaussianSplatRender

运行在 Apple Vision Pro 上的原生 visionOS Swift Package：用 Compositor Services + Metal 渲染高斯泼溅与通用 Mesh/后处理/特效，不依赖 RealityKit。Swift 6.4（Package 当前 Swift 5 language mode），visionOS 26+ SDK，Xcode 27.x。

两个独立仓库：本仓库与 `../VisionSplatAR`（消费本包的 App）；涉及两边时分别提交、分别验证。

## 先读什么

- **改渲染编排、公共 API、Effect、GPU 热路径、并发/输入安全，或做结构重构前**：读 [`CODING_STANDARDS.md`](CODING_STANDARDS.md)（评审也按它检查）；模块布局与公开接口契约见 `README.md` 的 Module layout / Public interface / Upgrade contract。
- **构建、单元测试、App Release 校验、完成定义、文档与提交**：读 [`docs/agents/verification.md`](docs/agents/verification.md)。
- **GMSL Mesh 层二进制格式/生成契约**：`docs/mesh-layer-format.md`。
- **项目文档**：`README.md`、`docs/`，以及 Obsidian Vault `~/Documents/Notes/Obsidian/`（本包笔记：`Projects/Metal Gaussian Splatting Render.md` 及受影响的 Theory 笔记）。**代码合并（merge）后必须在同一次任务内更新对应 Obsidian 文档并同步 `Home.md` 索引，未更新视为未完成。** 用 vault 工具维护，保持 evergreen：只沉淀可复用知识、操作方法与工具，不写一次性/试验性数据或流水账；Projects 记录具体项目的实现方法、代码结构与整体架构，Theory 记录可复用的领域通用知识（数学、图形学、visionOS、Metal 等）；复杂概念配 SVG；笔记间维护 `相关笔记` 双向链接。

## 硬边界

- 不生成 App 内嵌 AI、Foundation Models、App Intents 代码——AI Agent 只辅助开发。
- `GaussianSplatCore` 保持 `package` 可见且只依赖 Foundation/Metal/simd/zlib；不得引入 Compositor Services、ARKit、SwiftUI/UIKit、App 状态、`CommandLine.arguments` 或全局单例。
- 公共 API 统一 `GaussianSplat*` 前缀，依赖方向只能是 App → `GaussianSplatRender` → `GaussianSplatCore`；未明确要求 breaking change 时保持 0.5 API 源码兼容。
- 库内不读 `CommandLine.arguments`；不新增全局可变单例/全局文件 I/O（diagnostics/logging/HUD 按 session 注入，默认 no-op）。
- 行为不变重构与功能/性能改动分开提交；未经验证的默认行为（RAD/PLY、排序、depth proxy、foveation、progressive portal 等）不改默认，改动必须说明影响并验证。
- 不凭记忆猜 Apple API：Compositor Services / Metal / ARKit 用法先读官方模板、SDK 头文件或官方文档。
- 临时调试开关、回读探针、实验性分支在确认后清理。

## 常用入口

- 构建/测试/完成定义：`docs/agents/verification.md`
- 编码与评审标准：`CODING_STANDARDS.md`
- 公开 API/升级契约：`README.md`
- GMSL 格式：`docs/mesh-layer-format.md`
