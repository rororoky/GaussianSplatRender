# Agent 指南：GaussianSplatRender

适用工具：Claude Code、OpenCode、Xcode 内置 Agents（读取仓库根目录 `AGENTS.md`）。

## 工程定位

`GaussianSplatRender` 是运行在 Apple Vision Pro 上的原生 visionOS Swift Package：基于 **Compositor Services + Metal** 渲染高斯泼溅，不依赖 RealityKit，并逐步承载 Mesh 层、后处理、特效等通用 Metal 渲染/计算能力。

- 语言：Swift 6.4（Package 当前使用 Swift 5 language mode），visionOS 26+ SDK，Xcode 27.x。
- 仓库：`~/Development/GaussianSplatRender`（独立 git 仓库）；消费它的 App 是 `../VisionSplatAR`（另一个独立仓库）。
- 文档：`README.md`、`docs/`，以及 Obsidian `~/Documents/Notes/Obsidian/Projects/Metal Gaussian Splatting Render.md`。
- **不生成 App 内嵌 AI、Foundation Models、App Intents 代码**——AI Agent 只辅助开发。

## 架构地图与边界

| 位置 | 职责 | 约束 |
|---|---|---|
| `Sources/GaussianSplatCore/` | 场景模型、RAD/PLY 加载、GPU 数据与缓冲、radix sort、LOD 流式、frame publisher、placement 数学、quality governor、diagnostics 核心 | 使用 `package` 访问级别。**不得依赖** Compositor Services、ARKit、SwiftUI/UIKit、App 专有状态、`CommandLine.arguments` 或全局单例；只依赖 Foundation/Metal/simd/zlib 等基础框架。 |
| `Sources/GaussianSplatRender/Public/` | App 可见的公开 API：`GaussianSplatScene`、`GaussianSplatRenderConfiguration`、`GaussianSplatSession`、`GaussianSplatViewerModel`、`GaussianSplatCompositorContent`、`GaussianSplatEffect`、navigation、stats、HUD、logging | 公共类型统一 `GaussianSplat*` 前缀；优先值语义、`Sendable`/`Equatable`、集中校验；不泄漏 Core 的内部类型给 App。 |
| `Sources/GaussianSplatRender/Rendering/` | Layer 配置、Metal pipeline/state 资源、render host、帧循环、placement controller、effect host、uniform 解析、frame encoder、shader | 渲染器只做**编排**；具体职责拆到协作者。新增阶段/资源/编码类型时新增协作者，不要把逻辑堆回 `GaussianSplatRenderer`。 |
| `Tests/GaussianSplatRenderTests/` | 纯逻辑回归测试：排序、布局、placement、codec、安全校验、配置、governor 等 | 纯逻辑必须有测试；需 Metal/Compositor 的行为用最小探针或模拟器/真机验证。 |
| `Experiments/GPUWorkloadBench/` | macOS 独立基准工具 | 修改 Core 内部 API 后同步保持可编译；不要让它引入 App 依赖。 |

跨层依赖守则：

- Core 用 `package` 暴露给同包 Render；App 只需要 `import GaussianSplatRender`。
- 公共 API 的依赖方向永远是 App → `GaussianSplatRender` → `GaussianSplatCore`，不能反向。
- 新的数据格式、渲染阶段、诊断能力都要有明确归属；不要为了省事把 App 策略塞进库。

## 重构与优化原则（硬规则）

### 1. 先基线，后改动
- 改结构或性能前先记录可复现基线（构建/测试/帧时间/设备日志）；一次只改一个变量做 A/B。
- **行为不变的重构**与**功能/性能改动**分开提交、分开说明。
- 未经验证的默认行为（RAD/PLY 加载、排序方向、depth proxy、foveation、progressive portal 等）默认保持；要改默认必须说明影响并用真机/模拟器验证。
- 不凭记忆猜 Apple API：Compositor Services / Metal / ARKit 用法先读官方模板、SDK 头文件或官方文档。

### 2. 深模块、清晰的职责边界
- 一个类型只承担一个变化原因：Layer 配置、Metal 资源、帧循环、effect 生命周期、uniform 解析、pass 编码、场景放置、导航积分分属不同协作者。
- 优先**纯函数/值类型**承载数学、配置校验、placement、quality 策略、排序等逻辑；副作用留在薄适配层。
- 帧循环是编排者：读取快照 → 生成请求 → 调用 source → 取得帧 → 交给 encoder；不要在循环里内联业务分支和资源管理细节。
- Source 交互使用完整不可变/值语义请求（如 `SplatFrameRequest`），禁止用一串有调用顺序依赖的 setter（先 `setSceneModel` 再 `setBudget` 再 `setDepthSplits`）传递状态。

### 3. 数据模型：值语义、可扩展、单一事实源
- 公共配置按职责分组（quality / compositor / placement / …），所有 clamp 与归一化集中在 `validated()`；不要在多个层各写一套 bounds。
- 场景格式用可扩展描述值和格式无关 `GaussianSplatSceneSummary`；不要在公共 API 暴露某个格式专属字段（需要时放进 summary 或 loader 内部）。
- 边界、放置、GPU 布局等共用类型只有一份定义：bounds/placement 走 `SplatPlacementBoundsAnalyzer/Solver`，RAD/PLY 共用 `SplatFramePublisher`，不要在多个 source 里复制排序/发布/边界算法。
- GPU 结构与 Metal shader 的字段镜像必须有 stride/offset 断言（如 `SplatGPUFormat.validateLayout()`）；注释标明 “Keep in sync with shader”。

### 4. 公共 API 与配置
- 公共入口是 `GaussianSplatSession`（运行时控制器）+ `GaussianSplatViewerModel`（SwiftUI 薄适配层）；Session 负责 scene、configuration、navigation、stats、hud、effects 与生命周期。
- **库内不读 `CommandLine.arguments`**。设备调试开关由 App 解析并映射为显式配置字段；不要把临时 `--flag` 留在包的公共路径里。
- **禁止新增全局可变单例/全局文件 I/O**（如 `SplatStats.shared`、`SplatLog` 写 Documents、`HUD.shared`、`RendererHost.shared`）。诊断、日志、HUD 按会话注入；默认 logger 为 no-op。
- 配置更新需原子：Session 主线程修改 → 线程安全快照 → 渲染线程按帧读取；不要让渲染线程读到半更新的字段组合。
- 公开 API 变更要同步更新：App 调用方、README/升级契约、相关测试、Obsidian 文档。0.5+ 公开契约在未明确要求 breaking change 时保持源码兼容。

### 5. Effect 与渲染阶段扩展
- Effect 生命周期统一为 `prepare(environment:) -> encodeUpdate -> draw -> teardown`；`environment` 显式提供 device、附件格式、sampleCount、实际 `GaussianSplatRenderLayout`。
- 可选能力拆成独立协议（高亮、显现等），不要让简单 effect 被迫实现所有钩子；基础 protocol 提供合理默认实现，但真正的可选 hook 通过独立 capability protocol 发现。
- 新渲染能力必须同时考虑 **dedicated 与 layered/progressive** 两条路径：
  - 如支持 `.sceneDepth` 等插入，两条路径语义一致；layered 中需要 vertex-amplified 绘制的 effect 必须实现 `encodeLayeredDraw` 并在文档中写明。
  - 若某能力暂不支持某布局，必须显式报错/记录并写入文档与测试矩阵，不能静默忽略。
- 所有 effect 输入值在 renderer 侧 sanitize（NaN/非有限、容量上限、越界 clamp）；单个 effect `prepare` 失败只影响自身，记录日志、teardown 并从 active 列表移除。
- 渲染阶段顺序（深度代理 → Mesh/背景 → splat → 前景/overlay → HUD 等）是公开契约，改动前先检查 README 与 all-pass 路径。

### 6. 性能与 GPU 热路径
- 保持 data-oriented 热路径：chunk payload 只解码一次并常驻 GPU；每帧只处理紧凑索引/小表，不在帧循环里重建 splat 数组或反复分配大对象。
- 索引排序、buffer ring、chunk cache 等复用现有基础设施；新增分配先确认生命周期与 GPU in-flight 约束（lease/retention）。
- 不牺牲正确性换微优化；任何 hot path 修改都要有基准或日志证据。
- Metal 资源生命周期明确：drawable/portal stencil/residency/index ring/chunk buffer 在 GPU 完成前必须被正确持有；按需复用，避免每帧新建私有纹理。

### 7. 并发、生命周期与安全
- 线程契约明确：Session/UI 状态在 `@MainActor`；渲染循环在自己的线程；共享可变状态用锁或不可变快照；标注 `@unchecked Sendable` 时必须在注释/实现中证明理由。
- 长生命周期异步任务（ARKit `Task`、decode/prefetch 队列）必须可取消/可停止并在 shutdown 时收尾；避免没有取消路径的强引用 `self` 捕获。
- `stop()`/`shutdown()` 不得依赖无同步 Bool；退出时取消 ARKit task、停止 session、teardown effects、shutdown source、释放 scoped resource。
- 文件/网络输入按不可信数据处理：
  - 外部资源路径解析符号链接后做 root containment 校验，拒绝路径穿越。
  - 校验长度/偏移/计数乘法溢出、codebook/节点/分配上限，损坏输入抛 typed error，不崩溃、不无界分配。
  - 错误必须进入公开错误状态/回调（`GaussianSplatRenderError`、Session error/status），不能只拼字符串静默失败。
- 临时调试开关、回读探针、实验性分支在确认后清理；只保留正式配置项与可维护回归入口。

### 8. 验证与完成定义（DoD）
每次改动至少完成与影响面相称的验证，并在最终回复中如实报告：

```sh
# Package visionOS Release 构建
cd ~/Development/GaussianSplatRender
xcodebuild -scheme GaussianSplatRender -configuration Release \
  -destination 'generic/platform=visionOS' \
  -derivedDataPath /tmp/gsr-build build

# 单元测试（visionOS Simulator；UDID 以 xcrun simctl list devices 为准）
xcodebuild -scheme GaussianSplatRender -configuration Debug \
  -destination 'platform=visionOS Simulator,id=<UDID>' \
  -derivedDataPath /tmp/gsr-tests test

# App Release 构建（改公共 API 或 App 调用时必须跑）
cd ~/Development/VisionSplatAR
xcodebuild -project VisionSplatAR.xcodeproj -scheme VisionSplatAR \
  -configuration Release -destination 'generic/platform=visionOS' \
  -derivedDataPath /tmp/VisionSplatAR-build build
```

- 纯逻辑改动：新增/更新对应单测，全部测试通过。
- 渲染/布局/effect 改动：先最小探针，再完整场景；模拟器验证结构与逻辑（截图），真机只验证真机专属分支（双目、foveation、residency、progressive portal、窗口生命周期）。
- 不要用 drawable 回读判断 progressive 是否显示：以真机肉眼或 `xcrun simctl io booted screenshot` 为准。
- 真机安装前检查解锁状态（`xcrun devicectl device info lockState`），使用 Release 构建；调试输出/崩溃日志通过 `devicectl` 拉取分析。
- 改动后确认 build 无新增 warning；更新 README/AGENTS/相关 `docs/` 与 Obsidian evergreen 文档（不写日期流水账）。

## 文档与提交

- `README.md` 描述当前公共 API、模块边界、构建/测试方法与升级契约；`docs/` 放协议/资产格式等长期文档；二者都属于工程代码的一部分，行为变更同步更新。
- 两个仓库独立提交：涉及包与 App 的改动分别整理 commit，说明各自改了什么；未明确要求不要 push。
- 提交前检查 `git diff --check`、不提交 `.build`/临时文件/调试开关；Obsidian 文档用 vault 工具维护，保持 evergreen 并同步 `Home.md` 索引（如新增笔记）。
