# 构建、验证与提交

当需要构建、跑测试、验证渲染行为或提交改动时阅读。模块布局与公开 API 见 `README.md`；GMSL 格式见 `docs/mesh-layer-format.md`。

## 验证命令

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

## 完成定义（DoD）

每次改动至少完成与影响面相称的验证，并在最终回复中如实报告：

- 纯逻辑改动：新增/更新对应单测，全部测试通过。
- 渲染/布局/effect 改动：先最小探针，再完整场景；模拟器验证结构与逻辑（截图），真机只验证真机专属分支（双目、foveation、residency、progressive portal、窗口生命周期）。
- 不要用 drawable 回读判断 progressive 是否显示：以真机肉眼或 `xcrun simctl io booted screenshot` 为准。App 侧真机/模拟器流程见 `../VisionSplatAR/docs/agents/verification.md`。
- 真机安装前检查解锁状态（`xcrun devicectl device info lockState`），使用 Release 构建；调试输出/崩溃日志通过 `devicectl` 拉取分析。
- 改动后确认 build 无新增 warning；同步更新 README、`CODING_STANDARDS.md`（若标准变化）与相关 `docs/`。
- **代码合并（merge）后强制更新 Obsidian**：每次合并后必须在同一次任务内同步更新 Obsidian Vault 对应笔记（本包至少 `Projects/Metal Gaussian Splatting Render.md` 及受影响的 Theory/相关项目笔记）、`相关笔记` 双链与 `Home.md` 索引；未更新视为未完成。原则：只沉淀可复用知识/操作/工具，不写一次性或试验性数据、流水账；Projects 写具体项目实现/代码结构/架构，Theory 写可复用的领域通用知识；复杂概念配 SVG。
- 提交前检查 `git diff --check`、不提交 `.build`/临时文件/调试开关。

## 文档与提交

- `README.md` 描述当前公共 API、模块边界、构建/测试方法与升级契约；`docs/` 放协议/资产格式等长期文档；二者都属于工程代码的一部分，行为变更同步更新。
- 两个仓库独立提交：涉及包与 App 的改动分别整理 commit，说明各自改了什么；未明确要求不要 push。
- 包仓库通常只含源码/文档/测试；若未来新增二进制资产，先配置 Git LFS（App 仓库已使用 LFS；不要直接把大文件塞进普通 git object）。
- Obsidian 文档用 vault 工具维护，保持 evergreen；只写可复用知识，不写一次性/试验性数据或流水账。合并后的强制更新要求见上文「完成定义」；同步维护 `相关笔记` 双链与 `Home.md` 索引（新增/移动/删除笔记时）。
