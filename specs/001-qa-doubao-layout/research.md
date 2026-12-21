# Research: 问答页布局对齐豆包与交互细节修复

## Decision 1: 豆包式布局在现有工作区中的落地方式

- **Decision**: 将工作区 `layout.tsx` 的主区容器改为全高、无统一内边距；新增
  `PageContainer`（`mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8`）供仪表盘、知识库、
  成员、系统设置四个页面包裹内容；问答页自行渲染全高布局：`flex h-full flex-col`，消息列
  与输入区使用 `mx-auto w-full max-w-3xl` 居中限宽，消息区 `flex-1 overflow-y-auto`，
  输入区固定在主区底部。
- **Rationale**: 现有 layout 的统一限宽容器会限制问答页全高与全宽；把容器下沉到需要的页面
  是最小且显式的改动，避免负边距 hack。
- **Alternatives considered**:
  - 在问答页用负边距突破父容器：脆弱、依赖父级 padding 数值，拒绝。
  - 保持统一容器并仅调整内部间距：无法实现全高底部输入区与豆包式留白，拒绝。

## Decision 2: 桌面端与移动端问答设置入口

- **Decision**: 页头右上角提供「设置」图标按钮（`SlidersHorizontal`，`aria-label="设置"`），
  点击后以现有 `Dialog` 组件渲染浮层面板（移动端与桌面端共用同一 Dialog，内部 `max-h` 可
  滚动），面板内容复用现有 `QASettingsPanel`（模式切换、知识库选择、检索数量、模型信息）。
  删除移动端专用 `Sheet` 设置入口，保留 `Sheet` 用于引用来源抽屉。
- **Rationale**: 规格澄清选择「页头图标按钮 + 浮层面板」；`Dialog` 已存在于 `ui/` 组件库，
  单一实现同时满足桌面与移动端，减少分支与代码量。
- **Alternatives considered**:
  - 桌面 Dialog + 移动 Sheet 双实现：行为一致但代码重复，拒绝。
  - 右侧滑出抽屉（Sheet）：与澄清所选的「浮层面板」语义有偏差，拒绝。

## Decision 3: 模型信息来源与派生逻辑

- **Decision**: 问答页调用现有 `getSystemSettings(tenantId)`（`GET /api/tenants/{tenantId}/settings`）
  获取工作区设置，通过纯函数 `buildModelInfo(settings)` 派生展示项：`llm.model_name`、
  `embeddings.model_name`、`vectorstore.type`（类型 `faiss`/`chromadb` 保持原值或映射为显示名），
  任一字段为空/缺失或请求失败时返回「未配置」占位。在进入页面、切换工作区、以及每次打开
  设置面板时重新拉取。
- **Rationale**: 复用既有设置接口与前端 API 封装（`lib/api.ts` 已有 `getSystemSettings`），
  无需后端改动；打开面板时刷新可满足「配置更新后下次刷新反映最新值」。
- **Alternatives considered**:
  - 新增专用 `/qa/model-info` 接口：需要后端改动，超出范围，拒绝。
  - 仅页面加载时拉取一次：管理员修改设置后需整页刷新，体验较差；改为打开面板时重取。

## Decision 4: 侧栏时间分组与「智能问答」项合并

- **Decision**: 新增纯函数 `groupConversationsByDate(conversations, now)`，按本地时区的
  `created_at` 将会话分为固定顺序四组：「今天」「昨天」「7 天内」「更早」；缺失或非法时间
  归入「更早」；组内保持传入顺序（既有接口返回顺序）。侧栏按分组渲染，组标题使用小号
  次要文字。导航项渲染改为单个 `Link`（`href=/w/{tenantId}/qa?new=1`），行内依次为图标、
  「智能问答」文字与行尾 `Plus` 图标（`ml-auto`，无独立背景块），整行点击触发
  `ragify:new-conversation` 事件并导航。
- **Rationale**: 分组逻辑独立纯函数便于 TDD；合并为单一链接满足「同一行整体渲染」与整行
  可点，去掉原有分离按钮 `<Link>`。
- **Alternatives considered**:
  - 在组件内内联分组逻辑：难以单元测试，拒绝。
  - 后端返回分组结果：不必要且扩大范围，拒绝。

## Decision 5: 前端单元测试方案

- **Decision**: 使用 Node 内建测试运行器 `node --test` 配合 Node 24 原生 TypeScript 类型剥离
  运行 `frontend/tests/*.test.ts`；在 `frontend/package.json` 增加 `"test"` 脚本，并在
  `frontend/tsconfig.json` 增加 `"allowImportingTsExtensions": true` 以支持测试文件显式导入
  `.ts` 模块。纯函数模块只使用可擦除语法与 `import type`，不依赖路径别名运行时解析。
- **Rationale**: 零新增依赖，满足宪法「业务代码必须配套单元测试」与「拒绝过度工程」；
  环境 Node 版本为 v24.23.0。
- **Alternatives considered**:
  - 引入 Vitest/Jest：需新增依赖与配置，当前仅测两个纯函数，过度；若后续组件测试需求增长再引入。
  - 用后端 pytest 测前端逻辑：跨语言重复实现，拒绝。

## Decision 6: 模型信息与向量库显示文案

- **Decision**: 模型信息以 Badge 依次展示：大模型名称（`llm.model_name`）、嵌入模型名称
  （`embeddings.model_name`）、向量库类型（`vectorstore.type` 原值，如 `faiss` / `chromadb`）；
  Agentic 模式附加「Agentic 模式」标签保留。空值统一显示「未配置」。
- **Rationale**: 满足澄清「大模型名称 + 嵌入模型名称 + 向量库类型」，不硬编码模型名称。
- **Alternatives considered**:
  - 对向量库类型做中文映射：未在规格要求且增加映射维护，保留原值更准确。
