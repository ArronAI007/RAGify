# UI & Data Contracts: 问答页布局对齐豆包与交互细节修复

本特性不新增或修改后端 HTTP API，全部契约属于前端 UI 组件行为与既有权能的消费约束。

## Contract 1: 侧栏「智能问答」导航项（`components/layout/sidebar.tsx`）

- 渲染：单个可点击链接行，行内包含图标（`MessageSquare`）、文字「智能问答」与行尾
  新建会话图标（`Plus`）；`Plus` 不渲染为独立背景按钮块，三者处于同一行。
- 行为：点击该行任一位置 → 导航至 `/w/{tenantId}/qa?new=1`，派发 `Event("ragify:new-conversation")`；
  移动端同时收起侧栏抽屉。
- 无障碍：链接文字「智能问答」可见；`Plus` 图标设置 `aria-hidden="true"`，整行语义为
  「智能问答（新建会话）」；若需独立提示，使用 `title="新建会话"` 于行内图标容器。
- 选中态：路径以 `/w/{tenantId}/qa` 开头时高亮，保持现有选中态样式。

## Contract 2: 侧栏历史会话时间分组（`lib/qa-layout.ts` + `sidebar.tsx`）

- 输入：`ConversationSummary[]`（来自 `GET /api/tenants/{tenantId}/conversations`）与当前
  时间 `now: Date`。
- 输出：`ConversationGroup[]`，顺序固定为「今天」「昨天」「7 天内」「更早」。
- 边界：缺失/非法/未来 `created_at` 归入「更早」；不隐藏任何会话。
- 空态：当无任何会话时，仍显示现有「暂无历史会话」占位。
- 渲染：每组显示组标题（`text-xs text-muted-foreground`）与其下会话项；会话项保持标题
  单行截断、删除按钮 hover 显示、选中态样式不变。

## Contract 3: 问答页页头与设置浮层面板（`app/(app)/w/[tenantId]/qa/page.tsx`）

- 页头右上角 MUST NOT 包含「新会话」按钮文案与 `RotateCcw` 图标。
- 页头右上角提供设置入口：图标按钮（`SlidersHorizontal`），`aria-label="设置"`，
  `title="问答设置"`。
- 点击设置按钮 → 打开浮层面板（复用 `ui/dialog`），面板包含：
  1. 问答模式（标准 / Agentic）
  2. 知识库选择（Select + 无知识库/未选择提示）
  3. 检索设置（标准模式显示 `k` 滑块；Agentic 显示说明）
  4. 模型信息（见 Contract 4）
- 面板在打开时触发一次模型信息重新加载；关闭不丢失当前已选模式/知识库/`k` 状态。
- 面板内容超出视口高度时内部可滚动，375px 宽度下不产生横向滚动。

## Contract 4: 模型信息数据契约

- 数据来源：`getSystemSettings(tenantId)` → `GET /api/tenants/{tenantId}/settings`。
- 展示字段：
  - 大模型：`llm.model_name`
  - 嵌入模型：`embeddings.model_name`
  - 向量库类型：`vectorstore.type`
- 占位规则：接口失败、`null` 输入、字段缺失或空白 → 对应 Badge 显示「未配置」。
- 禁止出现硬编码的 `DeepSeek-V3` 或 `FAISS 向量检索` 文本。
- Agentic 模式下可附加「Agentic 模式」标签（保留现状）。

## Contract 5: 问答页布局结构（豆包式）

- 主区容器：全高、无统一外层 padding 限制；问答页 `flex h-full min-h-0 flex-col`。
- 消息列：`mx-auto w-full max-w-3xl`；消息区独立滚动（`flex-1 overflow-y-auto`）。
- 输入区：固定于主区底部，内部内容居中限宽（`mx-auto w-full max-w-3xl`）；输入框与发送
  按钮构成圆角容器，发送按钮内嵌右侧。
- 空态：欢迎图标/标题/说明在消息区垂直水平居中。
- 引用来源抽屉：保持现有右侧 `Sheet` 行为不变。
- 非问答页（仪表盘、知识库、成员、系统设置）：通过 `PageContainer` 保持原有居中限宽与
  内边距，视觉不回归。

## Contract 6: 纯函数模块（`frontend/src/lib/qa-layout.ts`）

所有导出函数 MUST 附带说明用途、参数与返回值的 JSDoc。

```ts
/** 按本地时区创建日期将会话分为 今天/昨天/7 天内/更早 四组 */
export function groupConversationsByDate(
  conversations: ConversationSummary[],
  now?: Date
): ConversationGroup[];

/** 从工作区设置派生模型信息展示项，缺失值返回「未配置」 */
export function buildModelInfo(settings: SystemSettingsResponse | null): QAModelInfo;
```
