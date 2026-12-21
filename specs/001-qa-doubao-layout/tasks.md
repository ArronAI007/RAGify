---

description: "Task list for 问答页布局对齐豆包与交互细节修复"
---

# Tasks: 问答页布局对齐豆包与交互细节修复

**Input**: Design documents from `/specs/001-qa-doubao-layout/`

**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md, contracts/

**Tests**: 按项目宪法要求采用 TDD：新增业务逻辑（纯函数）必须先写失败测试再实现；UI 部分以 ESLint、类型检查、构建与 quickstart 手工回归验证。

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- Web app: `frontend/src/`、`frontend/tests/`（本特性不涉及 `ragify/` 后端）

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: 前端测试运行脚本与 TypeScript 配置，支持纯函数单元测试

- [X] T001 Add `"test": "node --test tests/*.test.ts"` script to `frontend/package.json` and `"allowImportingTsExtensions": true` to `frontend/tsconfig.json` per plan.md Decision 5

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: 非问答页统一容器（US1 布局改造的基础）

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T002 Create `PageContainer` component in `frontend/src/components/layout/page-container.tsx` rendering `mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8` with JSDoc describing props (per contracts/ui-contracts.md Contract 5)

**Checkpoint**: Foundation ready - user story implementation can now begin

---

## Phase 3: User Story 1 - 问答页采用豆包式布局 (Priority: P1) 🎯 MVP

**Goal**: 问答页全高、消息列居中限宽、底部居中圆角输入区、空态居中欢迎引导；页头设置图标按钮打开浮层面板；侧栏历史会话按「今天/昨天/7 天内/更早」分组

**Independent Test**: 打开问答页，桌面端与 375px 移动端分别检查布局结构、设置浮层可打开且可滚动、历史会话分组正确，并可完成一次提问与回答

### Tests for User Story 1 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T003 [P] [US1] Write failing unit tests for `groupConversationsByDate` in `frontend/tests/qa-layout.test.ts` covering 今天/昨天/7 天内/更早分组、组顺序与组内顺序（`data-model.md` `ConversationGroup.key`、`ConversationGroup.label`、`ConversationGroup.items`、`ConversationSummary.created_at`），以及缺失/非法/未来时间归入「更早」

### Implementation for User Story 1

- [X] T004 [US1] Implement `groupConversationsByDate` with JSDoc in `frontend/src/lib/qa-layout.ts` per `data-model.md` `ConversationGroup` 规则与 contracts/ui-contracts.md Contract 2
- [X] T005 [US1] Update workspace layout `frontend/src/app/(app)/w/[tenantId]/layout.tsx`: make `main` full-height with no shared padding wrapper
- [X] T006 [P] [US1] Wrap page content with `PageContainer` in `frontend/src/app/(app)/w/[tenantId]/dashboard/page.tsx`, `frontend/src/app/(app)/w/[tenantId]/knowledge-base/page.tsx`, `frontend/src/app/(app)/w/[tenantId]/members/page.tsx`, and `frontend/src/app/(app)/w/[tenantId]/settings/page.tsx` (depends on T002, T005)
- [X] T007 [US1] Rework QA page layout in `frontend/src/app/(app)/w/[tenantId]/qa/page.tsx`: full-height flex column, messages area `flex-1 overflow-y-auto`, centered `max-w-3xl` message column, bottom centered rounded input container with embedded send button, centered empty-state welcome (per contracts/ui-contracts.md Contract 5)
- [X] T008 [US1] Add header settings icon button (`SlidersHorizontal`, `aria-label="设置"`, `title="问答设置"`) and floating settings panel using `ui/dialog` in `frontend/src/app/(app)/w/[tenantId]/qa/page.tsx`; remove desktop fixed right settings `Card` and mobile settings `Sheet` entry (per contracts/ui-contracts.md Contract 3)
- [X] T009 [US1] Render grouped conversation sections (今天/昨天/7 天内/更早 labels) from `groupConversationsByDate` in `frontend/src/components/layout/sidebar.tsx`, keeping empty-state 「暂无历史会话」, title truncation, selected state, and delete action (per contracts/ui-contracts.md Contract 2)

**Checkpoint**: At this point, User Story 1 should be fully functional and testable independently

---

## Phase 4: User Story 2 - 模型信息展示真实配置 (Priority: P2)

**Goal**: 问答设置浮层中的「模型信息」展示当前工作区实际配置的大模型名称、嵌入模型名称与向量库类型，缺失或读取失败显示「未配置」

**Independent Test**: 在系统设置中修改三项配置并保存后，打开问答页设置浮层，模型信息与设置值一致；模拟接口失败或空字段时显示「未配置」

### Tests for User Story 2 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T010 [P] [US2] Write failing unit tests for `buildModelInfo` in `frontend/tests/qa-layout.test.ts` covering valid values, `null` settings, missing/empty/whitespace fields → 「未配置」（`data-model.md` `QAModelInfo.llmModel`、`QAModelInfo.embeddingModel`、`QAModelInfo.vectorstoreType`、`SystemSettingsResponse.llm.model_name`、`SystemSettingsResponse.embeddings.model_name`、`SystemSettingsResponse.vectorstore.type`）

### Implementation for User Story 2

- [X] T011 [US2] Implement `buildModelInfo` with JSDoc in `frontend/src/lib/qa-layout.ts` per `data-model.md` `QAModelInfo` 派生规则
- [X] T012 [US2] Wire model info in `frontend/src/app/(app)/w/[tenantId]/qa/page.tsx`: fetch settings with existing `getSystemSettings(tenantId)` on page load, tenant change, and each settings-panel open; derive via `buildModelInfo`; render Badges for 大模型/嵌入模型/向量库类型; catch request failure as `null`; remove hardcoded `DeepSeek-V3` and `FAISS 向量检索` text (per contracts/ui-contracts.md Contract 4)

**Checkpoint**: At this point, User Stories 1 AND 2 should both work independently

---

## Phase 5: User Story 3 - 左侧栏「智能问答」与新建会话「+」合并渲染 (Priority: P3)

**Goal**: 侧栏「智能问答」导航项文字与「+」在同一行内作为单一整体渲染，整行可点击新建会话

**Independent Test**: 桌面端与移动端侧栏查看「智能问答」项，图标、文字、`+` 同行且无独立按钮块；点击整行进入空态新会话，移动端同时收起抽屉

### Implementation for User Story 3

- [X] T013 [US3] Refactor QA item in `frontend/src/components/layout/sidebar.tsx`: render single `Link` row containing icon, 「智能问答」 label, and trailing `Plus` icon (`ml-auto`, `aria-hidden="true"`, `title="新建会话"`), removing the separate new-conversation `Link` button; whole row navigates to `/w/{tenantId}/qa?new=1` and dispatches `ragify:new-conversation` (per contracts/ui-contracts.md Contract 1)
- [X] T014 [US3] Verify active-state dot and mobile drawer close behavior (`onNavigate`) still work after row merge in `frontend/src/components/layout/sidebar.tsx`

**Checkpoint**: All P1–P3 user stories independently functional

---

## Phase 6: User Story 4 - 删除问答页右上角「新会话」按钮 (Priority: P4)

**Goal**: 问答页页头右上角不再出现「新会话」按钮及其图标

**Independent Test**: 问答页页头右上角仅保留设置图标按钮，无「新会话」文案与 `RotateCcw` 图标

### Implementation for User Story 4

- [X] T015 [US4] Remove the 「新会话」 `Button` and unused `RotateCcw` import from `frontend/src/app/(app)/w/[tenantId]/qa/page.tsx` while keeping `handleNewConversation` if still referenced and the settings icon button

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: 校验、清理与回归验证

- [X] T016 Remove any unused imports/variables introduced or orphaned by this change in `frontend/src/app/(app)/w/[tenantId]/qa/page.tsx`, `frontend/src/components/layout/sidebar.tsx`, and `frontend/src/app/(app)/w/[tenantId]/layout.tsx`
- [X] T017 [P] Run `cd frontend && npm test` (all unit tests from T003 and T010 pass)
- [X] T018 [P] Run `cd frontend && npm run lint` and `cd frontend && npx tsc --noEmit` (zero errors)
- [X] T019 Run `cd frontend && npm run build`
- [ ] T020 Execute manual validation scenarios in `specs/001-qa-doubao-layout/quickstart.md` (desktop + 375px viewport, model info refresh, grouping, regression flows)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001 无前置依赖
- **Foundational (Phase 2)**: T002 无前置依赖，阻塞 US1 的 T006
- **User Story 1 (Phase 3)**: T003 → T004（TDD）；T005 → T006；T005 → T007 → T008；T004 → T009
- **User Story 2 (Phase 4)**: T010 → T011 → T012；T012 依赖 T008（设置浮层已存在）
- **User Story 3 (Phase 5)**: T013 → T014；与 T009 同在 `sidebar.tsx`，建议在 T009 后执行
- **User Story 4 (Phase 6)**: T015 依赖 T007/T008（`qa/page.tsx` 改动完成）
- **Polish (Phase 7)**: T016 → T017/T018 → T019 → T020

### User Story Dependencies

- **US1 (P1)**: 基础布局与设置浮层，其他故事依附其页面结构
- **US2 (P2)**: 依赖 US1 的设置浮层（T008）
- **US3 (P3)**: 独立交互修正，与 US1 共享 `sidebar.tsx`，建议在 T009 后执行
- **US4 (P4)**: 独立元素移除，与 US1 共享 `qa/page.tsx`，建议在 T008 后执行

### Parallel Opportunities

- T003 与 T002 可在 T001 完成后并行（不同文件）
- T006 四个页面的容器包裹可一次性完成
- T010 与 T007/T008 可在 US1 实现期间并行（不同文件，`tests/qa-layout.test.ts` 与 `qa/page.tsx` 无冲突）
- T017 与 T018 可并行执行

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. 完成 Phase 1–2（T001–T002）
2. 完成 Phase 3（T003–T009）：先写分组测试（失败）→ 实现纯函数 → 布局与设置浮层 → 侧栏分组渲染
3. 此时已交付豆包式布局 + 分组，可独立验证

### Incremental Delivery

1. US1 完成后即可验证布局与分组
2. US2 接入真实模型信息（T010–T012）
3. US3 合并侧栏「智能问答」与 `+`（T013–T014）
4. US4 删除「新会话」按钮（T015）
5. Polish（T016–T020）全量校验与 quickstart 回归
