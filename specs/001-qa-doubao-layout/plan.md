# Implementation Plan: 问答页布局对齐豆包与交互细节修复

**Branch**: `001-qa-doubao-layout` | **Date**: 2026-12-21 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-qa-doubao-layout/spec.md`

## Summary

将工作区「智能问答」页面改造为豆包桌面端式对话布局：移除桌面端固定右侧设置栏，主区改为
全高、消息列居中限宽（`max-w-3xl`）、底部居中圆角输入区与空态欢迎页；知识库/模式/检索/模型
信息收拢到页头右上角「设置」图标按钮弹出的浮层面板；删除页头「新会话」按钮；侧栏「智能问答」
导航项与「+」合并为同一行整体；侧栏历史会话按「今天/昨天/7 天内/更早」分组；模型信息改为读取
当前工作区系统设置中的大模型名称、嵌入模型名称与向量库类型，缺失时显示「未配置」占位。
分组逻辑与模型信息派生逻辑抽为纯函数并用 Node 内建测试运行器做单元测试。

## Technical Context

**Language/Version**: TypeScript 5（前端 Next.js 16 / React 19），Node.js >= 20.9（本机 v24.23.0）

**Primary Dependencies**: Next.js 16（App Router）、React 19、Tailwind CSS v4、shadcn/ui 本地组件
（`dialog`、`sheet`、`select`、`slider`、`badge`、`scroll-area`）、lucide-react、sonner；
无新增运行时依赖

**Storage**: N/A（复用既有工作区设置与历史会话接口，不新增存储）

**Testing**: 纯函数单元测试使用 Node 内建测试运行器（`node --test` + TS 类型剥离，零新依赖）；
后端回归沿用 `pytest`/`unittest`（本次不修改后端）

**Target Platform**: 桌面端与移动端 Web 浏览器（视口 375px 及以上）

**Project Type**: Web 应用（`frontend/` Next.js 前端 + `ragify/` FastAPI 后端）

**Performance Goals**: 无新增性能目标；设置面板打开与模型信息加载不阻塞对话交互

**Constraints**: 不新增 npm 运行时依赖；不改动后端 API；遵守 ESLint（`eslint-config-next`）；
沿用现有主题配色与暗色模式；375px 宽度无横向滚动

**Scale/Scope**: 仅涉及问答页（`qa/page.tsx`）、工作区布局（`layout.tsx`）、侧栏
（`sidebar.tsx`）、少量共享纯函数与测试，以及 4 个非问答页的容器包装调整

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. 测试驱动开发（NON-NEGOTIABLE）**: 通过。新增业务逻辑
  （会话时间分组 `groupConversationsByDate`、模型信息派生 `buildModelInfo`）先写
  `node --test` 单元测试再实现；前端无组件测试框架，UI 改动通过 `npm run lint`、
  `tsc --noEmit`/`next build` 与 quickstart 手工回归验证（假设：不引入新测试框架以遵守
  「拒绝过度工程」）。
- **II. ESLint 规范**: 通过。`cd frontend && npm run lint` 必须零错误，不新增 eslint-disable。
- **III. 输入校验**: 通过。纯函数对空/非法时间归入「更早」；模型信息对空字符串、缺失字段、
  接口异常显示「未配置」占位，不向页面传播未校验值。
- **IV. 可读性优先，拒绝过度工程**: 通过。仅新增 1 个纯函数模块与 1 个页面容器组件；
  不引入状态管理库、不新增依赖、不逐像素复刻豆包主题。
- **V. 接口文档完备**: 通过。在 `contracts/ui-contracts.md` 记录 UI 与数据接口契约；新增
  导出函数补充 JSDoc（用途、参数、返回）。

## Project Structure

### Documentation (this feature)

```text
specs/001-qa-doubao-layout/
├── plan.md              # 本文件
├── research.md          # Phase 0 输出
├── data-model.md        # Phase 1 输出
├── quickstart.md        # Phase 1 输出
├── contracts/
│   └── ui-contracts.md  # Phase 1 输出
├── checklists/
│   └── requirements.md
└── tasks.md             # Phase 2 输出（/speckit.tasks 生成）
```

### Source Code (repository root)

```text
frontend/src/
├── app/(app)/w/[tenantId]/
│   ├── layout.tsx                 # 主区去掉统一 padding 容器，改由页面自行包装
│   ├── qa/page.tsx                # 问答页：豆包式布局、设置浮层、模型信息、删除新会话按钮
│   ├── dashboard/page.tsx         # 使用 PageContainer 包裹（仅容器调整）
│   ├── knowledge-base/page.tsx    # 使用 PageContainer 包裹（仅容器调整）
│   ├── members/page.tsx           # 使用 PageContainer 包裹（仅容器调整）
│   └── settings/page.tsx          # 使用 PageContainer 包裹（仅容器调整）
├── components/layout/
│   ├── sidebar.tsx                # 智能问答项与 + 合并、会话时间分组渲染
│   └── page-container.tsx         # 新增：非问答页统一的居中限宽容器
├── lib/
│   ├── api.ts                     # 复用 getSystemSettings / listConversations（无改动）
│   └── qa-layout.ts               # 新增：groupConversationsByDate / buildModelInfo 纯函数
└── types/index.ts                 # 复用现有类型（可能新增分组结果类型）

frontend/tests/
└── qa-layout.test.ts              # 新增：纯函数单元测试（node --test）
```

**Structure Decision**: 复用现有 `frontend/` Next.js 应用结构；业务逻辑放在
`frontend/src/lib/qa-layout.ts` 以隔离纯函数便于测试；测试文件放在 `frontend/tests/`，
不涉及后端代码。

## Complexity Tracking

> 无 Constitution Check 违规项，无需记录。
