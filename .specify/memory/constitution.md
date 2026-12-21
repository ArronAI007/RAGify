<!--
Sync Impact Report
Version change: (unfilled template) → 1.0.0
Modified principles: 全部为新增（原文件仅为未填充模板）
- 新增 I. 测试驱动开发（NON-NEGOTIABLE）
- 新增 II. ESLint 规范
- 新增 III. 输入校验
- 新增 IV. 可读性优先，拒绝过度工程
- 新增 V. 接口文档完备
Added sections: 技术约束与质量门禁；开发流程与评审
Removed sections: 无
Deferred items: 无（RATIFICATION_DATE 采用首次批准日期 2026-12-21）
-->

# RAGify Constitution

## Core Principles

### I. 测试驱动开发（NON-NEGOTIABLE）
所有业务代码 MUST 配套单元测试，且遵循 Red-Green-Refactor 循环：先写会失败的测试，再写
最小实现使其通过，最后重构。测试 MUST 位于 `tests/` 目录并可通过 `pytest` 运行；修复 Bug
时 MUST 先提交可复现问题的测试用例。未配套测试的业务代码不得合入。

理由：回归风险是 RAG 多模块（API、Manager、Pipeline、Agent）演进的长期成本来源。

### II. ESLint 规范
前端（`frontend/` 下 TypeScript/JavaScript/React）代码 MUST 通过 `npm run lint`
（ESLint + `eslint-config-next`），不得通过禁用规则绕过检查。后端（Python）代码 MUST
保持与现有风格一致的可读格式，遵循项目既有配置，不引入新的风格体系。

理由：统一静态检查减少评审噪音，并提前暴露 React Hooks 与可访问性类缺陷。

### III. 输入校验
所有外部输入 MUST 在处理前完成校验：HTTP 请求使用 Pydantic 模型校验；CLI、配置加载、
MCP 工具参数及文件上传 MUST 对类型、必填项、取值范围和边界长度进行校验，校验失败 MUST
返回明确错误，不得将未校验数据直接传入核心逻辑或持久层。

理由：RAGify 同时暴露 API、CLI 与 MCP 三类入口，未校验输入会导致数据污染与安全问题。

### IV. 可读性优先，拒绝过度工程
实现方案以最小代码解决当前需求为准：不实现未提及的功能，不为一次性逻辑做抽象封装，不
添加无依据的扩展点或配置项。命名 MUST 表意清晰，函数保持短小单一职责；发现更简洁的
实现 MUST 主动提出。

理由：可读性决定维护成本，YAGNI 是控制复杂度的首要手段。

### V. 接口文档完备
所有对外接口 MUST 编写文档：FastAPI 路由 MUST 具备清晰的函数文档字符串、参数与响应
模型说明（覆盖自动生成的 OpenAPI）；公共 Python 类与函数、CLI 命令、MCP 工具 MUST 有
说明其用途、参数、返回值和异常的文档。接口行为变更 MUST 同步更新文档。

理由：API / CLI / MCP 三类接口是使用者的契约，文档缺失等同于契约不明确。

## 技术约束与质量门禁

- 技术栈：后端 Python >= 3.13、FastAPI、SQLAlchemy 2 + Alembic、LangChain 1.0；前端
  Next.js 16、React 19、TypeScript、Tailwind CSS v4。
- 测试入口：后端单元测试统一位于 `tests/`，使用 `pytest` 运行。
- Lint 门禁：前端 `npm run lint` 必须零错误；后端测试必须全部通过。
- 依赖与运行配置通过 `.env`、`config/config.yaml` 管理，不得在代码中硬编码密钥。

## 开发流程与评审

1. 编写/更新测试（预期失败）。
2. 实现最小可用代码使测试通过。
3. 运行后端测试与前端 lint，确保全部通过。
4. 补充或更新对应接口文档。
5. 代码评审 MUST 逐条核对本宪法五项核心原则；不满足 MUST 拒绝合入，例外需在评审中
   书面说明理由。

## Governance

本宪法优先于项目内其他开发约定；运行时开发指引见 `CLAUDE.md` 与 `README.md`。

- 修订流程：修订宪法 MUST 通过变更提交说明动机与影响，并按版本号规则升级。
- 版本策略：MAJOR（删除或重定义原则）、MINOR（新增原则或实质扩展）、PATCH（措辞澄清）。
- 合规审查：所有提交与评审 MUST 验证是否符合本宪法；不满足项不得合入。
- 日期与版本记录 MUST 以 ISO 格式（YYYY-MM-DD）维护于文末版本行。

**Version**: 1.0.0 | **Ratified**: 2026-12-21 | **Last Amended**: 2026-12-21
