# RAGify

一个多模态 RAG（检索增强生成）框架，支持 MCP（多组件流水线）、Agent、工作区（租户）隔离与知识库管理，后端基于 FastAPI + LangChain 1.0，自带 Next.js Web 管理界面。

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python >= 3.13、FastAPI、SQLAlchemy 2 + Alembic、SQLite（默认） |
| RAG | LangChain 1.0.5、FAISS（默认向量库，可切 Chroma）、DashScope / OpenAI 兼容接口 |
| 前端 | Next.js 16（App Router / Turbopack）、React 19、TypeScript、Tailwind CSS v4 |
| 部署 | `start.sh` 一键启动 API（uvicorn，默认 8000）+ 前端（默认 3000） |

## 目录结构

```
ragify/                 Python 包
  api/                  FastAPI 应用、路由（routers/）、schemas、依赖、索引任务状态
  agents/               传统 Agent 与工具集
    agentic/            Agentic RAG（LangGraph 编排 + 技能）
  pipelines/            流水线与组件（Indexing/Query Pipeline，原 mcp/）
  core/                 基础能力
    documents/          文档加载/处理、MinerU 客户端
    llm/                LLM、embedding、chains
    vectorstore/        向量库管理
    managers/           KB/租户/用户/会话/邀请 Manager
    security/           密码/JWT、密钥加密、邮件
    exceptions.py       业务异常
  config/               配置加载与 provider 预设
  db/                   SQLAlchemy 模型与会话
  cli/                  `ragify` 命令行
  mcp_server/           MCP stdio server
frontend/               Next.js 前端
  src/app/              页面路由与 BFF API 代理
  src/components/       UI 基础组件（ui/）与按领域分组的业务组件（layout/qa/knowledge-base/dashboard）
  src/lib/api/          按领域拆分的后端调用封装（kb/documents/query/conversations/settings/stats）
  src/lib/auth/         认证与后端代理工具（auth-cookie/auth-token/backend）
  src/types/            按领域拆分的类型定义（kb/qa/settings）
alembic/                数据库迁移脚本
config/config.yaml      运行配置
examples/               使用示例
tests/                  后端测试（api/、agents/、core/）
start.sh                一键启动脚本
```

## 快速开始

### 1. 环境要求

- Python >= 3.13、[uv](https://docs.astral.sh/uv/)
- Node.js >= 20.9（前端使用 Next.js 16）

### 2. 安装依赖

```bash
# 后端（在项目根目录）
uv venv
uv pip install -e .            # 运行所需依赖
uv pip install -e ".[dev]"     # 开发/测试依赖（pytest、black 等）

# 前端
cd frontend && npm install && cd ..
```

### 3. 配置

```bash
cp .env.example .env
# config/config.yaml 已随仓库提供默认配置，可按需直接编辑
```

`.env` 至少需要配置模型服务 API Key：

- `DASHSCOPE_API_KEY`：默认配置（DashScope 兼容模式）使用
- `OPENAI_API_KEY`：`DASHSCOPE_API_KEY` 未设置时的回退
- `RAGIFY_JWT_SECRET`：JWT 签名密钥。不配置时会生成进程内临时密钥，**重启后所有登录状态失效**；生产环境务必固定
- `RAGIFY_DATABASE_URL`：数据库连接串，默认 `sqlite:///vectorstore/ragify.db`
- `RAGIFY_FRONTEND_URL`：前端地址，用于拼接邀请链接，默认 `http://localhost:3000`
- `SMTP_*`：邀请/通知邮件发送配置（可选）
- `RAGIFY_MCP_TOKEN`：MCP server 启动时使用的登录 token（通过 `/api/auth/login` 获取）
- `MINERU_API_URL`：自建 MinerU 解析服务地址（如 `http://localhost:8080`）。配置后 PDF 默认走 MinerU 解析，失败回退 `pdftext`；不配置则只用 `pdftext`
- `MINERU_API_KEY`：MinerU 服务启用 `--api-key` 时的访问密钥（可选）

### 4. 启动

一键脚本会检查虚拟环境/依赖/前端 `node_modules`、执行数据库迁移，并后台启动 API 与前端：

```bash
./start.sh            # 启动（前端 dev 模式，按需编译，适合改代码）
./start.sh prod       # 启动（前端生产模式，先 next build 再 next start，访问更快）
./start.sh status     # 查看运行状态
./start.sh restart    # 重启
./start.sh stop       # 停止
```

- 前端：http://localhost:3000
- API 文档（Swagger）：http://localhost:8000/docs
- 自定义端口：`PORT=3001 API_PORT=8001 ./start.sh`
- 日志：`.run/api.log`、`.run/frontend.log`

手动启动方式：

```bash
# 后端
.venv/bin/python -m alembic upgrade head
.venv/bin/python -m uvicorn ragify.api.main:app --host 0.0.0.0 --port 8000

# 前端
cd frontend
npm run dev            # 开发模式
npm run build && npm run start -- -p 3000   # 生产模式
```

## 配置说明（`config/config.yaml`）

主要配置项（完整内容见 `config/config.yaml`）：

```yaml
base:
  project_name: "RAGify"
  log_level: "INFO"
  data_dir: "./data"
  output_dir: "./output"

llm:
  provider: "dashscope"            # dashscope / openai / anthropic
  model_name: "deepseek-v3.2"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  temperature: 0.7
  max_tokens: 1024
  api_key_env: "DASHSCOPE_API_KEY"

embeddings:
  provider: "dashscope"
  model_name: "text-embedding-v4"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  dimensions: 1024
  api_key_env: "DASHSCOPE_API_KEY"

vectorstore:
  type: "faiss"                    # faiss / chromadb
  persist_directory: "./vectorstore"
  collection_name: "ragify_documents"

retrieval:
  k: 3
  score_threshold: 0.3             # 按“相似度分数（越高越相关）”过滤
  chunk_size: 1000
  chunk_overlap: 100

agentic:
  enabled: true
  max_iterations: 8
  tools: [retrieve_docs, calculator]      # 可选: retrieve_docs, calculator, index_directory, list_files
  skills: [summarization, data_extraction]
  reflection: false

pdf:
  parser: "mineru"                 # pdftext / mineru；不配置时按 MINERU_API_URL 是否设置自动选择
  mineru:
    api_url: "$MINERU_API_URL"     # 或直接填服务地址
    api_key_env: "MINERU_API_KEY"
    timeout: 300                   # 单次请求/任务等待超时（秒）
    poll_interval: 1.0             # 任务轮询间隔（秒）
```

说明：

- 通过 API 创建的知识库，向量索引按 `vectorstore/{tenant_id}/{kb_id}/` 拆分存放；每个请求显式传入知识库目录，不再依赖全局配置。
- `retrieval.score_threshold` 以相似度（越大越相关，范围 `[0, 1]`）为准，FAISS 的平方 L2 距离会先换算成相似度再过滤。
- 除 FAISS 外也支持 ChromaDB（需安装 `[vectorstores]` 额外依赖）。
- PDF 解析默认使用 `pdftext`（底层 `pypdfium2`）；配置 `MINERU_API_URL`（或 `pdf.parser: mineru`）后改用**自建 MinerU 服务**（`mineru-api` v1 Tasks API：上传 → 轮询 → 下载结果 ZIP → 提取 markdown），适合图文混排/扫描件 PDF，失败自动回退 `pdftext`。MinerU 解析结果元数据中带 `parser: "mineru"`。
- 切换解析器后，**已建索引的 PDF 需重新上传/索引**才能生效。
- 图片（png/jpg/jpeg/gif/bmp/webp/tiff/tif）支持上传并做 OCR：macOS 自动使用系统 Vision 框架（需安装 Xcode Command Line Tools，提供 `swiftc`）；其他平台可安装 `tesseract` 与 `tesseract-ocr-chi-sim` 中文包，再安装 `uv pip install -e ".[ocr]"` 启用 pytesseract。
- Web「系统设置」支持配置国内外主流模型供应商（OpenAI、Anthropic、Gemini、DeepSeek、通义千问、Kimi、GLM、豆包、文心、混元、MiniMax、Grok、硅基流动、OpenRouter、Ollama 等），保存后写入 `config/config.yaml`；通过页面保存的 API Key 使用 Fernet 加密存储为 `api_key_encrypted`，接口只返回掩码。
- API Key 加密主密钥优先使用环境变量 `RAGIFY_CONFIG_SECRET`，未设置时自动生成 `vectorstore/.config_secret`（权限 600，已被 git 忽略）；多实例部署需配置相同的 `RAGIFY_CONFIG_SECRET`。

## Web/API 功能概览

- 认证：注册/登录（JWT，httpOnly Cookie）、工作区（租户）与成员/邀请管理、角色权限（OWNER / ADMIN / EDITOR / DATASET_OPERATOR / NORMAL）
- 知识库：创建/删除、上传文档（`POST /api/tenants/{tenant_id}/index` 由前端上传代理写入 `data/{kb_id}/`）
- **索引任务异步化**：
  - `POST /api/tenants/{tenant_id}/index` 立即返回 `202` 和 `job_id`；同一知识库已有索引任务时返回 `409`
  - `GET /api/tenants/{tenant_id}/index/status?kb_id=...&job_id=...` 查询任务状态（`running / succeeded / failed` / 无任务时 `idle`）
  - 索引期间对该知识库的其他写操作返回 `409`
  - 任务状态保存在当前 API 进程内存中，重启后不保留（多进程/多实例部署需改为 Redis 等外部存储）
- 文档与分块：列表、删除、查看分块、编辑分块（更新后重新嵌入并保存）
- 问答：标准 RAG 查询与 Agentic RAG 查询（多轮工具调用、引用来源）
- MCP 流水线：`IndexingPipeline` / `QueryPipeline` / 多模态流水线
- MCP stdio server：`python -m ragify.mcp_server.server`

## CLI 与示例

```bash
# CLI（安装后可用）
ragify --help
ragify index ./examples/sample_data --clear
ragify query "什么是RAG系统？"
ragify stats
ragify agent "你的任务"
```

示例脚本见 `examples/`（需要可用的模型 API Key）：

```bash
.venv/bin/python examples/basic_rag_example.py
.venv/bin/python examples/multimodal_rag_example.py
.venv/bin/python examples/agent_example.py
```

## 测试与代码检查

```bash
# 后端全量测试
uv pip install -e ".[dev]"
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
# 或 pytest tests/ -q

# 前端
cd frontend
npm run lint
npx tsc --noEmit
npm run build
```

## 开发说明

- 数据库迁移：修改 `ragify/db/models.py` 后执行 `alembic revision --autogenerate -m "..."` 与 `alembic upgrade head`。
- 上传统一由 Next.js 代理路由完成（`frontend/src/app/api/upload/route.ts`），默认限制单文件 50MB、单次 20 个文件、请求总大小 100MB。
- 代码风格：超过 72 字节的密码会被 bcrypt 拒绝；后端可使用 `black` / `isort` 格式化。

## 许可证

MIT License

## 贡献

欢迎提交 issue 与 pull request，提交前请确保后端测试与前端 lint/类型检查通过。
