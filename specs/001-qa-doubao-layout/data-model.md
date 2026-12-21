# Data Model: 问答页布局对齐豆包与交互细节修复

本特性不新增持久化数据，仅复用既有工作区设置与会话摘要，并在前端派生展示结构。

## 复用实体

### ConversationSummary（既有，`frontend/src/types/index.ts`）

| 字段 | 类型 | 说明 |
|------|------|------|
| id | string | 会话唯一标识 |
| kb_id | string \| null | 关联知识库 |
| mode | `"standard"` \| `"agentic"` | 会话模式 |
| title | string | 会话标题 |
| created_at | string (ISO 时间) | 创建时间，用于侧栏时间分组 |
| updated_at | string (ISO 时间) | 更新时间 |
| message_count | number | 消息数 |

来源：`GET /api/tenants/{tenantId}/conversations`（经 `lib/api.ts:listConversations`）。

### SystemSettingsResponse（既有，`frontend/src/types/index.ts`）

本特性仅消费以下字段：

| 路径 | 类型 | 用途 |
|------|------|------|
| llm.model_name | string | 模型信息「大模型」展示 |
| embeddings.model_name | string | 模型信息「嵌入模型」展示 |
| vectorstore.type | string | 模型信息「向量库类型」展示（如 `faiss`、`chromadb`） |

来源：`GET /api/tenants/{tenantId}/settings`（经 `lib/api.ts:getSystemSettings`）。
读取失败或字段为空时按「未配置」占位处理。

## 前端派生模型

### ConversationGroup

```ts
type ConversationGroupKey = "today" | "yesterday" | "week" | "earlier";

interface ConversationGroup {
  key: ConversationGroupKey;
  label: string;             // 今天 / 昨天 / 7 天内 / 更早
  items: ConversationSummary[];
}
```

派生规则（`groupConversationsByDate(conversations, now)`）：

1. 输出固定顺序四组：`today`（今天）、`yesterday`（昨天）、`week`（7 天内）、`earlier`（更早）。
2. 以本地时区自然日计算与 `now` 的天数差：
   - 0 天 → 今天
   - 1 天 → 昨天
   - 2–7 天 → 7 天内
   - >7 天、未来时间或 `created_at` 缺失/非法 → 更早
3. 组内保持输入数组顺序；空组保留或按渲染省略（契约允许省略空组，顺序不变）。

### QAModelInfo

```ts
interface QAModelInfo {
  llmModel: string;           // llm.model_name 或 "未配置"
  embeddingModel: string;     // embeddings.model_name 或 "未配置"
  vectorstoreType: string;    // vectorstore.type 或 "未配置"
}
```

派生规则（`buildModelInfo(settings | null)`）：

- `settings` 为 `null`（请求失败/未加载）→ 三项均为「未配置」。
- 字段为 `undefined`、`null` 或空白字符串 → 该项为「未配置」。
- 字段有值 → 去除首尾空白后原样返回。

## 校验与边界

- 时间分组对无效/缺失/未来时间不抛异常，统一归入「更早」。
- 模型信息派生对空值、缺失字段与 `null` 输入不抛异常，统一返回「未配置」占位。
