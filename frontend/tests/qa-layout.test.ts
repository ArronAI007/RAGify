import test from "node:test";
import assert from "node:assert/strict";
import { groupConversationsByDate, buildModelInfo } from "../src/lib/qa-layout.ts";
import type { ConversationSummary } from "../src/types/index.ts";

/** 构造测试用会话摘要 */
function conv(id: string, createdAt: string): ConversationSummary {
  return {
    id,
    kb_id: null,
    mode: "standard",
    title: id,
    created_at: createdAt,
    updated_at: createdAt,
    message_count: 1,
  };
}

test("groupConversationsByDate 按本地时区分组并保持固定顺序", () => {
  const now = new Date(2026, 11, 21, 15, 0, 0); // 2026-12-21 15:00 本地时间
  const conversations = [
    conv("today", new Date(2026, 11, 21, 9, 0, 0).toISOString()),
    conv("yesterday", new Date(2026, 11, 20, 23, 30, 0).toISOString()),
    conv("week2", new Date(2026, 11, 19, 10, 0, 0).toISOString()),
    conv("week7", new Date(2026, 11, 14, 12, 0, 0).toISOString()),
    conv("earlier", new Date(2026, 11, 13, 12, 0, 0).toISOString()),
  ];

  const groups = groupConversationsByDate(conversations, now);

  assert.deepEqual(
    groups.map((g) => g.key),
    ["today", "yesterday", "week", "earlier"]
  );
  assert.deepEqual(
    groups.map((g) => g.label),
    ["今天", "昨天", "7 天内", "更早"]
  );
  assert.deepEqual(groups[0].items.map((c) => c.id), ["today"]);
  assert.deepEqual(groups[1].items.map((c) => c.id), ["yesterday"]);
  assert.deepEqual(groups[2].items.map((c) => c.id), ["week2", "week7"]);
  assert.deepEqual(groups[3].items.map((c) => c.id), ["earlier"]);
});

test("groupConversationsByDate 将缺失、非法与未来时间归入更早", () => {
  const now = new Date(2026, 11, 21, 15, 0, 0);
  const conversations = [
    conv("missing", ""),
    conv("invalid", "not-a-date"),
    conv("future", new Date(2026, 11, 22, 9, 0, 0).toISOString()),
  ];

  const groups = groupConversationsByDate(conversations, now);

  assert.deepEqual(
    groups.find((g) => g.key === "earlier")?.items.map((c) => c.id),
    ["missing", "invalid", "future"]
  );
  assert.equal(
    groups.filter((g) => g.key !== "earlier").reduce((n, g) => n + g.items.length, 0),
    0
  );
});

test("groupConversationsByDate 对空列表返回四个空分组", () => {
  const groups = groupConversationsByDate([], new Date(2026, 11, 21, 15, 0, 0));

  assert.equal(groups.length, 4);
  assert.ok(groups.every((g) => g.items.length === 0));
});

test("buildModelInfo 从工作区设置派生模型信息", () => {
  const settings = {
    llm: { provider: "p", model_name: " Qwen3 ", base_url: "", temperature: 0, max_tokens: 0, api_key_set: true, api_key_masked: null },
    embeddings: { provider: "p", model_name: "text-embedding-v3", base_url: "", dimensions: 1024, api_key_set: true, api_key_masked: null },
    vectorstore: { type: "chromadb", persist_directory: "", collection_name: "", embedding_dimensions: 1024 },
  } as unknown as Parameters<typeof buildModelInfo>[0];

  assert.deepEqual(buildModelInfo(settings), {
    llmModel: "Qwen3",
    embeddingModel: "text-embedding-v3",
    vectorstoreType: "chromadb",
  });
});

test("buildModelInfo 对 null、缺失与空白字段返回未配置", () => {
  assert.deepEqual(buildModelInfo(null), {
    llmModel: "未配置",
    embeddingModel: "未配置",
    vectorstoreType: "未配置",
  });

  const partial = {
    llm: { model_name: "" },
    embeddings: { model_name: "   " },
    vectorstore: { type: undefined },
  } as unknown as Parameters<typeof buildModelInfo>[0];

  assert.deepEqual(buildModelInfo(partial), {
    llmModel: "未配置",
    embeddingModel: "未配置",
    vectorstoreType: "未配置",
  });
});
