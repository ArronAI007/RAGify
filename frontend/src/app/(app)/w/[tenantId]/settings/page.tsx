"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { motion } from "framer-motion";
import { Save, Cpu, Braces, Database, Sliders, Lock } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "@/components/ui/select";
import { toast } from "sonner";
import {
  getSystemSettings, updateSystemSettings, isAbortError,
} from "@/lib/api";
import type { SystemSettingsResponse, SystemSettingsUpdate } from "@/types";

function fieldNumber(value: string): number {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

export default function SettingsPage() {
  const { tenantId } = useParams<{ tenantId: string }>();
  const [settings, setSettings] = useState<SystemSettingsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [llmApiKey, setLlmApiKey] = useState("");
  const [embeddingApiKey, setEmbeddingApiKey] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    (async () => {
      try {
        const data = await getSystemSettings(tenantId, controller.signal);
        setSettings(data);
        setLoadError(null);
      } catch (e) {
        if (isAbortError(e)) return;
        const message = e instanceof Error ? e.message : "加载配置失败";
        setLoadError(message);
        toast.error("加载系统配置失败", { description: message });
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    })();
    return () => controller.abort();
  }, [tenantId]);

  const llmPreset = settings?.providers.find((p) => p.id === settings.llm.provider);
  const embeddingPresets = settings?.providers.filter((p) => p.embeddings_supported) ?? [];
  const embeddingPreset = settings?.providers.find((p) => p.id === settings.embeddings.provider);

  function updateLLM(patch: Partial<SystemSettingsResponse["llm"]>) {
    setSettings((prev) => (prev ? { ...prev, llm: { ...prev.llm, ...patch } } : prev));
  }

  function updateEmbeddings(patch: Partial<SystemSettingsResponse["embeddings"]>) {
    setSettings((prev) =>
      prev ? { ...prev, embeddings: { ...prev.embeddings, ...patch } } : prev
    );
  }

  function handleLLMProviderChange(providerId: string) {
    const preset = settings?.providers.find((p) => p.id === providerId);
    updateLLM({
      provider: providerId,
      base_url: preset?.llm_base_url ?? "",
      model_name: preset?.llm_models?.[0] ?? "",
      api_key_set: false,
      api_key_masked: null,
    });
    setLlmApiKey("");
  }

  function handleEmbeddingProviderChange(providerId: string) {
    const preset = settings?.providers.find((p) => p.id === providerId);
    updateEmbeddings({
      provider: providerId,
      base_url: preset?.embeddings_base_url ?? "",
      model_name: preset?.embeddings_models?.[0] ?? "",
      api_key_set: false,
      api_key_masked: null,
    });
    setEmbeddingApiKey("");
  }

  async function handleSave() {
    if (!settings) return;
    setSaving(true);
    try {
      const payload: SystemSettingsUpdate = {
        llm: {
          provider: settings.llm.provider,
          model_name: settings.llm.model_name,
          base_url: settings.llm.base_url,
          temperature: settings.llm.temperature,
          max_tokens: settings.llm.max_tokens,
          ...(llmApiKey.trim() ? { api_key: llmApiKey.trim() } : {}),
        },
        embeddings: {
          provider: settings.embeddings.provider,
          model_name: settings.embeddings.model_name,
          base_url: settings.embeddings.base_url,
          dimensions: settings.embeddings.dimensions,
          ...(embeddingApiKey.trim() ? { api_key: embeddingApiKey.trim() } : {}),
        },
        vectorstore: settings.vectorstore,
        retrieval: settings.retrieval,
        multimodal: settings.multimodal,
      };
      const updated = await updateSystemSettings(tenantId, payload);
      setSettings(updated);
      setLlmApiKey("");
      setEmbeddingApiKey("");
      toast.success("配置已保存", {
        description: "新配置将在下次查询时生效，API Key 已加密存储",
      });
    } catch (e) {
      toast.error("保存失败", {
        description: e instanceof Error ? e.message : "请重试",
      });
    } finally {
      setSaving(false);
    }
  }

  if (loading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-9 w-48" />
        <Skeleton className="h-10 w-full rounded-2xl" />
        <Skeleton className="h-64 w-full rounded-2xl" />
      </div>
    );
  }

  if (!settings) {
    return (
      <Card className="glass">
        <CardContent className="py-8 text-center">
          <p className="text-sm text-destructive">
            {loadError ?? "加载系统配置失败"}
          </p>
          <Button
            className="mt-4"
            variant="outline"
            onClick={() => window.location.reload()}
          >
            重新加载
          </Button>
        </CardContent>
      </Card>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
    >
      <div className="mb-8 flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">系统设置</h1>
          <p className="mt-2 text-muted-foreground">
            配置 LLM、嵌入模型、向量库和检索参数
          </p>
        </div>
        <Button onClick={handleSave} disabled={saving}>
          <Save className="mr-2 h-4 w-4" />
          {saving ? "保存中..." : "保存配置"}
        </Button>
      </div>

      <Tabs defaultValue="llm" className="space-y-6">
        <TabsList className="glass w-full justify-start">
          <TabsTrigger value="llm" className="gap-2">
            <Cpu className="h-4 w-4" />
            LLM 模型
          </TabsTrigger>
          <TabsTrigger value="embedding" className="gap-2">
            <Braces className="h-4 w-4" />
            嵌入模型
          </TabsTrigger>
          <TabsTrigger value="vectorstore" className="gap-2">
            <Database className="h-4 w-4" />
            向量库
          </TabsTrigger>
          <TabsTrigger value="retrieval" className="gap-2">
            <Sliders className="h-4 w-4" />
            检索参数
          </TabsTrigger>
        </TabsList>

        <TabsContent value="llm">
          <Card className="glass">
            <CardHeader>
              <CardTitle className="text-lg">语言模型配置</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div>
                <Label className="text-xs text-muted-foreground">供应商</Label>
                <Select
                  value={settings.llm.provider}
                  onValueChange={(value) => {
                    if (typeof value === "string") handleLLMProviderChange(value);
                  }}
                >
                  <SelectTrigger className="mt-2 w-full">
                    <SelectValue placeholder="选择供应商">
                      {llmPreset?.name ?? settings.llm.provider}
                    </SelectValue>
                  </SelectTrigger>
                  <SelectContent>
                    {settings.providers.map((p) => (
                      <SelectItem key={p.id} value={p.id}>
                        {p.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">模型名称</Label>
                <Input
                  value={settings.llm.model_name}
                  onChange={(e) => updateLLM({ model_name: e.target.value })}
                  list="llm-model-options"
                  className="mt-2"
                />
                <datalist id="llm-model-options">
                  {(llmPreset?.llm_models ?? []).map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">Base URL</Label>
                <Input
                  value={settings.llm.base_url}
                  onChange={(e) => updateLLM({ base_url: e.target.value })}
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">API Key</Label>
                <Input
                  type="password"
                  autoComplete="off"
                  value={llmApiKey}
                  onChange={(e) => setLlmApiKey(e.target.value)}
                  placeholder={
                    settings.llm.api_key_set
                      ? `已配置（${settings.llm.api_key_masked}），留空不修改`
                      : "请输入 API Key"
                  }
                  className="mt-2"
                />
                <p className="mt-1 flex items-center gap-1 text-xs text-muted-foreground">
                  <Lock className="h-3 w-3" />
                  默认加密存储，接口仅返回掩码
                </p>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">Temperature</Label>
                <div className="mt-2 flex items-center gap-3">
                  <Slider
                    value={[settings.llm.temperature]}
                    min={0}
                    max={2}
                    step={0.1}
                    className="flex-1"
                    onValueChange={(value) => {
                      const next = Array.isArray(value) ? value[0] : Number(value);
                      if (!Number.isNaN(next)) updateLLM({ temperature: next });
                    }}
                  />
                  <span className="w-8 text-right text-sm font-medium">
                    {settings.llm.temperature.toFixed(1)}
                  </span>
                </div>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">最大 Token 数</Label>
                <Input
                  type="number"
                  min={1}
                  value={settings.llm.max_tokens}
                  onChange={(e) => updateLLM({ max_tokens: fieldNumber(e.target.value) })}
                  className="mt-2"
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="embedding">
          <Card className="glass">
            <CardHeader>
              <CardTitle className="text-lg">嵌入模型配置</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div>
                <Label className="text-xs text-muted-foreground">供应商</Label>
                <Select
                  value={settings.embeddings.provider}
                  onValueChange={(value) => {
                    if (typeof value === "string") handleEmbeddingProviderChange(value);
                  }}
                >
                  <SelectTrigger className="mt-2 w-full">
                    <SelectValue placeholder="选择供应商">
                      {embeddingPreset?.name ?? settings.embeddings.provider}
                    </SelectValue>
                  </SelectTrigger>
                  <SelectContent>
                    {embeddingPresets.map((p) => (
                      <SelectItem key={p.id} value={p.id}>
                        {p.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">模型名称</Label>
                <Input
                  value={settings.embeddings.model_name}
                  onChange={(e) => updateEmbeddings({ model_name: e.target.value })}
                  list="embedding-model-options"
                  className="mt-2"
                />
                <datalist id="embedding-model-options">
                  {(embeddingPreset?.embeddings_models ?? []).map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">Base URL</Label>
                <Input
                  value={settings.embeddings.base_url}
                  onChange={(e) => updateEmbeddings({ base_url: e.target.value })}
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">向量维度</Label>
                <Input
                  type="number"
                  min={1}
                  value={settings.embeddings.dimensions}
                  onChange={(e) =>
                    updateEmbeddings({ dimensions: fieldNumber(e.target.value) })
                  }
                  className="mt-2"
                />
              </div>
              <div className="sm:col-span-2">
                <Label className="text-xs text-muted-foreground">API Key</Label>
                <Input
                  type="password"
                  autoComplete="off"
                  value={embeddingApiKey}
                  onChange={(e) => setEmbeddingApiKey(e.target.value)}
                  placeholder={
                    settings.embeddings.api_key_set
                      ? `已配置（${settings.embeddings.api_key_masked}），留空不修改`
                      : "请输入 API Key"
                  }
                  className="mt-2"
                />
                <p className="mt-1 flex items-center gap-1 text-xs text-muted-foreground">
                  <Lock className="h-3 w-3" />
                  默认加密存储，接口仅返回掩码
                </p>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="vectorstore">
          <Card className="glass">
            <CardHeader>
              <CardTitle className="text-lg">向量库配置</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div>
                <Label className="text-xs text-muted-foreground">类型</Label>
                <Input
                  value={settings.vectorstore.type}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? { ...prev, vectorstore: { ...prev.vectorstore, type: e.target.value } }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">持久化目录</Label>
                <Input
                  value={settings.vectorstore.persist_directory}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? {
                            ...prev,
                            vectorstore: { ...prev.vectorstore, persist_directory: e.target.value },
                          }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">集合名称</Label>
                <Input
                  value={settings.vectorstore.collection_name}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? {
                            ...prev,
                            vectorstore: { ...prev.vectorstore, collection_name: e.target.value },
                          }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">向量维度</Label>
                <Input
                  type="number"
                  min={1}
                  value={settings.vectorstore.embedding_dimensions}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? {
                            ...prev,
                            vectorstore: {
                              ...prev.vectorstore,
                              embedding_dimensions: fieldNumber(e.target.value),
                            },
                          }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="retrieval">
          <Card className="glass">
            <CardHeader>
              <CardTitle className="text-lg">检索参数配置</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div>
                <Label className="text-xs text-muted-foreground">
                  默认检索数量 (k)
                </Label>
                <div className="mt-2 flex items-center gap-3">
                  <Slider
                    value={[settings.retrieval.k]}
                    min={1}
                    max={20}
                    step={1}
                    className="flex-1"
                    onValueChange={(value) => {
                      const next = Array.isArray(value) ? value[0] : Number(value);
                      if (!Number.isNaN(next)) {
                        setSettings((prev) =>
                          prev
                            ? { ...prev, retrieval: { ...prev.retrieval, k: Math.round(next) } }
                            : prev
                        );
                      }
                    }}
                  />
                  <span className="w-8 text-right text-sm font-medium">
                    {settings.retrieval.k}
                  </span>
                </div>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">分数阈值</Label>
                <div className="mt-2 flex items-center gap-3">
                  <Slider
                    value={[settings.retrieval.score_threshold]}
                    min={0}
                    max={1}
                    step={0.05}
                    className="flex-1"
                    onValueChange={(value) => {
                      const next = Array.isArray(value) ? value[0] : Number(value);
                      if (!Number.isNaN(next)) {
                        setSettings((prev) =>
                          prev
                            ? {
                                ...prev,
                                retrieval: { ...prev.retrieval, score_threshold: next },
                              }
                            : prev
                        );
                      }
                    }}
                  />
                  <span className="w-10 text-right text-sm font-medium">
                    {settings.retrieval.score_threshold.toFixed(2)}
                  </span>
                </div>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">分块大小</Label>
                <Input
                  type="number"
                  min={50}
                  value={settings.retrieval.chunk_size}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? {
                            ...prev,
                            retrieval: {
                              ...prev.retrieval,
                              chunk_size: fieldNumber(e.target.value),
                            },
                          }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">分块重叠</Label>
                <Input
                  type="number"
                  min={0}
                  value={settings.retrieval.chunk_overlap}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev
                        ? {
                            ...prev,
                            retrieval: {
                              ...prev.retrieval,
                              chunk_overlap: fieldNumber(e.target.value),
                            },
                          }
                        : prev
                    )
                  }
                  className="mt-2"
                />
              </div>
              <div className="flex items-center justify-between rounded-lg bg-background/50 px-4 py-3 sm:col-span-2">
                <div>
                  <p className="text-sm font-medium">多模态支持</p>
                  <p className="text-xs text-muted-foreground">
                    启用图像内容理解与跨模态查询
                  </p>
                </div>
                <Switch
                  checked={settings.multimodal.enabled}
                  onCheckedChange={(checked) =>
                    setSettings((prev) =>
                      prev ? { ...prev, multimodal: { enabled: checked } } : prev
                    )
                  }
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </motion.div>
  );
}
