"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import {
  LayoutDashboard,
  Database,
  MessageSquare,
  Settings,
  Users,
  Sparkles,
  Menu,
  Trash2,
  Plus,
} from "lucide-react";
import { toast } from "sonner";
import {
  listConversations,
  deleteConversation,
  isAbortError,
} from "@/lib/api";
import type { ConversationSummary } from "@/types";
import { groupConversationsByDate } from "@/lib/qa-layout";
import { WorkspaceSwitcher, type TenantSummary } from "@/components/layout/workspace-switcher";
import { UserMenu, type CurrentUser } from "@/components/layout/user-menu";

function Brand() {
  return (
    <div className="flex h-16 items-center gap-3 border-b border-border px-6">
      <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/10">
        <Sparkles className="h-5 w-5 text-primary" />
      </div>
      <div>
        <h1 className="text-lg font-semibold tracking-tight">RAGify</h1>
        <p className="text-xs text-muted-foreground">企业智能知识库</p>
      </div>
    </div>
  );
}

function buildNavItems(tenantId: string) {
  return [
    { href: `/w/${tenantId}/dashboard`, label: "仪表盘", icon: LayoutDashboard },
    { href: `/w/${tenantId}/knowledge-base`, label: "知识库", icon: Database },
    { href: `/w/${tenantId}/qa`, label: "智能问答", icon: MessageSquare },
    { href: `/w/${tenantId}/members`, label: "成员", icon: Users },
    { href: `/w/${tenantId}/settings`, label: "系统设置", icon: Settings },
  ];
}

function NavLinks({
  pathname,
  tenantId,
  onNavigate,
  conversations,
  currentConversationId,
  onDeleteConversation,
}: {
  pathname: string;
  tenantId: string;
  onNavigate?: () => void;
  conversations: ConversationSummary[];
  currentConversationId: string | null;
  onDeleteConversation: (id: string) => void;
}) {
  const navItems = buildNavItems(tenantId);
  const groups = useMemo(
    () => groupConversationsByDate(conversations),
    [conversations]
  );
  return (
    <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
      {navItems.map((item) => {
        const isQA = item.href.endsWith("/qa");
        const isActive = pathname === item.href || pathname.startsWith(`${item.href}/`);
        const href = isQA ? `/w/${tenantId}/qa?new=1` : item.href;
        return (
          <div key={item.href}>
            <Link
              href={href}
              onClick={() => {
                if (isQA) {
                  window.dispatchEvent(new Event("ragify:new-conversation"));
                }
                onNavigate?.();
              }}
              className={cn(
                "flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors duration-200",
                isActive
                  ? "bg-primary/10 text-primary"
                  : "text-muted-foreground hover:bg-accent hover:text-foreground"
              )}
            >
              <item.icon className="h-4 w-4" />
              {item.label}
              {isQA ? (
                <span
                  title="新建会话"
                  className="ml-auto flex shrink-0 items-center"
                >
                  <Plus className="h-4 w-4" aria-hidden="true" />
                </span>
              ) : (
                isActive && (
                  <div className="ml-auto h-1.5 w-1.5 rounded-full bg-primary" />
                )
              )}
            </Link>
            {isQA && (
              <div className="ml-3 mt-1 space-y-2 border-l border-border pl-3">
                {conversations.length === 0 ? (
                  <p className="px-2 py-1.5 text-xs text-muted-foreground/70">
                    暂无历史会话
                  </p>
                ) : (
                  groups
                    .filter((group) => group.items.length > 0)
                    .map((group) => (
                      <div key={group.key} className="space-y-0.5">
                        <p className="px-2 py-1 text-[11px] font-medium text-muted-foreground/70">
                          {group.label}
                        </p>
                        {group.items.map((conv) => {
                          const active = currentConversationId === conv.id;
                          return (
                            <div
                              key={conv.id}
                              className={cn(
                                "group flex items-center gap-1 rounded-md pr-1 transition-colors",
                                active ? "bg-primary/10" : "hover:bg-accent"
                              )}
                            >
                              <Link
                                href={`/w/${tenantId}/qa?c=${conv.id}`}
                                onClick={onNavigate}
                                title={conv.title}
                                className={cn(
                                  "min-w-0 flex-1 truncate px-2 py-1.5 text-xs",
                                  active
                                    ? "font-medium text-primary"
                                    : "text-muted-foreground hover:text-foreground"
                                )}
                              >
                                {conv.title}
                              </Link>
                              <button
                                type="button"
                                aria-label="删除会话"
                                onClick={(e) => {
                                  e.preventDefault();
                                  e.stopPropagation();
                                  onDeleteConversation(conv.id);
                                }}
                                className="shrink-0 rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:text-destructive group-hover:opacity-100"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    ))
                )}
              </div>
            )}
          </div>
        );
      })}
    </nav>
  );
}

export function Sidebar({
  tenants,
  currentTenantId,
  user,
}: {
  tenants: TenantSummary[];
  currentTenantId: string;
  user: CurrentUser;
}) {
  const pathname = usePathname();
  const router = useRouter();
  const searchParams = useSearchParams();
  const currentConversationId = searchParams.get("c");
  const [open, setOpen] = useState(false);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    (async () => {
      try {
        const res = await listConversations(currentTenantId, controller.signal);
        if (!controller.signal.aborted) setConversations(res.conversations);
      } catch (e) {
        if (isAbortError(e)) return;
        toast.error("加载历史会话失败", {
          description: e instanceof Error ? e.message : "请重试",
        });
      }
    })();
    const handleUpdate = () => {
      (async () => {
        try {
          const res = await listConversations(currentTenantId);
          if (!controller.signal.aborted) setConversations(res.conversations);
        } catch (e) {
          if (isAbortError(e)) return;
          toast.error("加载历史会话失败", {
            description: e instanceof Error ? e.message : "请重试",
          });
        }
      })();
    };
    window.addEventListener("ragify:conversations-updated", handleUpdate);
    return () => {
      controller.abort();
      window.removeEventListener("ragify:conversations-updated", handleUpdate);
    };
  }, [currentTenantId]);

  async function handleDeleteConversation(conversationId: string) {
    try {
      await deleteConversation(currentTenantId, conversationId);
      setConversations((prev) => prev.filter((c) => c.id !== conversationId));
      window.dispatchEvent(new Event("ragify:conversations-updated"));
      if (currentConversationId === conversationId && pathname === `/w/${currentTenantId}/qa`) {
        router.push(`/w/${currentTenantId}/qa?new=1`);
      }
      toast.success("会话已删除");
    } catch (e) {
      toast.error("删除会话失败", {
        description: e instanceof Error ? e.message : "请重试",
      });
    }
  }

  return (
    <>
      {/* 桌面端：固定侧边栏 */}
      <aside className="fixed left-0 top-0 z-40 hidden h-screen w-64 flex-col border-r border-border bg-sidebar lg:flex">
        <Brand />
        <WorkspaceSwitcher tenants={tenants} currentTenantId={currentTenantId} />
        <NavLinks
          pathname={pathname}
          tenantId={currentTenantId}
          conversations={conversations}
          currentConversationId={currentConversationId}
          onDeleteConversation={(id) => void handleDeleteConversation(id)}
        />
        <div className="border-t border-border p-3">
          <UserMenu user={user} />
        </div>
      </aside>

      {/* 移动端：顶部栏 + 抽屉导航 */}
      <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-border bg-sidebar px-4 lg:hidden">
        <Sheet open={open} onOpenChange={setOpen}>
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setOpen(true)}
            aria-label="打开导航菜单"
          >
            <Menu className="h-5 w-5" />
          </Button>
          <SheetContent side="left" className="flex w-64 flex-col p-0 sm:max-w-xs">
            <SheetHeader className="sr-only">
              <SheetTitle>导航菜单</SheetTitle>
            </SheetHeader>
            <Brand />
            <WorkspaceSwitcher tenants={tenants} currentTenantId={currentTenantId} />
            <NavLinks
              pathname={pathname}
              tenantId={currentTenantId}
              onNavigate={() => setOpen(false)}
              conversations={conversations}
              currentConversationId={currentConversationId}
              onDeleteConversation={(id) => void handleDeleteConversation(id)}
            />
            <div className="border-t border-border p-3">
              <UserMenu user={user} />
            </div>
          </SheetContent>
        </Sheet>
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary/10">
          <Sparkles className="h-4 w-4 text-primary" />
        </div>
        <h1 className="text-base font-semibold tracking-tight">RAGify</h1>
      </header>
    </>
  );
}
