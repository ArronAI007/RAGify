import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { callBackend } from "@/lib/auth/backend";
import { AUTH_COOKIE_NAME } from "@/lib/auth/auth-cookie";
import { Sidebar } from "@/components/layout/sidebar";
import type { CurrentUser } from "@/components/layout/user-menu";
import type { TenantSummary } from "@/components/layout/workspace-switcher";

export default async function WorkspaceLayout({
  children,
  params,
}: {
  children: React.ReactNode;
  params: Promise<{ tenantId: string }>;
}) {
  const { tenantId } = await params;
  const token = (await cookies()).get(AUTH_COOKIE_NAME)?.value;
  if (!token) {
    redirect("/login");
  }

  let tenants: TenantSummary[];
  let user: CurrentUser;
  try {
    const authHeaders = { Authorization: `Bearer ${token}` };
    [tenants, user] = await Promise.all([
      callBackend<TenantSummary[]>("/api/tenants", undefined, {
        method: "GET",
        timeout: 15_000,
        headers: authHeaders,
      }),
      callBackend<CurrentUser>("/api/auth/me", undefined, {
        method: "GET",
        timeout: 15_000,
        headers: authHeaders,
      }),
    ]);
  } catch {
    redirect("/login");
  }

  if (tenants.length === 0) {
    redirect("/login");
  }
  if (!tenants.some((t) => t.id === tenantId)) {
    redirect(`/w/${tenants[0].id}/dashboard`);
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden lg:flex-row">
      <Sidebar tenants={tenants} currentTenantId={tenantId} user={user} />
      <main className="min-h-0 flex-1 overflow-auto lg:ml-64">
        {children}
      </main>
    </div>
  );
}
