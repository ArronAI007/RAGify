import { NextRequest, NextResponse } from "next/server";
import { callBackend, BackendError } from "@/lib/auth/backend";
import { resolveAuthToken } from "@/lib/auth/auth-token";

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ tenantId: string; conversationId: string }> }
) {
  try {
    const token = resolveAuthToken(req);
    const { tenantId, conversationId } = await params;
    const result = await callBackend(
      `/api/tenants/${tenantId}/conversations/${conversationId}`,
      undefined,
      { method: "GET", timeout: 15_000, headers: { Authorization: `Bearer ${token}` } }
    );
    return NextResponse.json(result);
  } catch (e) {
    const status = e instanceof BackendError ? e.status : 401;
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status });
  }
}

export async function PUT(
  req: NextRequest,
  { params }: { params: Promise<{ tenantId: string; conversationId: string }> }
) {
  try {
    const token = resolveAuthToken(req);
    const { tenantId, conversationId } = await params;
    const payload = await req.json();
    const result = await callBackend(
      `/api/tenants/${tenantId}/conversations/${conversationId}`,
      payload,
      { method: "PUT", timeout: 15_000, headers: { Authorization: `Bearer ${token}` } }
    );
    return NextResponse.json(result);
  } catch (e) {
    const status = e instanceof BackendError ? e.status : 401;
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status });
  }
}

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ tenantId: string; conversationId: string }> }
) {
  try {
    const token = resolveAuthToken(req);
    const { tenantId, conversationId } = await params;
    const result = await callBackend(
      `/api/tenants/${tenantId}/conversations/${conversationId}`,
      undefined,
      { method: "DELETE", timeout: 15_000, headers: { Authorization: `Bearer ${token}` } }
    );
    return NextResponse.json(result);
  } catch (e) {
    const status = e instanceof BackendError ? e.status : 401;
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status });
  }
}
