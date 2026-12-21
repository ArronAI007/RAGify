import { NextRequest, NextResponse } from "next/server";
import { callBackend, BackendError } from "@/lib/auth/backend";
import { resolveAuthToken } from "@/lib/auth/auth-token";

export async function GET(req: NextRequest) {
  try {
    const token = resolveAuthToken(req);
    const result = await callBackend("/api/tenants", undefined, {
      method: "GET", timeout: 15_000, headers: { Authorization: `Bearer ${token}` },
    });
    return NextResponse.json(result);
  } catch (e) {
    const status = e instanceof BackendError ? e.status : 401;
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status });
  }
}
