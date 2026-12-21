export function isAbortError(e: unknown): boolean {
  return e instanceof Error && e.name === "AbortError";
}

export async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (res.status === 401) {
    window.location.href = "/login";
    throw new Error("未登录");
  }
  if (!res.ok) {
    const body = await res.text();
    let message = body || `${res.status} ${res.statusText}`;
    try {
      const parsed = JSON.parse(body);
      if (typeof parsed.detail === "string") message = parsed.detail;
      else if (typeof parsed.error === "string") message = parsed.error;
    } catch {
      // 非 JSON 响应，直接用原始文本
    }
    throw new Error(message);
  }
  return res.json();
}
