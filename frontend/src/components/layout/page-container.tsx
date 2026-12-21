/**
 * 非问答页的统一居中限宽内容容器。
 *
 * @param children 页面内容
 */
export function PageContainer({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      {children}
    </div>
  );
}
