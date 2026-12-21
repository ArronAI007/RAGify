"use client";

import { BookOpen, Loader2, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from "@/components/ui/dialog";

// ── Dialog components ──────────────────────────────────────────────

export function CreateKBDialog({
  open, setOpen, name, setName, desc, setDesc, loading, onConfirm,
}: {
  open: boolean; setOpen: (v: boolean) => void;
  name: string; setName: (v: string) => void;
  desc: string; setDesc: (v: string) => void;
  loading: boolean; onConfirm: () => void;
}) {
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-primary" />
            创建知识库
          </DialogTitle>
        </DialogHeader>
        <div className="space-y-5 py-2">
          <div className="space-y-2">
            <Label htmlFor="kb-name">名称 <span className="text-destructive">*</span></Label>
            <Input
              id="kb-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如：技术文档、产品手册、合同存档"
              onKeyDown={(e) => e.key === "Enter" && onConfirm()}
              autoFocus
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="kb-desc">描述</Label>
            <Textarea
              id="kb-desc"
              value={desc}
              onChange={(e) => setDesc(e.target.value)}
              placeholder="简要描述该知识库的用途和内容范围"
              rows={3}
            />
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)} disabled={loading}>
            取消
          </Button>
          <Button onClick={onConfirm} disabled={!name.trim() || loading}>
            {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
            创建知识库
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function DeleteKBDialog({
  open, setOpen, kbName, loading, onConfirm,
}: {
  open: boolean; setOpen: (v: boolean) => void;
  kbName: string; loading: boolean; onConfirm: () => void;
}) {
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Trash2 className="h-5 w-5 text-destructive" />
            删除知识库
          </DialogTitle>
        </DialogHeader>
        <div className="py-2">
          <p className="text-sm text-muted-foreground leading-relaxed">
            确定要删除知识库 <strong className="text-foreground">「{kbName}」</strong> 吗？
          </p>
          <p className="mt-2 text-sm text-muted-foreground leading-relaxed">
            该操作将永久删除知识库中的所有文档和向量索引，<span className="text-destructive font-medium">不可撤销</span>。
          </p>
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)} disabled={loading}>
            取消
          </Button>
          <Button variant="destructive" onClick={onConfirm} disabled={loading}>
            {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
            确认删除
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
