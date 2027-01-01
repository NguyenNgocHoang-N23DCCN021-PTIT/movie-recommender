import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Search, X } from 'lucide-react';
import { formatNumber } from './format';
import { PAGE_SIZE } from './usePagedList';

export const inputClass =
  'w-full px-3 py-2 rounded-lg bg-obsidian border border-white/15 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500';

const BUTTON_STYLES = {
  primary: 'bg-rose-600 hover:bg-rose-500 text-white',
  quiet: 'bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200',
  danger: 'bg-white/5 hover:bg-rose-600/20 border border-rose-500/40 text-rose-300',
};

export function Button({ variant = 'quiet', className = '', type = 'button', ...props }) {
  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-sm font-semibold transition disabled:opacity-40 disabled:cursor-not-allowed ${BUTTON_STYLES[variant]} ${className}`}
      {...props}
    />
  );
}

export function Badge({ className = 'bg-white/10 text-slate-300', children }) {
  return <span className={`px-2 py-0.5 rounded-md text-xs font-semibold whitespace-nowrap ${className}`}>{children}</span>;
}

export function Message({ tone = 'error', children }) {
  if (!children) return null;
  const style = tone === 'error' ? 'bg-rose-500/15 border-rose-500/35 text-rose-200' : 'bg-emerald-500/15 border-emerald-500/35 text-emerald-200';
  return (
    <p role={tone === 'error' ? 'alert' : 'status'} className={`px-4 py-2.5 rounded-lg border text-sm ${style}`}>
      {children}
    </p>
  );
}

export function PageHeader({ title, description, children }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-2xl font-extrabold text-white">{title}</h1>
        {description && <p className="text-sm text-slate-400 mt-1">{description}</p>}
      </div>
      {children}
    </div>
  );
}

/** Ô tìm kiếm chỉ báo ra ngoài khi người dùng ngừng gõ một chút. */
export function SearchBox({ label, onSearch }) {
  const [text, setText] = useState('');
  const onSearchRef = useRef(onSearch);
  onSearchRef.current = onSearch;
  useEffect(() => {
    const timer = setTimeout(() => onSearchRef.current(text.trim()), 300);
    return () => clearTimeout(timer);
  }, [text]);
  return (
    <div className="relative flex-1 min-w-[220px] max-w-md">
      <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
      <input
        type="search"
        aria-label={label}
        placeholder={label}
        maxLength={100}
        value={text}
        onChange={(e) => setText(e.target.value)}
        className={`${inputClass} pl-9`}
      />
    </div>
  );
}

export function FilterButtons({ options, value, onChange }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
          className={`px-3 py-2 rounded-lg text-sm font-semibold border transition ${
            value === option.value ? 'bg-white/15 border-white/25 text-white' : 'border-white/10 text-slate-400 hover:text-white'
          }`}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** Khung danh sách: tự lo lúc đang tải, lúc lỗi, lúc trống và phần chuyển trang. */
export function PagedList({ list, emptyText, renderItem }) {
  const { items, total, loading, error, page, setPage, reload } = list;
  if (error) {
    return (
      <div className="space-y-3">
        <Message>{error}</Message>
        <Button onClick={reload}>Thử lại</Button>
      </div>
    );
  }
  if (!items.length) {
    return <p className="py-12 text-center text-sm text-slate-400">{loading ? 'Đang tải…' : emptyText}</p>;
  }
  const lastPage = Math.max(0, Math.ceil(total / PAGE_SIZE) - 1);
  return (
    <div className={loading ? 'opacity-60 transition' : 'transition'}>
      <ul className="rounded-xl border border-white/10 divide-y divide-white/10 bg-surface">
        {items.map((item) => (
          <li key={item.id} className="p-4">
            {renderItem(item)}
          </li>
        ))}
      </ul>
      <div className="flex items-center justify-between gap-3 mt-3 text-sm text-slate-400">
        <span>
          {formatNumber(page * PAGE_SIZE + 1)}–{formatNumber(page * PAGE_SIZE + items.length)} trong {formatNumber(total)}
        </span>
        <div className="flex gap-2">
          <Button disabled={page === 0 || loading} onClick={() => setPage(page - 1)} aria-label="Trang trước">
            <ChevronLeft className="w-4 h-4" />
          </Button>
          <Button disabled={page >= lastPage || loading} onClick={() => setPage(page + 1)} aria-label="Trang sau">
            <ChevronRight className="w-4 h-4" />
          </Button>
        </div>
      </div>
    </div>
  );
}

export function Dialog({ title, onClose, wide = false, children }) {
  const panelRef = useRef(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    const previousFocus = document.activeElement;
    panelRef.current?.querySelector('input, textarea, button')?.focus();
    const onKeyDown = (e) => e.key === 'Escape' && onCloseRef.current();
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      previousFocus?.focus?.();
    };
  }, []);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80">
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={`w-full ${wide ? 'max-w-3xl' : 'max-w-md'} max-h-[92vh] overflow-y-auto rounded-2xl bg-surface border border-white/15 p-6 space-y-4`}
      >
        <div className="flex items-start justify-between gap-3">
          <h2 className="text-lg font-bold text-white">{title}</h2>
          <button type="button" onClick={onClose} aria-label="Đóng" className="order-last p-1 text-slate-400 hover:text-white">
            <X className="w-5 h-5" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function Field({ label, hint, children }) {
  return (
    <label className="block space-y-1">
      <span className="block text-sm font-semibold text-slate-300">{label}</span>
      {children}
      {hint && <span className="block text-xs text-slate-500">{hint}</span>}
    </label>
  );
}

/**
 * Hộp xác nhận cho mọi thao tác quản trị.
 * `action`: { title, description, confirmLabel, needsReason, needsPassword, option, run({ reason, password, optionChecked }) }
 */
export function ConfirmDialog({ action, onClose, onDone }) {
  const [reason, setReason] = useState('');
  const [password, setPassword] = useState('');
  const [optionChecked, setOptionChecked] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      await action.run({ reason: reason.trim(), password, optionChecked });
      onDone(action.doneText);
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };

  return (
    <Dialog title={action.title} onClose={onClose}>
      <form onSubmit={submit} className="space-y-4">
        <p className="text-sm text-slate-300">{action.description}</p>
        {action.needsReason && (
          <Field label="Lý do" hint="Được lưu vào nhật ký.">
            <input required minLength={3} maxLength={300} value={reason} onChange={(e) => setReason(e.target.value)} className={inputClass} />
          </Field>
        )}
        {action.option && (
          <label className="flex items-center gap-2 text-sm text-slate-300">
            <input type="checkbox" checked={optionChecked} onChange={(e) => setOptionChecked(e.target.checked)} className="accent-rose-600" />
            {action.option}
          </label>
        )}
        {action.needsPassword && (
          <Field label="Mật khẩu của bạn">
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className={inputClass}
            />
          </Field>
        )}
        <Message>{error}</Message>
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>Hủy</Button>
          <Button type="submit" variant="primary" disabled={busy}>
            {busy ? 'Đang xử lý…' : action.confirmLabel}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
