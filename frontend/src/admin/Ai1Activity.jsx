import React from 'react';
import { ChevronDown, Loader2 } from 'lucide-react';
import { KIND_LABELS, STEPS, describeResult } from './ai1Labels';
import { formatDuration, formatTime } from './format';
import { Badge } from './ui';

const stepOf = (step) => STEPS[step.name] || { label: step.name, explain: () => '' };
const stepColor = (step) => (step.ms === null ? 'bg-amber-400 text-black animate-pulse' : step.failed || step.blocked ? 'bg-rose-500 text-white' : 'bg-emerald-400 text-black');

/** Các bước theo đúng thứ tự máy đã chạy. Bước không ảnh hưởng tới câu này thì viết gọn và mờ đi. */
function StepList({ entry }) {
  return (
    <ol className="space-y-2">
      {entry.steps.map((step, index) => {
        const { label, explain, isQuiet } = stepOf(step);
        const isMinor = step.ms !== null && !step.failed && Boolean(isQuiet?.(step));
        return (
          <li key={index} className={`flex items-start gap-3 rounded-lg border px-3 text-sm ${isMinor ? 'border-transparent py-1' : 'border-white/10 bg-obsidian py-3'}`}>
            <span className={`w-6 h-6 shrink-0 rounded-full flex items-center justify-center text-xs font-bold ${isMinor ? 'bg-white/5 text-slate-500' : stepColor(step)}`}>{index + 1}</span>
            <div className="flex-1 min-w-0 break-words pt-0.5">
              <span className={isMinor ? 'text-slate-400' : 'font-semibold text-white'}>{label}</span>
              <p className={isMinor ? 'text-slate-500' : 'text-slate-300 mt-0.5'}>{explain(step, entry)}</p>
            </div>
            <span className="pt-0.5 text-slate-400 tabular-nums whitespace-nowrap">{step.ms === null ? 'đang chạy' : formatDuration(step.ms)}</span>
          </li>
        );
      })}
    </ol>
  );
}

function RequestRow({ entry, isOpen, isRunning, onToggle }) {
  const currentStep = entry.steps.filter((step) => step.ms === null).pop();
  return (
    <li>
      <button type="button" aria-expanded={isOpen} onClick={onToggle} className="w-full p-4 flex items-start gap-3 text-left hover:bg-white/[0.03]">
        {isRunning && <Loader2 className="w-4 h-4 mt-0.5 shrink-0 text-amber-300 animate-spin" />}
        <div className="flex-1 min-w-0 text-sm">
          <p className="text-white font-semibold break-words">{entry.text}</p>
          <div className="flex flex-wrap items-center gap-2 mt-1.5 text-slate-400">
            <Badge>{KIND_LABELS[entry.kind]}</Badge>
            {entry.trial && <Badge className="bg-sky-500/20 text-sky-200">Câu thử</Badge>}
            {isRunning ? <span className="text-amber-200">{currentStep ? stepOf(currentStep).label : 'Đang xử lý'}</span> : <span>{formatTime(entry.started_at)}</span>}
          </div>
        </div>
        <span className="text-sm text-slate-300 tabular-nums whitespace-nowrap">{formatDuration(entry.total_ms)}</span>
        <ChevronDown className={`w-4 h-4 mt-0.5 shrink-0 text-slate-500 transition ${isOpen ? 'rotate-180' : ''}`} />
      </button>
      {isOpen && (
        <div className="px-4 pb-4 space-y-4">
          <StepList entry={entry} />
          {isRunning ? (
            <p className="text-sm text-amber-200">Đang xử lý, chưa có kết quả.</p>
          ) : (
            <dl className="rounded-lg bg-emerald-500/10 border border-emerald-500/25 p-4 grid sm:grid-cols-[8rem_1fr] gap-x-3 gap-y-1.5 text-sm">
              {describeResult(entry).map(([label, value]) => (
                <React.Fragment key={label}>
                  <dt className="text-emerald-200">{label}</dt>
                  <dd className="text-slate-100 break-words whitespace-pre-wrap mb-1 sm:mb-0">{value}</dd>
                </React.Fragment>
              ))}
            </dl>
          )}
        </div>
      )}
    </li>
  );
}

export default function Ai1Activity({ running, recent, openId, onOpen }) {
  const entries = [...running, ...recent];
  if (!entries.length) return <p className="text-sm text-slate-400">Chưa có câu nào. Bạn gõ thử một câu ở trên hoặc nhắn cho chatbot ở trang xem phim.</p>;
  const shownId = entries.some((entry) => entry.id === openId) || openId === null ? openId : entries[0].id;
  return (
    <ul className="rounded-xl border border-white/10 divide-y divide-white/10 bg-surface overflow-hidden">
      {entries.map((entry, index) => (
        <RequestRow
          key={entry.id}
          entry={entry}
          isOpen={entry.id === shownId}
          isRunning={index < running.length}
          onToggle={() => onOpen(entry.id === shownId ? null : entry.id)}
        />
      ))}
    </ul>
  );
}
