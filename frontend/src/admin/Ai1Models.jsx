import React, { useState } from 'react';
import { Check } from 'lucide-react';
import { adminApi } from './adminApi';
import { describeOutcome } from './ai1Labels';
import { formatDuration, formatScore } from './format';
import TrialForm from './TrialForm';
import { Badge, Button, ConfirmDialog, Message } from './ui';

export function ScoreBar({ label, accuracy, isStrong = true }) {
  return (
    <div className="text-sm">
      <div className="flex justify-between gap-3">
        <span className="text-slate-300">{label}</span>
        <span className="font-bold text-white tabular-nums">{formatScore(accuracy)}%</span>
      </div>
      <div className="h-2 mt-1 rounded-full bg-white/10 overflow-hidden">
        <div className={`h-full rounded-full ${isStrong ? 'bg-rose-500' : 'bg-slate-500'}`} style={{ width: `${accuracy}%` }} />
      </div>
    </div>
  );
}

function ModelCard({ choice, onUse }) {
  return (
    <li className={`p-4 rounded-xl border flex flex-col gap-3 ${choice.running ? 'border-rose-500 bg-rose-600/15' : 'border-white/10 bg-obsidian'}`}>
      <div>
        <div className="flex items-start justify-between gap-2">
          <span className="font-bold text-white">{choice.name}</span>
          {choice.running && <Badge className="bg-emerald-500/20 text-emerald-200">Đang chạy</Badge>}
        </div>
        <p className="text-sm text-slate-300 mt-1">{choice.idea}</p>
      </div>
      {choice.scores.map((score) => (
        <ScoreBar key={score.label} {...score} isStrong={choice.running} />
      ))}
      <p className="text-sm text-slate-400">{choice.why}</p>
      <div className="mt-auto">
        {choice.running && (
          <span className="flex items-center gap-1.5 text-sm font-semibold text-emerald-300 py-2">
            <Check className="w-4 h-4" /> Hệ thống đang dùng mô hình này
          </span>
        )}
        {!choice.running && !choice.runnable && <span className="block text-sm text-slate-500 py-2">Chỉ xem điểm</span>}
        {!choice.running && choice.runnable && (
          <>
            <Button disabled={Boolean(choice.problem)} onClick={onUse} className="w-full">
              Dùng mô hình này
            </Button>
            {choice.problem && <p className="text-sm text-amber-200 mt-2">{choice.problem}</p>}
          </>
        )}
      </div>
    </li>
  );
}

function Comparison({ task }) {
  const [text, setText] = useState('');
  const [tried, setTried] = useState(null); // { text, outcomes }
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState('');
  const run = async (sentence) => {
    setText(sentence);
    setIsBusy(true);
    setError('');
    try {
      const { outcomes } = await adminApi.compareAi1Models(task.id, sentence);
      setTried({ text: sentence, outcomes });
    } catch (err) {
      setError(err.message);
    }
    setIsBusy(false);
  };
  const choiceOf = (id) => task.choices.find((choice) => choice.id === id);
  return (
    <div className="space-y-3 pt-4 border-t border-white/10">
      <h3 className="font-bold text-sm text-white">Thử một câu trên mọi mô hình</h3>
      <TrialForm label="Câu để so sánh" text={text} onText={setText} examples={task.examples} isBusy={isBusy} submitLabel="So sánh" onRun={run} />
      <Message>{error}</Message>
      {tried && (
        <div className="rounded-lg border border-white/10 overflow-hidden" aria-live="polite">
          <p className="px-4 py-3 text-sm text-slate-300 bg-white/5 break-words">Câu: {tried.text}</p>
          <ul className="divide-y divide-white/10">
            {tried.outcomes.map(({ id, result, ms, problem }) => (
              <li key={id} className="px-4 py-3 grid sm:grid-cols-[13rem_1fr_auto] gap-x-4 gap-y-1 text-sm">
                <span className="font-semibold text-white">
                  {choiceOf(id).name} {choiceOf(id).running && <span className="text-emerald-300 font-normal">(đang chạy)</span>}
                </span>
                <span className="text-slate-200 break-words">{result ? describeOutcome(task.id, result) : problem}</span>
                <span className="text-slate-400 tabular-nums">{result && formatDuration(ms)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function TaskBlock({ task, onUse }) {
  return (
    <section aria-label={task.name} className="p-5 rounded-xl bg-surface border border-white/10 space-y-4">
      <div>
        <h2 className="text-lg font-bold text-white">{task.name}</h2>
        <p className="text-sm text-slate-300">{task.job}</p>
        {task.measured_on && <p className="text-sm text-slate-500">Điểm đo trên {task.measured_on}.</p>}
      </div>
      {task.fallback_reason && <Message>{`${task.fallback_reason} Mô hình được chọn không chạy được nên đang dùng bản thay thế.`}</Message>}
      <ul className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {task.choices.map((choice) => (
          <ModelCard key={choice.id} choice={choice} onUse={() => onUse(task, choice)} />
        ))}
      </ul>
      <details className="text-sm">
        <summary className="cursor-pointer text-slate-400 hover:text-white">Xem thêm: làm được gì và chi tiết kỹ thuật</summary>
        <ul className="list-disc pl-5 mt-2 space-y-1 text-slate-300">
          {task.abilities.map((ability) => (
            <li key={ability}>{ability}</li>
          ))}
        </ul>
        <p className="mt-2 text-slate-400">{task.details}</p>
      </details>
      <Comparison task={task} />
    </section>
  );
}

const switchAction = (task, choice) => ({
  title: `Dùng ${choice.name}?`,
  description: `Phần "${task.name}" của mọi người dùng sẽ chạy bằng ${choice.name} ngay từ câu tiếp theo. Bạn đổi lại được bất cứ lúc nào.`,
  confirmLabel: 'Dùng mô hình này',
  doneText: `${task.name}: đã chuyển sang ${choice.name}.`,
  run: () => adminApi.switchAi1Model(task.id, choice.id),
});

const RESET_ACTION = {
  title: 'Đưa mọi mô hình về mặc định?',
  description: 'AI 1 sẽ dùng lại bộ mô hình đã chọn sau khi so điểm.',
  confirmLabel: 'Về mặc định',
  doneText: 'AI 1 đã về bộ mô hình mặc định.',
  run: adminApi.resetAi1Models,
};

export default function Ai1Models({ card, onChanged, onNotify }) {
  const [action, setAction] = useState(null);
  return (
    <div className="space-y-6">
      <div className="p-4 rounded-xl border border-white/10 flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-slate-200">
          {card.is_default ? 'Đang dùng bộ mô hình mặc định, đã chọn sau khi so điểm.' : 'Đang dùng bộ mô hình do quản trị viên chọn, điểm có thể thấp hơn mặc định.'}
        </p>
        {!card.is_default && <Button onClick={() => setAction(RESET_ACTION)}>Về mặc định</Button>}
      </div>
      {card.tasks.map((task) => (
        <TaskBlock key={task.id} task={task} onUse={(chosenTask, choice) => setAction(switchAction(chosenTask, choice))} />
      ))}
      {action && (
        <ConfirmDialog
          action={action}
          onClose={() => setAction(null)}
          onDone={() => {
            onNotify(action.doneText);
            setAction(null);
            onChanged();
          }}
        />
      )}
    </div>
  );
}
