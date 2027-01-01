import React from 'react';
import { Button, inputClass } from './ui';

/** Ô gõ một câu để chạy thử, kèm vài câu mẫu bấm là chạy. */
export default function TrialForm({ label, text, onText, examples, isBusy, submitLabel, onRun }) {
  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        onRun(text);
      }}
    >
      <div className="flex gap-2">
        <input aria-label={label} placeholder="Gõ một câu hoặc bấm câu mẫu bên dưới" maxLength={600} value={text} onChange={(event) => onText(event.target.value)} className={inputClass} />
        <Button type="submit" variant="primary" disabled={isBusy || !text.trim()} className="whitespace-nowrap">
          {isBusy ? 'Đang chạy' : submitLabel}
        </Button>
      </div>
      <div className="flex flex-wrap gap-2">
        {examples.map((example) => (
          <Button key={example} disabled={isBusy} onClick={() => onRun(example)} className="text-left font-normal">
            {example}
          </Button>
        ))}
      </div>
    </form>
  );
}
