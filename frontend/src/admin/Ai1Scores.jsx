import React from 'react';
import { ScoreBar } from './Ai1Models';
import { formatNumber, formatScore } from './format';

export default function Ai1Scores({ measured, versions, isDefault }) {
  const { accuracy, micro_f1: microF1, macro_f1: macroF1 } = measured.overall;
  return (
    <div className="grid lg:grid-cols-2 gap-6 items-start">
      <section className="p-5 rounded-xl bg-surface border border-white/10 space-y-4">
        <h2 className="text-lg font-bold text-white">AI 1 đang ở mức nào</h2>
        <div>
          <p className="text-4xl font-extrabold text-white">{formatScore(accuracy)}%</p>
          <p className="text-sm text-slate-400">
            đúng trung bình 9 hạng mục bên dưới. Micro F1 {formatScore(microF1)}%, Macro F1 {formatScore(macroF1)}%.
          </p>
        </div>
        {!isDefault && <p className="text-sm text-amber-200">Điểm này đo với bộ mô hình mặc định. Hiện bạn đang dùng bộ khác nên điểm thật sẽ khác.</p>}
        <div className="space-y-3">
          {measured.categories.map((category) => (
            <ScoreBar key={category.key} label={`${category.name} (${formatNumber(category.questions)} câu)`} accuracy={category.accuracy} />
          ))}
        </div>
        <p className="text-sm text-slate-400">
          {measured.how} {measured.caveat}
        </p>
      </section>
      <section className="p-5 rounded-xl bg-surface border border-white/10 space-y-4">
        <h2 className="text-lg font-bold text-white">Chatbot qua từng phiên bản</h2>
        <div className="space-y-3">
          {versions.list.map((version) => (
            <ScoreBar key={version.name} label={version.name} accuracy={version.accuracy} isStrong={version.chosen} />
          ))}
        </div>
        <p className="text-sm text-slate-400">{versions.note}</p>
      </section>
    </div>
  );
}
