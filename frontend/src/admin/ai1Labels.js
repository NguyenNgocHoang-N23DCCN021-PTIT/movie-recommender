const percent = (share) => `${Math.round(share * 100)}%`;
const similarity = (value) => value.toLocaleString('vi-VN', { maximumFractionDigits: 3 });
const isRejected = (step, entry) => step.purpose !== 'read_request' && entry.result && !entry.result.written_by_qwen;

export const KIND_LABELS = {
  chat: 'Chatbot',
  search: 'Tìm kiếm',
  sentiment: 'Bình luận',
  filter: 'Bộ lọc',
  review: 'Nhận xét phim',
};

const INTENT_LABELS = {
  recommend_movie: 'Tìm hoặc hỏi về phim',
  clarify_movie: 'Chưa đủ ý hoặc kho không có, chatbot hỏi lại',
  chitchat: 'Trò chuyện, ngoài phim hoặc câu không nhận',
};

const QWEN_JOBS = {
  chat: 'trả lời trò chuyện',
  intro: 'viết lời dẫn',
  review: 'viết nhận xét phim',
  read_request: 'đoán giúp câu khó đọc',
};

const UNDERSTOOD_LABELS = {
  included_genres: 'thể loại',
  excluded_genres: 'tránh',
  countries: 'nước',
  excluded_countries: 'tránh nước',
  moods: 'tâm trạng',
  referenced_titles: 'nhắc tới phim',
};

const conditionsOf = (result) =>
  Object.entries(UNDERSTOOD_LABELS)
    .filter(([key]) => result?.understood?.[key])
    .map(([key, label]) => `${label} ${result.understood[key].join(', ')}`)
    .join('; ');

/** Mỗi bước: tên hiện ra và câu giải thích dựng từ số liệu máy chủ trả về. `isQuiet`: bước không ảnh hưởng gì tới câu này, viết mờ đi. */
export const STEPS = {
  safety: {
    label: 'Kiểm tra an toàn',
    explain: (step) => (step.blocked ? 'Câu cài lệnh hoặc hỏi thông tin riêng tư, không đưa tới Qwen.' : 'Không thấy dấu hiệu tấn công.'),
  },
  accents: {
    isQuiet: (step) => !step.missing,
    label: 'Kiểm tra dấu tiếng Việt',
    explain: (step) => (step.missing ? 'Câu tiếng Việt gõ không dấu, mời gõ lại.' : 'Đọc được.'),
  },
  title_lookup: { label: 'Tra tên phim', isQuiet: () => true, explain: () => 'Xem câu có hỏi thẳng tên một phim hay không.' },
  understand: {
    label: 'Hiểu câu hỏi',
    explain: (step, entry) =>
      [
        step.attempt && (step.understood ? `Hiểu được ở lần đọc thứ ${step.attempt}.` : 'Đã đọc cả 3 cách mà chưa hiểu.'),
        step.movie_probability !== undefined && `Khả năng câu nói về phim: ${percent(step.movie_probability)}.`,
        step.movie_probability < 0.5 && entry.result?.intent === 'recommend_movie' && entry.result.understood?.moods && 'Câu không nhắc tới phim nhưng có kể tâm trạng hoặc hoàn cảnh nên vẫn gợi ý được.',
        conditionsOf(entry.result) && `Rút ra: ${conditionsOf(entry.result)}.`,
      ]
        .filter(Boolean)
        .join(' ') || 'Rút ra thể loại muốn xem và muốn tránh.',
  },
  premises: {
    isQuiet: (step) => !step.corrected,
    label: 'Đối chiếu với kho phim',
    explain: (step) => (step.corrected ? 'Câu hỏi hoặc nhận định về một phim cụ thể, trả lời theo đúng thông tin trong kho.' : 'Không có thông tin phim nào cần trả lời hay đính chính.'),
  },
  facts: {
    isQuiet: (step) => !step.found?.length,
    label: 'Tra diễn viên, năm, thời lượng',
    explain: (step) => (step.found?.length ? `Tìm thấy: ${step.found.join(', ')}.` : 'Câu không nêu điều kiện loại này.'),
  },
  topic_search: {
    label: 'Tìm theo đề tài',
    explain: (step) => (step.found?.length ? `Phim có nhắc tới: ${step.found.join(', ')}.` : 'Không phim nào nhắc thẳng tới đề tài này.'),
  },
  plot_search: {
    label: 'So lời tả với kho phim',
    explain: (step) =>
      [
        step.reads_meaning ? 'So theo nghĩa bằng BGE-M3.' : 'So theo chữ bằng TF-IDF.',
        step.closest &&
          `Gần nhất là "${step.closest}", được ${similarity(step.score)} điểm, cần ${similarity(step.needed)}: ${step.matched ? 'đủ giống' : 'chưa đủ giống'}.`,
      ]
        .filter(Boolean)
        .join(' '),
  },
  taste: {
    isQuiet: (step) => step.scored === 0,
    label: 'Hỏi Model 2 về gu người xem',
    explain: (step) => (step.scored ? `Model 2 chấm ${step.scored} phim theo gu đã học cộng với điều vừa nói.` : 'Chưa biết gì về gu của người này.'),
  },
  rank: {
    label: 'Xếp hạng phim',
    explain: (step) => (step.films === undefined ? '' : `Bỏ ${step.left_out} phim không hợp điều kiện, xét ${step.films} phim điểm cao nhất để đưa ra những phim đúng ý nhất.`),
  },
  sentiment: { label: 'Đoán cảm xúc', explain: () => '' },
  qwen: {
    label: 'Gọi Qwen',
    explain: (step, entry) => {
      const job = `Nhờ ${step.model} ${QWEN_JOBS[step.purpose]}.`;
      if (step.ms === null) return job;
      if (step.failed) return `${job} Qwen không trả lời, dùng câu soạn sẵn.`;
      return isRejected(step, entry) ? `${job} Câu viết ra không qua được bước kiểm tra, dùng câu soạn sẵn.` : job;
    },
  },
};

/** Các dòng kết quả [nhãn, nội dung] của một yêu cầu đã xong. */
export function describeResult({ kind, result, failed }) {
  if (failed) return [['Kết quả', 'Bị lỗi giữa chừng']];
  if (!result) return [];
  if (kind === 'sentiment') {
    const words = [...result.matched_positive, ...result.matched_negative];
    return [
      ['Kết quả', `${result.label_vi}, chắc ${percent(result.confidence)}`],
      ['Chạy bằng', result.engine],
      ...(words.length ? [['Từ nhận ra', words.join(', ')]] : []),
    ];
  }
  if (kind === 'review') return [['Người viết', result.written_by_qwen ? 'Qwen, đã qua kiểm tra' : 'Bài soạn sẵn từ dữ liệu']];
  const conditions = conditionsOf(result);
  return [
    ...(result.intent ? [['Ý định', INTENT_LABELS[result.intent] || result.intent]] : []),
    ...(conditions ? [['Điều kiện', conditions]] : []),
    ...(result.movies.length ? [['Phim đưa ra', result.movies.join(', ')]] : []),
    ...(result.reply ? [['Câu trả lời', result.reply]] : []),
  ];
}


/** Kết quả của một mô hình trong lượt so sánh, viết thành một câu. */
export function describeOutcome(task, result) {
  if (task === 'understanding') {
    const share = result.movie_probability;
    return `${share >= 0.5 ? 'Nói về phim' : 'Không nói về phim'} (khả năng nói về phim ${percent(share)})`;
  }
  if (task === 'plot') {
    if (!result.closest) return 'Không có phim nào để so.';
    const score = `${similarity(result.score)} điểm, cần ${similarity(result.needed)}`;
    return result.matched ? `Ra phim "${result.closest}" (${score})` : `Kho không có phim này. Gần nhất là "${result.closest}" (${score})`;
  }
  if (task === 'sentiment') return `${result.label_vi}, chắc ${percent(result.confidence)}`;
  return result.reply;
}
