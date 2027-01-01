import React, { useState } from 'react';
import { Trash2 } from 'lucide-react';

const noticeText = (canSave, isSaved) => {
  if (!canSave) return 'Đoạn chat không được lưu. Đăng nhập tài khoản riêng rồi bấm 👍 để lần sau xem lại.';
  if (isSaved) return 'Đoạn chat này đang được lưu riêng cho bạn, tự xóa sau 90 ngày không chat.';
  return 'Bấm 👍 là đồng ý lưu đoạn chat này để lần sau xem lại. Bấm 👎 thì chỉ câu đó được lưu làm góp ý.';
};

// Nói rõ đoạn chat có được lưu không, và nút xóa tất cả (hỏi lại một lần)
export default function ChatHistoryBar({ canSave, isSaved, canDelete, busy, onDeleteAll }) {
  const [confirming, setConfirming] = useState(false);

  const confirmDelete = async () => {
    await onDeleteAll();
    setConfirming(false);
  };

  return (
    <div className="px-4 py-2 flex items-center justify-between gap-3 border-t border-white/5 text-[11px] text-slate-400">
      {confirming ? (
        <>
          <p className="text-rose-200">
            {canSave ? 'Xóa hẳn cả đoạn chat và các góp ý 👍 👎? Không lấy lại được.' : 'Xóa cả đoạn chat đang mở?'}
          </p>
          <div className="shrink-0 flex items-center gap-3">
            <button
              type="button"
              onClick={confirmDelete}
              disabled={busy}
              className="font-bold text-rose-300 hover:text-rose-200 disabled:opacity-50"
            >
              Xóa hết
            </button>
            <button type="button" onClick={() => setConfirming(false)} className="hover:text-white">
              Giữ lại
            </button>
          </div>
        </>
      ) : (
        <>
          <p>{noticeText(canSave, isSaved)}</p>
          {canDelete && (
            <button
              type="button"
              onClick={() => setConfirming(true)}
              disabled={busy}
              className="shrink-0 inline-flex items-center gap-1 font-semibold hover:text-rose-300 disabled:opacity-50"
            >
              <Trash2 className="w-3 h-3" /> Xóa tất cả
            </button>
          )}
        </>
      )}
    </div>
  );
}
