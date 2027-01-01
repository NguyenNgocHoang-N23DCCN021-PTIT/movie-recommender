import { useCallback, useEffect, useRef, useState } from 'react';

export const PAGE_SIZE = 20;

/** Danh sách có tìm kiếm, bộ lọc và phân trang. `load` nhận tham số và trả về { total, [itemsKey]: [...] }. */
export function usePagedList(load, itemsKey, filters) {
  const filterKey = JSON.stringify(filters);
  const [position, setPosition] = useState({ filterKey, page: 0 });
  // Đổi bộ lọc thì về trang đầu
  const page = position.filterKey === filterKey ? position.page : 0;
  const [state, setState] = useState({ items: [], total: 0, loading: true, error: '' });
  const latestRequest = useRef(0);

  const reload = useCallback(async () => {
    latestRequest.current += 1;
    const requestId = latestRequest.current;
    setState((old) => ({ ...old, loading: true }));
    try {
      const found = await load({ ...JSON.parse(filterKey), limit: PAGE_SIZE, offset: page * PAGE_SIZE });
      if (requestId !== latestRequest.current) return; // câu trả lời về muộn của bộ lọc cũ
      if (!found[itemsKey].length && page > 0) {
        setPosition({ filterKey, page: page - 1 }); // vừa xóa dòng cuối cùng của trang này
        return;
      }
      setState({ items: found[itemsKey], total: found.total, loading: false, error: '' });
    } catch (err) {
      if (requestId === latestRequest.current) setState({ items: [], total: 0, loading: false, error: err.message });
    }
  }, [load, itemsKey, filterKey, page]);

  useEffect(() => {
    reload();
  }, [reload]);

  return { ...state, page, setPage: (next) => setPosition({ filterKey, page: next }), reload };
}
