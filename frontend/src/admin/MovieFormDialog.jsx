import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import { adminApi } from './adminApi';
import { Button, Dialog, Field, Message, inputClass } from './ui';

const EMPTY_MOVIE = {
  title_vi: '',
  title_en: '',
  year: new Date().getFullYear(),
  runtime: 110,
  country: '',
  genres: [],
  moods: [],
  director: '',
  cast: [],
  overview_vi: '',
  poster_url: '',
  backdrop_url: '',
  vote_average: 7,
  popularity: 50,
  metascore: null,
  rotten_tomatoes: null,
  awards: '',
  revenue: 0,
  budget: 0,
};
const LIST_FIELDS = ['moods', 'cast'];
const NUMBER_FIELDS = ['year', 'runtime', 'vote_average', 'popularity', 'revenue', 'budget'];
const OPTIONAL_NUMBER_FIELDS = ['metascore', 'rotten_tomatoes'];

const splitList = (text) => text.split(',').map((part) => part.trim()).filter(Boolean);

/** Ô nhập giữ chữ, nên danh sách và số được đổi qua lại khi mở và khi lưu. */
function toForm(movie) {
  const form = {};
  Object.keys(EMPTY_MOVIE).forEach((field) => {
    const value = movie[field] ?? '';
    form[field] = LIST_FIELDS.includes(field) ? value.join(', ') : value;
  });
  return form;
}

function toMovie(form) {
  const movie = { ...form };
  LIST_FIELDS.forEach((field) => (movie[field] = splitList(form[field])));
  NUMBER_FIELDS.forEach((field) => (movie[field] = Number(form[field])));
  OPTIONAL_NUMBER_FIELDS.forEach((field) => (movie[field] = form[field] === '' ? null : Number(form[field])));
  return movie;
}

export default function MovieFormDialog({ movie, onClose, onDone }) {
  const [form, setForm] = useState(() => toForm(movie || EMPTY_MOVIE));
  const [known, setKnown] = useState({ genres: [], countries: [] });
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.getGenres().then(setKnown).catch(() => {});
  }, []);

  const setField = (field, value) => setForm((old) => ({ ...old, [field]: value }));
  const input = (field, props = {}) => (
    <input {...props} value={form[field]} onChange={(e) => setField(field, e.target.value)} className={inputClass} />
  );
  const toggleGenre = (genre) =>
    setField('genres', form.genres.includes(genre) ? form.genres.filter((g) => g !== genre) : [...form.genres, genre]);

  const submit = async (e) => {
    e.preventDefault();
    if (!form.genres.length) {
      setError('Hãy chọn ít nhất một thể loại.');
      return;
    }
    setBusy(true);
    setError('');
    try {
      const saved = movie ? await adminApi.updateMovie(movie.id, toMovie(form)) : await adminApi.createMovie(toMovie(form));
      onDone(`Đã lưu "${saved.title_vi}".`);
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };

  const genreOptions = [...new Set([...known.genres, ...(movie?.genres || [])])];
  return (
    <Dialog title={movie ? `Sửa "${movie.title_vi}"` : 'Thêm phim'} onClose={onClose} wide>
      <form onSubmit={submit} className="space-y-4">
        <div className="grid sm:grid-cols-2 gap-4">
          <Field label="Tên tiếng Việt">{input('title_vi', { required: true, maxLength: 200 })}</Field>
          <Field label="Tên gốc">{input('title_en', { required: true, maxLength: 200 })}</Field>
          <Field label="Đạo diễn">{input('director', { required: true, maxLength: 200 })}</Field>
          <Field label="Quốc gia">
            {input('country', { required: true, maxLength: 60, list: 'known-countries' })}
            <datalist id="known-countries">
              {known.countries.map((country) => (
                <option key={country} value={country} />
              ))}
            </datalist>
          </Field>
          <Field label="Năm">{input('year', { type: 'number', required: true, min: 1888, max: 2100 })}</Field>
          <Field label="Thời lượng (phút)">{input('runtime', { type: 'number', required: true, min: 1, max: 900 })}</Field>
        </div>

        <fieldset className="space-y-2">
          <legend className="text-sm font-semibold text-slate-300">Thể loại</legend>
          <div className="flex flex-wrap gap-1.5">
            {genreOptions.map((genre) => (
              <button
                key={genre}
                type="button"
                aria-pressed={form.genres.includes(genre)}
                onClick={() => toggleGenre(genre)}
                className={`px-2.5 py-1 rounded-md text-sm border transition ${
                  form.genres.includes(genre) ? 'bg-rose-600 border-rose-500 text-white' : 'border-white/15 text-slate-300 hover:text-white'
                }`}
              >
                {genre}
              </button>
            ))}
          </div>
        </fieldset>

        <Field label="Nội dung phim">
          <textarea
            required
            minLength={10}
            maxLength={3000}
            rows={4}
            value={form.overview_vi}
            onChange={(e) => setField('overview_vi', e.target.value)}
            className={inputClass}
          />
        </Field>

        <div className="grid sm:grid-cols-2 gap-4">
          <Field label="Diễn viên" hint="Cách nhau bằng dấu phẩy.">{input('cast')}</Field>
          <Field label="Tâm trạng" hint="Ví dụ: chữa lành, hack não.">{input('moods')}</Field>
          <Field label="Địa chỉ ảnh bìa" hint="Bắt đầu bằng https://">{input('poster_url', { type: 'url', pattern: 'https://.*', maxLength: 500 })}</Field>
          <Field label="Địa chỉ ảnh nền" hint="Bắt đầu bằng https://">{input('backdrop_url', { type: 'url', pattern: 'https://.*', maxLength: 500 })}</Field>
          <Field label="Điểm khán giả (0 đến 10)">{input('vote_average', { type: 'number', required: true, min: 0, max: 10, step: 'any' })}</Field>
          <Field label="Độ phổ biến" hint="Càng cao càng dễ lên đầu danh sách.">{input('popularity', { type: 'number', required: true, min: 0, max: 100000, step: 'any' })}</Field>
          <Field label="Điểm Metacritic (0 đến 100)">{input('metascore', { type: 'number', min: 0, max: 100 })}</Field>
          <Field label="Điểm Rotten Tomatoes (0 đến 100)">{input('rotten_tomatoes', { type: 'number', min: 0, max: 100 })}</Field>
          <Field label="Doanh thu (USD)">{input('revenue', { type: 'number', required: true, min: 0, max: 10 ** 13 })}</Field>
          <Field label="Kinh phí (USD)">{input('budget', { type: 'number', required: true, min: 0, max: 10 ** 13 })}</Field>
        </div>
        <Field label="Giải thưởng">{input('awards', { maxLength: 300 })}</Field>

        <Message>{error}</Message>
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>Hủy</Button>
          <Button type="submit" variant="primary" disabled={busy}>
            {busy ? 'Đang lưu…' : 'Lưu phim'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
