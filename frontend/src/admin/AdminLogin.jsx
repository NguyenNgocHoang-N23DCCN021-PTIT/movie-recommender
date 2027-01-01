import React, { useState } from 'react';
import { api, setStoredToken } from '../api/client';
import { Button, Field, Message, inputClass } from './ui';

export default function AdminLogin({ notice, onSignedIn }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError('');
    try {
      const { token } = await api.login(username.trim(), password);
      setStoredToken(token);
      await onSignedIn();
    } catch (err) {
      setError(err.message);
    } finally {
      setPassword('');
      setBusy(false);
    }
  };

  return (
    <main className="min-h-screen flex items-center justify-center p-4">
      <form onSubmit={submit} className="w-full max-w-sm rounded-2xl bg-surface border border-white/15 p-6 space-y-4">
        <h1 className="text-xl font-extrabold text-white">Quản trị CineMind</h1>
        <Field label="Tên đăng nhập">
          <input required autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} className={inputClass} />
        </Field>
        <Field label="Mật khẩu">
          <input
            type="password"
            required
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className={inputClass}
          />
        </Field>
        <Message>{error || notice}</Message>
        <Button type="submit" variant="primary" disabled={busy} className="w-full">
          {busy ? 'Đang kiểm tra…' : 'Đăng nhập'}
        </Button>
        <a href="/" className="block text-center text-sm text-slate-400 hover:text-white">
          Về trang xem phim
        </a>
      </form>
    </main>
  );
}
