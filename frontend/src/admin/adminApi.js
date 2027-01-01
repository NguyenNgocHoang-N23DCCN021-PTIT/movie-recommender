import { request } from '../api/client';

const query = (params) => new URLSearchParams(params).toString();
const send = (method, path, body = {}) => request(`/admin${path}`, { method, body: JSON.stringify(body) });

export const adminApi = {
  getSession: () => request('/admin/session'),
  getOverview: () => request('/admin/overview'),
  getLog: (params) => request(`/admin/log?${query(params)}`),

  getAi1Models: () => request('/admin/ai1/models'),
  getAi1Activity: () => request('/admin/ai1/activity'),
  switchAi1Model: (task, choice) => send('PUT', '/ai1/serving', { task, choice }),
  resetAi1Models: () => send('POST', '/ai1/serving/reset'),
  compareAi1Models: (task, text) => send('POST', '/ai1/compare', { task, text }),
  tryAi1: (kind, text) => send('POST', '/ai1/trial', { kind, text }),

  getMovies: (params) => request(`/admin/movies?${query(params)}`),
  createMovie: (movie) => send('POST', '/movies', movie),
  updateMovie: (id, movie) => send('PUT', `/movies/${id}`, movie),
  hideMovie: (id) => send('POST', `/movies/${id}/hide`),
  showMovie: (id) => send('POST', `/movies/${id}/show`),

  getUsers: (params) => request(`/admin/users?${query(params)}`),
  lockUser: (id, reason) => send('POST', `/users/${id}/lock`, { reason }),
  unlockUser: (id) => send('POST', `/users/${id}/unlock`),
  deleteUser: (id, reason, password) => send('POST', `/users/${id}/delete`, { reason, password }),

  getReviews: (params) => request(`/admin/reviews?${query(params)}`),
  deleteReview: (id, reason, withRating) => send('DELETE', `/reviews/${id}?${query({ with_rating: withRating })}`, { reason }),
};
