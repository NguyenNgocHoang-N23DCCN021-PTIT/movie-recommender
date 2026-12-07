/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
      },
      colors: {
        obsidian: '#090a0f',
        surface: '#12141f',
        card: '#181b2a',
        crimson: '#e50914',
      },
    },
  },
  plugins: [],
};
