/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        graphite: '#11100E',
        rail: '#0D0C0A',
        surface: '#171512',
        elevated: '#1E1B18',
        hairline: '#2A2723',
        ivory: '#F2EFE9',
        stone: '#A39B90',
        copper: '#C96A3A',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        editorial: ['Instrument Serif', 'Georgia', 'Cambria', 'serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
    },
  },
  plugins: [],
};
