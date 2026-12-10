/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: '#202B3C',
        slate: {
          DEFAULT: '#303E52',
          surface: '#303E52',
        },
        background: '#E9EDF2',
        surface: '#F7F8FA',
        primary: {
          DEFAULT: '#5279C7',
          foreground: '#FFFFFF',
          50: '#EEF3FA',
          100: '#DCE6F5',
          600: '#5279C7',
          700: '#4165B0',
        },
        secondary: {
          DEFAULT: '#54A69A',
          foreground: '#FFFFFF',
          50: '#EEF7F5',
          100: '#D8EEEA',
          600: '#54A69A',
        },
        text: {
          DEFAULT: '#202B3C',
          muted: '#5A6779',
        },
        border: '#D5DCE4',
        warning: '#D6A45D',
        critical: '#D46F78',
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px 0 rgba(15, 23, 42, 0.04), 0 1px 3px 0 rgba(15, 23, 42, 0.03)',
        'card-hover': '0 4px 12px -2px rgba(15, 23, 42, 0.07), 0 2px 4px -1px rgba(15, 23, 42, 0.04)',
      },
    },
  },
  plugins: [],
}
