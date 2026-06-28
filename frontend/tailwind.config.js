const config = {
  content: [
    "./index.html",
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Premium dark healthcare theme
        dark: {
          50: '#f8fafc',
          900: '#0f172a',
          950: '#020617',
        },
        // Neon accents
        neon: {
          cyan: '#00f0ff',
          blue: '#0080ff',
          purple: '#9d4edd',
          pink: '#ff006e',
          green: '#00ff41',
        },
        // Medical colors
        health: {
          danger: '#ff3333',
          warning: '#ffa500',
          success: '#00cc66',
          neutral: '#6b7280',
        },
      },
      backgroundColor: {
        'glass': 'rgba(15, 23, 42, 0.7)',
        'glass-light': 'rgba(71, 85, 105, 0.1)',
      },
      backdropBlur: {
        xs: '2px',
      },
      boxShadow: {
        'neon-cyan': '0 0 20px rgba(0, 240, 255, 0.3)',
        'neon-purple': '0 0 20px rgba(157, 78, 221, 0.3)',
        'neon-blue': '0 0 20px rgba(0, 128, 255, 0.3)',
        'glow': '0 0 30px rgba(0, 240, 255, 0.2)',
      },
      borderColor: {
        'neon-cyan': 'rgba(0, 240, 255, 0.3)',
        'neon-blue': 'rgba(0, 128, 255, 0.3)',
      },
      animation: {
        'pulse-glow': 'pulseGlow 2s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'float': 'float 3s ease-in-out infinite',
        'shimmer': 'shimmer 2s infinite',
        'heartbeat': 'heartbeat 1.5s ease-in-out infinite',
      },
      keyframes: {
        pulseGlow: {
          '0%, 100%': { 
            boxShadow: '0 0 0 0 rgba(0, 240, 255, 0.7)',
          },
          '50%': { 
            boxShadow: '0 0 0 10px rgba(0, 240, 255, 0)',
          },
        },
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-10px)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-1000px 0' },
          '100%': { backgroundPosition: '1000px 0' },
        },
        heartbeat: {
          '0%, 100%': { transform: 'scale(1)' },
          '14%': { transform: 'scale(1.15)' },
          '28%': { transform: 'scale(1)' },
          '42%': { transform: 'scale(1.15)' },
        },
      },
      fontFamily: {
        'sans': ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        'display': ['Space Grotesk', 'system-ui', '-apple-system', 'sans-serif'],
      },
    },
  },
  plugins: [],
}

export default config
