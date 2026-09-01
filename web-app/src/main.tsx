import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/noto-sans/latin-400.css';
import '@fontsource/noto-sans/latin-500.css';
import '@fontsource/noto-sans/latin-600.css';
import '@fontsource/noto-sans/latin-700.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import '@fontsource/jetbrains-mono/latin-500.css';
import '@fontsource/jetbrains-mono/latin-600.css';
import '@fontsource/jetbrains-mono/latin-700.css';
import './tokens.css';
import './base.css';
import App from './App';
import { connect } from './ws';

const container = document.getElementById('root');
if (!container) throw new Error('missing #root');

// One socket for the page's lifetime, opened before the first render so the
// initial burst (hello, publisher status, last state, last frame) is not missed.
connect();

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
