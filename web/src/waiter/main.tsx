import React from 'react';
import ReactDOM from 'react-dom/client';
import '@fontsource/plus-jakarta-sans/400.css';
import '@fontsource/plus-jakarta-sans/600.css';
import '@fontsource/plus-jakarta-sans/700.css';
import '@fontsource/plus-jakarta-sans/800.css';
import '@fontsource/caveat-brush/400.css';
import '../styles/index.css';
import { WaiterCall } from './WaiterCall';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <WaiterCall />
  </React.StrictMode>
);
