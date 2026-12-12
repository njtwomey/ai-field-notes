import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { LabTheme } from '@lab/layout'
import { App } from './App'
import './lab.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <LabTheme>
      <App />
    </LabTheme>
  </StrictMode>,
)
