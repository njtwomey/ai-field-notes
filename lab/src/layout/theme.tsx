import { Moon, Sun } from 'lucide-react'
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { ThemeProvider } from 'omai-render/react'
import type { CssVariableMap } from 'omai-render/theme'

type Preference = 'light' | 'dark' | 'system'
type Resolved = 'light' | 'dark'

const STORAGE_KEY = 'omai-lab:theme'
const QUERY = '(prefers-color-scheme: dark)'

/** omai-render's HTML controls (`--wb-*`) read the lab's shadcn variables, so they match the rest of the UI. */
const CSS_VARIABLES: CssVariableMap = {
  fg: '--foreground',
  bg: '--background',
  surface: '--muted',
  muted: '--muted-foreground',
  grid: '--border',
  accent: '--primary',
  danger: '--destructive',
  font: '--font-sans',
  monoFont: '--font-mono',
}

function readPreference(): Preference {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    return v === 'light' || v === 'dark' ? v : 'system'
  } catch {
    return 'system'
  }
}

function systemDark(): boolean {
  try {
    return matchMedia(QUERY).matches
  } catch {
    return false
  }
}

const LabThemeContext = createContext<{ resolved: Resolved; setPreference: (p: Preference) => void } | null>(null)

/**
 * The lab's theme: light, dark or the system's scheme, remembered per browser. It toggles the `dark` class on the
 * document root (which switches the CSS tokens and omai-render's colour mode) and mounts omai-render's ThemeProvider
 * with the lab's CSS variables.
 */
export function LabTheme({ children }: { children: ReactNode }) {
  const [preference, setPreferenceState] = useState(readPreference)
  const [dark, setDark] = useState(systemDark)
  useEffect(() => {
    const mq = matchMedia(QUERY)
    const onChange = () => setDark(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  const resolved: Resolved = preference === 'system' ? (dark ? 'dark' : 'light') : preference
  useEffect(() => {
    document.documentElement.classList.toggle('dark', resolved === 'dark')
  }, [resolved])
  const setPreference = useCallback((p: Preference) => {
    setPreferenceState(p)
    try {
      localStorage.setItem(STORAGE_KEY, p)
    } catch {
      // storage unavailable: the choice lasts for this page only
    }
  }, [])
  const value = useMemo(() => ({ resolved, setPreference }), [resolved, setPreference])
  return (
    <LabThemeContext.Provider value={value}>
      <ThemeProvider mode={resolved} cssVariables={CSS_VARIABLES}>
        {children}
      </ThemeProvider>
    </LabThemeContext.Provider>
  )
}

/** Switches between light and dark with one click; the icon shows the theme in effect. */
export function ThemeToggle({ className }: { className?: string }) {
  const theme = useContext(LabThemeContext)
  if (!theme) throw new Error('ThemeToggle needs a LabTheme above it')
  const next = theme.resolved === 'dark' ? 'light' : 'dark'
  const Icon = theme.resolved === 'dark' ? Moon : Sun
  return (
    <button
      type="button"
      aria-label={`Switch to ${next} theme`}
      title={`Switch to ${next} theme`}
      className={[ICON_BUTTON, className].filter(Boolean).join(' ')}
      onClick={() => theme.setPreference(next)}
    >
      <Icon />
    </button>
  )
}

/** A small ghost icon button (shadcn `variant="ghost" size="icon-sm"`). */
export const ICON_BUTTON =
  'inline-flex size-7 shrink-0 items-center justify-center rounded-[min(var(--radius-md),12px)] border border-transparent text-sm font-medium outline-none transition-all select-none hover:bg-muted hover:text-foreground focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 active:translate-y-px dark:hover:bg-muted/50 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*=size-])]:size-4'
