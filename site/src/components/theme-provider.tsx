import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { ThemeProvider as OmaiThemeProvider } from 'omai-render/react'
import type { CssVariableMap, TokenOverride, TokenPatch } from 'omai-render/theme'
import palette from '@design/palette.json'

export type ThemePreference = 'light' | 'dark' | 'system'
type ThemeContext = {
  preference: ThemePreference
  resolved: 'light' | 'dark'
  setPreference: (p: ThemePreference) => void
}

const Context = createContext<ThemeContext | null>(null)

/** omai-render tokens for one mode from design/palette.json: categorical slots as tab0 to tab7, chrome as the axes and text. */
function paletteTokens(mode: 'light' | 'dark'): TokenPatch {
  const c = palette.chrome[mode]
  const [tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7] = palette.categorical[mode]
  return {
    tab0,
    tab1,
    tab2,
    tab3,
    tab4,
    tab5,
    tab6,
    tab7,
    fg: c.ink,
    fgSecondary: c.inkSecondary,
    muted: c.muted,
    grid: c.grid,
    axis: c.axis,
    bg: c.surface,
  }
}

/** Charts and scenes drawn by omai-render take the site's data palette and chrome. */
const OMAI_TOKENS: TokenOverride = { light: paletteTokens('light'), dark: paletteTokens('dark') }

/** omai-render's HTML controls (`--wb-*`) read the site's shadcn variables, so they match the rest of the UI. */
const OMAI_CSS_VARIABLES: CssVariableMap = {
  fg: '--foreground',
  bg: '--background',
  surface: '--muted',
  muted: '--muted-foreground',
  grid: '--border',
  accent: '--primary',
  danger: '--destructive',
  font: '--font-sans',
}
const STORAGE_KEY = 'mlc-theme'

function readPreference(): ThemePreference {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    return v === 'light' || v === 'dark' ? v : 'system'
  } catch {
    return 'system'
  }
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [preference, setPreferenceState] = useState<ThemePreference>(readPreference)
  const [systemDark, setSystemDark] = useState(() =>
    typeof matchMedia !== 'undefined' ? matchMedia('(prefers-color-scheme: dark)').matches : false,
  )

  useEffect(() => {
    if (typeof matchMedia === 'undefined') return
    const mq = matchMedia('(prefers-color-scheme: dark)')
    const onChange = () => setSystemDark(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])

  const resolved = preference === 'system' ? (systemDark ? 'dark' : 'light') : preference

  useEffect(() => {
    document.documentElement.classList.toggle('dark', resolved === 'dark')
  }, [resolved])

  const setPreference = (p: ThemePreference) => {
    setPreferenceState(p)
    try {
      localStorage.setItem(STORAGE_KEY, p)
    } catch {
      // Storage unavailable (private mode). The preference lasts for this session only.
    }
  }

  const value = { preference, resolved, setPreference }

  return (
    <Context.Provider value={value}>
      <OmaiThemeProvider mode={resolved} tokens={OMAI_TOKENS} cssVariables={OMAI_CSS_VARIABLES}>
        {children}
      </OmaiThemeProvider>
    </Context.Provider>
  )
}

// eslint-disable-next-line react/only-export-components
export function useTheme(): ThemeContext {
  const ctx = useContext(Context)
  if (!ctx) {
    const isDark =
      typeof document !== 'undefined'
        ? document.documentElement.classList.contains('dark') ||
          (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches)
        : false
    return {
      preference: 'system',
      resolved: isDark ? 'dark' : 'light',
      setPreference: () => {},
    }
  }
  return ctx
}
