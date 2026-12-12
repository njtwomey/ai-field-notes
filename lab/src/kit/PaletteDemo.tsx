import { useColourMode, useTokens } from 'omai-render/react'
import {
  type ColourMode,
  colourBlindCheck,
  divergingRamp,
  formatNumber,
  sequentialRamp,
  type Tokens,
} from 'omai-render/theme'

function Swatches({ colours, labels }: { colours: readonly string[]; labels?: readonly string[] }) {
  return (
    <div className="flex flex-wrap gap-1">
      {colours.map((c, i) => (
        <div key={i} className="flex w-12 flex-col items-center gap-1">
          <div className="h-7 w-full rounded-md ring-1 ring-foreground/10" style={{ background: c }} />
          <span className="font-mono text-[10px] text-muted-foreground">{labels?.[i] ?? i}</span>
        </div>
      ))}
    </div>
  )
}

function Ramp({ colours }: { colours: readonly string[] }) {
  return (
    <div
      className="h-6 w-full max-w-xl rounded-md ring-1 ring-foreground/10"
      style={{ background: `linear-gradient(to right, ${colours.join(', ')})` }}
    />
  )
}

const categorical = (t: Tokens) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9]
const CHROME = ['fg', 'fgSecondary', 'muted', 'grid', 'axis', 'bg', 'surface', 'accent'] as const

/** omai-render's tokens in the current colour mode, the other mode's categorical slots, the ramps and the chrome. */
export function PaletteDemo() {
  const mode = useColourMode()
  const other: ColourMode = mode === 'dark' ? 'light' : 'dark'
  const t = useTokens()
  const u = useTokens(other)
  const check = colourBlindCheck(categorical(t))
  return (
    <div className="grid gap-6 rounded-xl border bg-card p-4 lg:grid-cols-2">
      <div className="flex flex-col gap-4">
        <div className="text-sm">
          Colour mode (useColourMode): <span className="font-mono">{mode}</span>. The shell's theme switch sets it for
          every figure through omai-render's ThemeProvider.
        </div>
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">
            Categorical slots tab0 to tab9 ({mode}), fixed per entity, never cycled
          </div>
          <Swatches colours={categorical(t)} />
        </div>
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">Categorical slots ({other})</div>
          <Swatches colours={categorical(u)} />
        </div>
        <div className="text-xs text-muted-foreground">
          colourBlindCheck: least ΔE between slots {formatNumber(check.normal)} (normal),{' '}
          {formatNumber(check.protanopia)} (protanopia), {formatNumber(check.deuteranopia)} (deuteranopia),{' '}
          {formatNumber(check.tritanopia)} (tritanopia); closest pair tab{check.worstPair[0]} and tab
          {check.worstPair[1]}.
        </div>
      </div>
      <div className="flex flex-col gap-4">
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">Sequential: one hue, light to dark (blues, {mode})</div>
          <Ramp colours={sequentialRamp('blues', mode)} />
        </div>
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">Sequential: viridis, the default of heatmaps</div>
          <Ramp colours={sequentialRamp('viridis', mode)} />
        </div>
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">Diverging: signed values, pale midpoint (rdbu)</div>
          <Ramp colours={divergingRamp('rdbu')} />
        </div>
        <div className="space-y-1.5">
          <div className="text-xs text-muted-foreground">Chart chrome ({mode}); emphasis marks use fg (ink)</div>
          <Swatches colours={CHROME.map((k) => t[k])} labels={CHROME} />
        </div>
      </div>
    </div>
  )
}
