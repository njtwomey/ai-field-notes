import palette from '@design/palette.json'
import type { Tokens } from 'omai-render/theme'

/** A panel of the two-column grids: about 352 px wide and 230 px high, 350 px wide when narrow. */
export const panel = (height: number) => ({ className: 'min-w-0', aspect: 352 / height, narrowAspect: 350 / height })

/** The site's diverging ramp (blue below the midpoint, red above) for the tokens' colour mode. */
export const divergingRamp = (t: Tokens): string[] => [
  ...palette.diverging.negative,
  palette.diverging.midpoint[t.mode],
  ...palette.diverging.positive,
]

/** Limits of a log axis: the decades around the positive values, or `fallback` when there are none. */
export function decades(values: Iterable<number>, fallback: [number, number] = [1e-6, 1]): [number, number] {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (!(v > 0) || !Number.isFinite(v)) continue
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  if (!Number.isFinite(lo)) return fallback
  const a = 10 ** Math.floor(Math.log10(lo))
  const b = 10 ** Math.ceil(Math.log10(hi))
  return [a, b > a ? b : a * 10]
}

/** The checkpoint's label in a player: its step and phase. */
export const stepStamp = (s: { done: number; phase: 'adam' | 'lbfgs' } | undefined): string =>
  s ? `step ${s.done} (${s.phase === 'adam' ? 'Adam' : 'L-BFGS'})` : 'step 0'
