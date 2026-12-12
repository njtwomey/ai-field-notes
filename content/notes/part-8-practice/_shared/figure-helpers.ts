/** Drawing helpers shared by the part VIII (practice) figures (omai-render). */
import { useState } from 'react'
import { polygons, type Layer } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Range } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'

/** The colour of palette slot k (design/palette.json order), resolved for the current mode. */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** aifn's default plot height was 280 px on a 720 px page column: the aspect of a plot of height h. */
export const plotAspect = (h = 280) => 720 / h

/** A padded, rounded range over the finite values, optionally forced to include zero. */
export function fitRange(values: Iterable<number>, options: { zero?: boolean; fallback?: Range } = {}): Range {
  const all = [...values].filter((v) => Number.isFinite(v))
  if (options.zero === true) all.push(0)
  const e = extentOf(all) ?? options.fallback ?? [0, 1]
  const padded = padRange(e, 0.04)
  const nice = niceRange(options.zero === true && e[0] >= 0 ? [0, padded[1]] : padded)
  return options.zero === true && e[0] >= 0 ? [0, nice[1]] : nice
}

/**
 * A held axis range that only grows while the data change (aifn `hold: 'union'`), and starts again when `key`
 * changes. React's derived-state pattern: the held range is state set during render, never a ref read.
 */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Line segments as one curve broken by NaN (aifn `Segments`). */
export function segmentCurve(segments: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) {
  return {
    x: segments.flatMap((s) => [s.from[0], s.to[0], Number.NaN]),
    y: segments.flatMap((s) => [s.from[1], s.to[1], Number.NaN]),
  }
}

export type BarSpec = {
  /** Bar centres. */
  readonly x: readonly number[]
  /** Bar heights. */
  readonly y: readonly number[]
  /** Base of every bar (default 0). */
  readonly base?: number
  /** Bar width (default 0.9 of the smallest gap between centres, or 0.8 for a single bar). */
  readonly width?: number
  readonly name?: string
  readonly colour: string
  readonly opacity?: number
}

/**
 * Bars of precomputed heights (aifn `Bars`), as rectangles from a base: one legend entry per name. Returns no layer
 * when there are no bars, so callers can spread it into a layer list. Non-finite heights draw no bar.
 */
export function bars(spec: BarSpec): Layer[] {
  const { x, y, base = 0, name, colour, opacity = 0.75 } = spec
  const kept = x
    .map((c, i) => [c, y[i] ?? Number.NaN] as const)
    .filter(([c, v]) => Number.isFinite(c) && Number.isFinite(v))
  if (kept.length === 0) return []
  const sorted = x.filter((v) => Number.isFinite(v)).sort((a, b) => a - b)
  let gap = Number.POSITIVE_INFINITY
  for (let i = 1; i < sorted.length; i++)
    if (sorted[i] - sorted[i - 1] > 0) gap = Math.min(gap, sorted[i] - sorted[i - 1])
  const w = spec.width ?? (Number.isFinite(gap) ? 0.9 * gap : 0.8)
  return [
    polygons(
      kept.map(([c, v]) => ({
        ...(name === undefined ? {} : { name }),
        colour,
        opacity,
        edges: false,
        points: [
          [c - w / 2, base],
          [c + w / 2, base],
          [c + w / 2, v],
          [c - w / 2, v],
        ] as [number, number][],
      })),
    ),
  ]
}
