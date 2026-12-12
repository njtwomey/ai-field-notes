/** Drawing helpers shared by the online-experimentation figures (omai-render). */
import { useState } from 'react'
import { polygons, type Layer } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Range } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'

/** The colour of palette slot k (design/palette.json order), resolved for the current mode. */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A thin line among many (a path of a simulation). */
export const THIN = { width: 1, opacity: 0.45 } as const

/** A muted reference line. */
export const muted = (t: Tokens) => ({ colour: t.muted, width: 1, opacity: 0.7 }) as const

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
 * Bars of precomputed heights, as rectangles from a base: one legend entry per name. Returns no layer when there are
 * no bars, so callers can spread it into a layer list.
 */
export function bars(spec: BarSpec): Layer[] {
  const { x, y, base = 0, name, colour, opacity = 0.75 } = spec
  if (x.length === 0) return []
  const sorted = [...x].sort((a, b) => a - b)
  let gap = Number.POSITIVE_INFINITY
  for (let i = 1; i < sorted.length; i++)
    if (sorted[i] - sorted[i - 1] > 0) gap = Math.min(gap, sorted[i] - sorted[i - 1])
  const w = spec.width ?? (Number.isFinite(gap) ? 0.9 * gap : 0.8)
  return [
    polygons(
      x.map((c, i) => ({
        ...(name === undefined ? {} : { name }),
        colour,
        opacity,
        edges: false,
        points: [
          [c - w / 2, base],
          [c + w / 2, base],
          [c + w / 2, y[i] ?? base],
          [c - w / 2, y[i] ?? base],
        ] as [number, number][],
      })),
    ),
  ]
}

/** A padded, rounded range over the finite values, optionally forced to include zero. */
export function fitRange(values: Iterable<number>, options: { zero?: boolean; fallback?: Range } = {}): Range {
  const all = [...values]
  if (options.zero === true) all.push(0)
  const e = extentOf(all) ?? options.fallback ?? [0, 1]
  const padded = padRange(e, 0.04)
  const nice = niceRange(options.zero === true && e[0] >= 0 ? [0, padded[1]] : padded)
  return options.zero === true && e[0] >= 0 ? [0, nice[1]] : nice
}

/**
 * A held axis range that only grows while the data change, and starts again when `key`
 * changes. React's derived-state pattern: the held range is state set during render, never a ref read.
 */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}
