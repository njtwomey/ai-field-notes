import { useMemo } from 'react'
import palette from '@design/palette.json'
import { polygons } from 'omai-render/charts'
import { useTokens } from 'omai-render/react'
import { interpolateColours } from 'omai-render/theme'

/**
 * The class colour ramp of every ordinal widget: the site's diverging scale (palette.json), dark blue for the lowest
 * class to dark red for the highest, with the midpoint of the current colour mode. A class heatmap passes it as `ramp`.
 */
export function useClassRamp(): string[] {
  const { mode } = useTokens()
  return useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
}

/**
 * The colours of K ordered classes: class k (0-based) sits at k/(K − 1) of the diverging ramp, the same colour a class
 * heatmap over [1, K] gives it. Every ordinal widget colours classes with these, so a class has one colour.
 */
export function useClassColors(K: number): string[] {
  const ramp = useClassRamp()
  return useMemo(
    () => Array.from({ length: K }, (_, k) => interpolateColours(ramp, K > 1 ? k / (K - 1) : 0.5)),
    [ramp, K],
  )
}

/**
 * Bars of class probabilities at integer classes 1..K, one rectangle per class in its class colour, all under one
 * legend name. Negative probabilities hang below the axis.
 */
export function classBars(probs: readonly number[], colours: readonly string[], name: string) {
  return polygons(
    probs.map((p, k) => ({
      name,
      colour: colours[k],
      opacity: 0.85,
      edges: false,
      points: [
        [k + 1 - 0.4, 0],
        [k + 1 + 0.4, 0],
        [k + 1 + 0.4, p],
        [k + 1 - 0.4, p],
      ] as [number, number][],
    })),
  )
}

/** An integer class axis over 1..K. */
export const classAxis = (label: string, K: number) => ({
  label,
  limits: [0.5, K + 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? String(v) : ''),
})
