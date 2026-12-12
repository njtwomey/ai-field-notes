/**
 * Points coloured along the site's sequential ramp by a continuous value (position along a manifold), drawn as a few
 * bands of one colour each under a single legend name.
 */
import palette from '@design/palette.json'
import type { PointSet } from 'omai-render/charts'
import { interpolateColours } from 'omai-render/theme'

/**
 * One point set per band of `value`, coloured from light to dark along `palette.sequential`, all named `name`.
 *
 * @param value - The value of every point, which sets its colour.
 * @param x - The x coordinates.
 * @param y - The y coordinates.
 * @param name - The legend name shared by the bands.
 * @param extra - Settings for every set (size, opacity).
 * @param bands - How many colour bands (default 12).
 */
export function rampPoints(
  value: readonly number[],
  x: readonly number[],
  y: readonly number[],
  name: string,
  extra: Partial<PointSet> = {},
  bands = 12,
): PointSet[] {
  const lo = Math.min(...value)
  const hi = Math.max(...value)
  const band = value.map((v) => Math.min(bands - 1, Math.floor((bands * (v - lo)) / Math.max(1e-12, hi - lo))))
  return Array.from({ length: bands }, (_, b) => band.flatMap((v, i) => (v === b ? [i] : [])))
    .map((idx, b) => ({ idx, b }))
    .filter(({ idx }) => idx.length > 0)
    .map(({ idx, b }) => ({
      name,
      x: idx.map((i) => x[i]),
      y: idx.map((i) => y[i]),
      colour: interpolateColours(palette.sequential, (b + 0.5) / bands),
      ...extra,
    }))
}
