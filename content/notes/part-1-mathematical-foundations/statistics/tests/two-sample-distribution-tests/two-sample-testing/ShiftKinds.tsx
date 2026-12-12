import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { normalPdf } from 'omai-engine/numerics/special'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  allPValues,
  alternativeDensity,
  ONE_D_TESTS,
  oneDimensionalPair,
  SHIFT_LABELS,
  type ShiftKind,
} from '../_shared/twoSample'

const X = toFlat(linspace(-4.5, 4.5, 301))
const ALPHA = 0.05
const KINDS = (Object.keys(SHIFT_LABELS) as ShiftKind[]).map((value) => ({ value, label: SHIFT_LABELS[value] }))

/** The value once it has stopped changing for `ms` milliseconds, so heavy work follows a slider when it is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * One pair of samples, from N(0, 1) and from an alternative that differs in its mean, its spread or only its shape,
 * with the p-value of each two-sample test on them.
 */
export function ShiftKinds() {
  const tokens = useTokens()
  const { values, set } = useParams({ kind: 'shape' as ShiftKind, delta: 0.9, n: 150, seed: 1 })

  const data = useMemo(
    () => oneDimensionalPair(values.seed, values.n, values.n, values.kind, values.delta),
    [values.seed, values.n, values.kind, values.delta],
  )
  // The permutation tests are the slow part: recompute when a slider is released.
  const latest = useMemo(() => ({ data, seed: values.seed }), [data, values.seed])
  const settled = useSettled(latest)
  const p = useMemo(
    () => allPValues(new Generator(keyFromPath(0, settled.seed + 1)), settled.data.x, settled.data.y, 199),
    [settled],
  )
  const curves = useMemo(
    () => ({
      p: toFlat(normalPdf(X)),
      q: alternativeDensity(values.kind, values.delta, X),
    }),
    [values.kind, values.delta],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(data.x, {
            bins: 30,
            range: [-4.5, 4.5],
            density: true,
            name: 'sample from N(0, 1)',
            colour: tokens.tab0,
            opacity: 0.3,
          }),
          histogram(data.y, {
            bins: 30,
            range: [-4.5, 4.5],
            density: true,
            name: 'sample from the alternative',
            colour: tokens.tab1,
            opacity: 0.3,
          }),
          lines([
            { name: 'N(0, 1)', x: X, y: curves.p, colour: tokens.tab0 },
            { name: 'alternative', x: X, y: curves.q, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4.5, 4.5] }, y: { label: 'density' } },
      ),
    [data, curves, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways two samples can differ"
      caption="Histograms of a sample from N(0, 1) and a sample from an alternative, with both true densities. The readouts give each test's p-value; a p-value below 0.05 rejects the hypothesis that the two samples share a distribution. The t-test compares means, so it misses a change of spread or shape. Mann–Whitney compares which sample tends to be larger, so it misses them too. The Kolmogorov–Smirnov, energy, MMD and classifier tests compare whole distributions. Set δ to 0 to see the tests reject about 5% of the time when nothing differs."
      controls={
        <>
          <Choice
            label="how the second sample differs"
            value={values.kind}
            options={KINDS}
            onChange={(v) => set({ kind: v })}
            width="auto"
          />
          <NumberField
            label="strength δ (0: no difference)"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={300}
            step={1}
            integer
            ladder={[30, 150, 300]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={ONE_D_TESTS.map((t) => ({
        label: t,
        value: `p = ${formatNumber(p[t])}${p[t] <= ALPHA ? ' · reject' : ''}`,
      }))}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
