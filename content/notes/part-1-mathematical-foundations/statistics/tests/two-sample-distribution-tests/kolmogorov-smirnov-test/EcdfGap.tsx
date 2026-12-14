import { useCallback, useMemo } from 'react'
import { cartesian, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ecdf } from 'omai-engine/stats'
import { ks2samp } from 'omai-engine/stats/tests'
import { abs, argmax, item, sub } from 'omai-engine/tensor'
import { oneDimensionalPair, SHIFT_LABELS, type ShiftKind } from '../_shared/twoSample'

const LO = -4.5
const HI = 4.5
const KINDS = (Object.keys(SHIFT_LABELS) as ShiftKind[]).map((value) => ({ value, label: SHIFT_LABELS[value] }))

/** The empirical cdf as a step curve: the fraction of the sample at or below x, from LO to HI. */
function steps(sample: readonly number[]) {
  const s = [...sample].sort((a, b) => a - b)
  const x: number[] = [LO]
  const y: number[] = [0]
  s.forEach((v, i) => {
    x.push(v, v)
    y.push(i / s.length, (i + 1) / s.length)
  })
  x.push(HI)
  y.push(1)
  return { x, y }
}

const ecdfAt = (sample: readonly number[], t: number) => sample.filter((v) => v <= t).length / sample.length

/** Where the largest gap |F̂ − Ĝ| is attained: the first pooled point, in sorted order, at which it reaches D. */
function gapLocation(x: readonly number[], y: readonly number[]): number {
  const pooled = [...x, ...y].sort((a, b) => a - b)
  return pooled[item(argmax(abs(sub(ecdf(x).evaluate(pooled), ecdf(y).evaluate(pooled)))))]
}

/**
 * The two-sample Kolmogorov–Smirnov statistic: the largest vertical gap between the two empirical distribution
 * functions, with its p-value from the engine's exact null law.
 */
export function EcdfGap() {
  const tokens = useTokens()
  const { values, set } = useParams({ kind: 'mean' as ShiftKind, delta: 0.4, n: 60, m: 60, seed: 1 })

  const data = useMemo(
    () => oneDimensionalPair(values.seed, values.n, values.m, values.kind, values.delta),
    [values.seed, values.n, values.m, values.kind, values.delta],
  )
  const test = useMemo(() => ({ ...ks2samp(data.x, data.y), location: gapLocation(data.x, data.y) }), [data])
  const curves = useMemo(() => ({ f: steps(data.x), g: steps(data.y) }), [data])
  const at = test.location

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'F̂, first sample', ...curves.f, colour: tokens.tab0 },
            { name: 'Ĝ, second sample', ...curves.g, colour: tokens.tab1 },
            { name: 'D', x: [at, at], y: [ecdfAt(data.x, at), ecdfAt(data.y, at)], colour: tokens.fg, width: 3 },
          ]),
          rug(data.x, { name: 'first sample', colour: tokens.tab0 }),
          rug(data.y, { name: 'second sample', colour: tokens.tab1 }),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [LO, HI] },
          y: { label: 'fraction of the sample ≤ x', limits: [0, 1] },
        },
      ),
    [curves, data, at, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The largest gap between two empirical cdfs"
      caption="The empirical distribution functions of a sample from N(0, 1) and a sample from an alternative. The ink segment is the Kolmogorov–Smirnov statistic $D$, the largest vertical distance between them. A mean shift opens a gap in the middle, where the cdfs are steep, and $D$ finds it easily; a change of spread or shape opens smaller gaps of opposite sign on either side, which a single maximum sees less well."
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
            label="strength δ"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="points in the first sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={500}
            step={1}
            integer
            ladder={[20, 60, 500]}
          />
          <NumberField
            label="points in the second sample"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={5}
            max={500}
            step={1}
            integer
            ladder={[20, 60, 500]}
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
      readouts={[
        { label: 'D', value: formatNumber(test.statistic) },
        { label: 'at x', value: formatNumber(at) },
        { label: 'p-value', value: formatNumber(test.pValue) },
        { label: 'method', value: `Two-sample Kolmogorov–Smirnov test (${test.method})` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
