import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  asRows,
  distanceMatrix,
  energy,
  matrixPermutationTest,
  oneDimensionalPair,
  SHIFT_LABELS,
  type ShiftKind,
} from '../_shared/twoSample'

const LO = -4.5
const HI = 4.5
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
 * The two empirical cdfs on the pooled points, as step functions: at each pooled point t (sorted), F̂(t) and Ĝ(t),
 * the fractions of each sample at or below t.
 */
function stepCdfs(x: readonly number[], y: readonly number[]) {
  const pooled = [...x.map((v) => ({ v, a: 1 })), ...y.map((v) => ({ v, a: 0 }))].sort((p, q) => p.v - q.v)
  let fx = 0
  let fy = 0
  const t: number[] = []
  const F: number[] = []
  const G: number[] = []
  for (const p of pooled) {
    if (p.a) fx += 1 / x.length
    else fy += 1 / y.length
    t.push(p.v)
    F.push(fx)
    G.push(fy)
  }
  return { t, F, G }
}

/** A step function that is `values[i]` on [t[i], t[i + 1]), drawn from LO to HI, starting at `start`. */
function stepCurve(t: readonly number[], values: readonly number[], start: number) {
  const x: number[] = [LO, t[0]]
  const y: number[] = [start, start]
  t.forEach((ti, i) => {
    const next = i + 1 < t.length ? t[i + 1] : HI
    x.push(ti, next)
    y.push(values[i], values[i])
  })
  return { x, y }
}

/**
 * Energy distance in one dimension: twice the area under (F̂ − Ĝ)², the squared gap between the two empirical cdfs,
 * which equals the distance form 2 mean|x − y| − mean|x − x′| − mean|y − y′| exactly.
 */
export function EnergyArea() {
  const tokens = useTokens()
  const { values, set } = useParams({ kind: 'scale' as ShiftKind, delta: 0.6, n: 60, seed: 1 })

  const data = useMemo(
    () => oneDimensionalPair(values.seed, values.n, values.n, values.kind, values.delta),
    [values.seed, values.n, values.kind, values.delta],
  )
  const cdf = useMemo(() => stepCdfs(data.x, data.y), [data])
  const area = useMemo(() => {
    let a = 0
    for (let i = 0; i + 1 < cdf.t.length; i++) a += (cdf.F[i] - cdf.G[i]) ** 2 * (cdf.t[i + 1] - cdf.t[i])
    return a
  }, [cdf])
  const gap = useMemo(() => Math.max(...cdf.F.map((f, i) => Math.abs(f - cdf.G[i]))), [cdf])

  // The permutation test is the slow part: recompute when a slider is released.
  const latest = useMemo(() => ({ data, seed: values.seed }), [data, values.seed])
  const settled = useSettled(latest)
  const test = useMemo(() => {
    const D = distanceMatrix(asRows([...settled.data.x, ...settled.data.y]))
    return matrixPermutationTest(new Generator(keyFromPath(0, settled.seed + 1)), D, settled.data.x.length, energy, 499)
  }, [settled])

  const curves = useMemo(() => {
    const sq = stepCurve(
      cdf.t,
      cdf.F.map((f, i) => (f - cdf.G[i]) ** 2),
      0,
    )
    return {
      F: stepCurve(cdf.t, cdf.F, 0),
      G: stepCurve(cdf.t, cdf.G, 0),
      sq,
      peak: Math.max(...sq.y),
    }
  }, [cdf])

  const buildCdfs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'F̂, first sample', ...curves.F, colour: tokens.tab0 },
            { name: 'Ĝ, second sample', ...curves.G, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: 'empirical cdf', limits: [0, 1] } },
      ),
    [curves, tokens],
  )
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '(F̂ − Ĝ)²', ...curves.sq, colour: tokens.tab2, area: 0.35 }])], {
        figure: fig,
        x: { label: 'x', limits: [LO, HI] },
        y: { label: '(F̂ − Ĝ)²', limits: [0, Math.max(curves.peak * 1.05, 1e-3)] },
      }),
    [curves, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Energy distance as an area"
      caption="Left: the empirical cdfs of a sample from N(0, 1) and a sample from an alternative. Right: the squared gap between them. Twice the shaded area is the energy distance, and the readouts check that it equals the distance form, an average of absolute differences between points. Kolmogorov–Smirnov uses only the largest gap; the energy distance adds up every gap, so a change of spread, which opens two moderate gaps on either side, counts twice."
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
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={300}
            step={1}
            integer
            ladder={[20, 60, 300]}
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
        { label: '2 mean|x − y| − mean|x − x′| − mean|y − y′|', value: formatNumber(test.observed) },
        { label: '2 × area under (F̂ − Ĝ)²', value: formatNumber(2 * area) },
        { label: 'largest gap (KS D)', value: formatNumber(gap) },
        { label: 'permutation p-value', value: formatNumber(test.pValue) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildCdfs} />
        <ResponsiveChart aspect={1.3} build={buildGap} />
      </div>
    </FigureFrame>
  )
}
