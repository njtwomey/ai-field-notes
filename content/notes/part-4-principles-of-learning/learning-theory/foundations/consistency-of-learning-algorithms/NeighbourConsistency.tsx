import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { StudiesInput, Totals } from '../../_shared/knn-bias-variance.stage'

const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const SIZES = [10, 20, 40, 80, 160, 320]
const REPEATS = 20
const NONE: Totals[] = []
type Rule = { name: string; k: (m: number) => number; slot: number }

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** aifn's `hold: 'union'` with a key: the y range only grows while the key stays, and restarts when it changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * k-nearest-neighbour regression of y = sin(πx) + σε, its expected test error against the sample size m for three
 * rules: k = 1, a fixed k, and k growing like √m. Only the last satisfies k → ∞ and k/m → 0.
 */
export function NeighbourConsistency() {
  const t = useTokens()
  const { values, set } = useParams({ noise: 0.5, k: 10 })
  const { noise, k } = values
  const rules = useMemo(
    (): Rule[] => [
      { name: 'k = 1', k: () => 1, slot: 0 },
      { name: `k = ${k} (fixed)`, k: (m) => Math.min(k, m), slot: 1 },
      { name: 'k = √m', k: (m) => Math.max(1, Math.round(Math.sqrt(m))), slot: 2 },
    ],
    [k],
  )
  // Every (rule, m) study runs in the stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, Totals[]>({
        name: 'resampling',
        module: 'learning-theory/_shared/knn-bias-variance',
        fn: 'knnStudies',
        input: (): StudiesInput => ({
          path: 'consistency/knn',
          target: 'sine',
          noise,
          repeats: REPEATS,
          studies: rules.flatMap((rule) => SIZES.map((n) => ({ n, k: rule.k(n) }))),
        }),
      }),
    ],
    [noise, rules],
  )
  const job = useJob<Totals[]>({ stages, inputs: [noise, k] })
  const totals = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'
  const ready = totals.length === rules.length * SIZES.length
  const bayes = noise ** 2
  const last = (r: number) => (ready ? totals[r * SIZES.length + SIZES.length - 1].error : undefined)

  const curves = useMemo((): Curve[] => {
    const slots = [t.tab0, t.tab1, t.tab2]
    const opacity = stale ? 0.4 : 1
    return [
      { name: 'Bayes risk σ²', x: [10, 320], y: [bayes, bayes], colour: t.fg, width: 2, dash: 'dashed' },
      {
        name: '2σ²',
        x: [10, 320],
        y: [2 * bayes, 2 * bayes],
        colour: t.muted,
        width: 1,
        opacity: 0.7,
        dash: 'dashed',
      },
      ...(ready
        ? rules.map((rule, r): Curve => ({
            name: rule.name,
            x: SIZES,
            y: SIZES.map((_, i) => totals[r * SIZES.length + i].error),
            colour: slots[rule.slot],
            width: 2,
            markers: true,
            opacity,
          }))
        : []),
    ]
  }, [bayes, ready, rules, totals, stale, t])
  const yRange = useHeldRange(
    niceRange(padRange(extentOf(curves.flatMap((c) => [...(c.y as number[])])) ?? [0, 1], 0.05)),
    String(noise),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'training points m', limits: [10, 320], scale: 'log', format: (v) => String(Math.round(v)) },
        y: { label: 'expected squared error', limits: yRange },
      }),
    [curves, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which nearest-neighbour rules are consistent"
      caption="k-nearest-neighbour regression on y = sin(πx) + σε, x uniform on [−1, 1], with the expected squared error on fresh data averaged over 20 training sets at each m. The Bayes risk is σ² (dark dashed). With k = 1 the error levels off near 2σ² (grey dashed): the nearest neighbour comes ever closer, but its label still carries its own noise. A fixed k levels off near σ²(1 + 1/k). Only k growing like √m, so that k → ∞ while k/m → 0, keeps closing the gap to σ². Computed in the background; the curves appear when the run finishes."
      controls={
        <>
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="fixed k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={50}
            integer
            ladder={[5, 10, 30]}
          />
        </>
      }
      readouts={[
        { label: 'Bayes risk σ²', value: fmt(bayes) },
        { label: 'k = 1 at m = 320', value: fmt(last(0)) },
        { label: `k = ${k} at m = 320`, value: fmt(last(1)) },
        { label: 'k = √m at m = 320', value: fmt(last(2)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
