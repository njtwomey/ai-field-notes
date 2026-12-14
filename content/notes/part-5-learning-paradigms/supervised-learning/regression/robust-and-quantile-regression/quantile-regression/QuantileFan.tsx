import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtri } from 'omai-engine/numerics/special'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { FAN_LEVELS, type FanInput, type FanResult } from '../_shared/quantile-studies'
import { lineAt } from '../_shared/robust'

const GRID = [0, 1]

/** The fan of linear quantile regressions on funnel data, with one level highlighted and crossings marked. */
export function QuantileFan() {
  const t = useTokens()
  const { values, set } = useParams({ tau: 0.9, n: 60, base: 0.1, growth: 0.8, seed: 1 })
  const { tau, n, base, growth, seed } = values
  const input = useMemo((): FanInput => ({ n, base, growth, seed }), [n, base, growth, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, FanResult>({
        name: 'fitting',
        module: 'robust-and-quantile-regression/_shared/quantile-studies',
        fn: 'fan',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<FanResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<FanResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const level = FAN_LEVELS.reduce(
    (best, v, k) => (Math.abs(v - tau) < Math.abs((FAN_LEVELS[best] ?? 0) - tau) ? k : best),
    0,
  )
  const truth = useMemo(() => {
    const z = toFlat(ndtri([FAN_LEVELS[level] ?? 0.5]))[0] ?? 0
    return { intercept: 1 + base * z, slope: 2 + growth * z }
  }, [level, base, growth])

  const summary = useMemo(() => {
    if (run === undefined) return undefined
    // Crossings of adjacent fitted levels inside [0, 1].
    const cross: [number, number][] = []
    for (let k = 0; k + 1 < run.lines.length; k++) {
      const a = run.lines[k]
      const b = run.lines[k + 1]
      if (a === undefined || b === undefined || Math.abs(a.slope - b.slope) < 1e-12) continue
      const xc = (b.intercept - a.intercept) / (a.slope - b.slope)
      if (xc > 0 && xc < 1) cross.push([xc, lineAt(a, xc)])
    }
    const line = run.lines[level]
    const below = line === undefined ? 0 : run.x.filter((v, i) => (run.y[i] ?? 0) < lineAt(line, v)).length
    return { cross, below: below / run.x.length, line }
  }, [run, level])

  const build = useCallback(
    (fig: Figure) => {
      const fan = run
        ? run.lines
            .filter((_, k) => k % 2 === 1)
            .map((l) => ({ x: GRID, y: GRID.map((v) => lineAt(l, v)), colour: t.muted, width: 1 }))
        : []
      const chosen = summary?.line
      return cartesian(
        [
          ...(run ? [points([{ name: 'data', x: run.x, y: run.y, colour: t.tab0, size: 4, opacity: 0.6 }])] : []),
          ...(fan.length > 0 ? [lines(fan)] : []),
          lines([
            {
              name: `true ${formatNumber(FAN_LEVELS[level] ?? 0)}-quantile`,
              x: GRID,
              y: GRID.map((v) => lineAt(truth, v)),
              colour: t.fg,
              dash: 'dashed',
            },
            ...(chosen
              ? [
                  {
                    name: `fitted ${formatNumber(FAN_LEVELS[level] ?? 0)}-quantile`,
                    x: GRID,
                    y: GRID.map((v) => lineAt(chosen, v)),
                    colour: t.tab1,
                    width: 2.5,
                  },
                ]
              : []),
          ]),
          ...(summary && summary.cross.length > 0
            ? [
                points([
                  {
                    name: 'crossing',
                    x: summary.cross.map((c) => c[0]),
                    y: summary.cross.map((c) => c[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-1, 6.5] } },
      )
    },
    [run, summary, truth, level, t],
  )

  const status = job.phase === 'running' ? ` (fitting… ${Math.round(100 * job.progress)}%)` : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A fan of linear quantile regressions"
      caption={`${n} points with mean $1 + 2x$ and Gaussian noise whose standard deviation grows from ${formatNumber(base)} at $x = 0$ to ${formatNumber(base + growth)} at $x = 1$. Each grey line is a linear quantile regression at one of the levels 0.1, 0.2, …, 0.9, fitted separately by linear programming; the orange line is the level you choose and the dashed ink line its true conditional quantile. The fan opens to the right because the spread grows. Ink diamonds mark where two neighbouring fitted levels, at steps of 0.05, cross inside the data range: there the fitted 0.6-quantile, say, lies below the fitted 0.55-quantile, which no distribution allows. Crossings gather near $x = 0$, where the true quantiles are close together, and at the ends of the range, where few points pin each line; more points or wider spacing between levels make them rarer.${status}`}
      controls={
        <>
          <NumberField
            label="quantile level $\tau$"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={0.95}
            step={0.05}
            ladder={[0.1, 0.25, 0.5, 0.75, 0.9]}
          />
          <NumberField
            label="points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={120}
            integer
            ladder={[20, 60, 120]}
          />
          <NumberField
            label="noise at $x = 0$"
            value={base}
            onChange={(v) => set({ base: v })}
            min={0.02}
            max={1}
            step={0.02}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField
            label="noise growth"
            value={growth}
            onChange={(v) => set({ growth: v })}
            min={0}
            max={2}
            step={0.1}
            ladder={[0, 0.4, 0.8, 1.5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'share of points below the fitted line', value: summary ? formatNumber(summary.below) : '…' },
        {
          label: 'fitted slope / true slope',
          value: summary?.line ? `${formatNumber(summary.line.slope)} / ${formatNumber(truth.slope)}` : '…',
        },
        { label: 'crossings in [0, 1]', value: summary ? String(summary.cross.length) : '…' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
