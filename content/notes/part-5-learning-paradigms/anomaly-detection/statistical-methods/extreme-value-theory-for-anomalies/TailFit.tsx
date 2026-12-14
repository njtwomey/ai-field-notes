import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Tex,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  gaussianSurvival,
  meanExcessCurve,
  potFit,
  potSurvival,
  sampleQuantile,
  TAIL_SOURCES,
  tailSample,
  trueExceedanceQuantile,
  trueSurvival,
  type TailSource,
} from '../_shared/statistical-outliers'

const SOURCES = (Object.keys(TAIL_SOURCES) as TailSource[]).map((value) => ({
  value,
  label: TAIL_SOURCES[value].label,
}))

/**
 * Peaks over threshold on a sample of scores: the empirical tail, the generalised Pareto fit above a draggable
 * threshold (omai fitGpd and returnLevel), the true tail and a Gaussian fit, beside the mean excess plot.
 */
export function TailFit() {
  const t = useTokens()
  const { values, set } = useParams({ source: 't3' as TailSource, n: 10000, q: 1e-4, level: 0.98, seed: 1 })
  const { source, n, q, level, seed } = values
  const sorted = useMemo(() => tailSample(source, n, seed), [source, n, seed])
  const threshold = useMemo(() => sampleQuantile(sorted, level), [sorted, level])
  const fit = useMemo(() => potFit(sorted, threshold, q), [sorted, threshold, q])
  const truth = useMemo(() => trueExceedanceQuantile(source, q), [source, q])
  const empirical = useMemo(() => sampleQuantile(sorted, 1 - q), [sorted, q])
  /** The threshold's draggable range: from the median to the 15th-largest value. */
  const range: [number, number] = [sampleQuantile(sorted, 0.5), sorted[Math.max(n - 16, 0)]]
  const toLevel = (v: number) => {
    let k = 0
    while (k < n && sorted[k] <= v) k++
    return Math.min(Math.max(k / n, 0.5), 1 - 15 / n)
  }

  const tail = useMemo(() => {
    const start = Math.max(Math.min(Math.floor(0.9 * n), Math.floor(level * n) - 20), 0)
    const xs = sorted.slice(start)
    const ps = xs.map((_, i) => (n - (start + i) - 0.5) / n)
    const xMax = Math.max(sorted[n - 1], fit?.zq ?? 0, truth) * 1.1
    const grid = Array.from({ length: 200 }, (_, i) => sorted[start] + (i * (xMax - sorted[start])) / 199)
    const above = grid.filter((z) => z >= threshold)
    const yMin = Math.min(q, 0.5 / n) / 5
    const gauss = gaussianSurvival(sorted, grid)
    const keep = (ys: number[]) => ys.map((y) => (y >= yMin ? y : NaN))
    return {
      xs,
      ps,
      xMax,
      yMin,
      grid,
      above: fit ? above : [],
      model: fit ? keep(potSurvival(fit, n, above)) : [],
      truth: keep(trueSurvival(source, grid)),
      gauss: keep(gauss),
    }
  }, [sorted, n, fit, truth, threshold, level, q, source])

  const excess = useMemo(() => {
    const lo = sampleQuantile(sorted, 0.5)
    const hi = sorted[Math.max(n - 11, 0)]
    return meanExcessCurve(
      sorted,
      Array.from({ length: 60 }, (_, i) => lo + (i * (hi - lo)) / 59),
    )
  }, [sorted, n])

  const buildTail = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true tail', x: tail.grid, y: tail.truth, colour: t.fg, width: 1.5, dash: 'dashed' },
            { name: 'Gaussian fit', x: tail.grid, y: tail.gauss, colour: t.tab1, width: 2 },
            { name: 'generalised Pareto above t', x: tail.above, y: tail.model, colour: t.tab0, width: 1.5 },
            {
              name: `q = ${formatNumber(q)}`,
              x: [tail.grid[0], tail.xMax],
              y: [q, q],
              colour: t.muted,
              width: 1,
              dash: 'dotted',
            },
          ]),
          points([
            { name: 'sample', x: tail.xs, y: tail.ps, colour: t.muted, size: 5 },
            ...(fit
              ? [{ name: 'fitted q-quantile', x: [fit.zq], y: [q], colour: t.fg, size: 12, symbol: 'diamond' }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'tail: P(X > z)',
          x: { label: 'score z', limits: [tail.grid[0], tail.xMax] },
          y: { label: 'exceedance probability', scale: 'log', limits: [tail.yMin, 0.2] },
        },
      ),
    [tail, fit, q, t],
  )

  const buildExcess = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ x: excess.u, lower: excess.lower, upper: excess.upper, colour: t.tab0, opacity: 0.15 }]),
          lines([{ name: 'mean excess e(u)', x: excess.u, y: excess.e, colour: t.tab0, width: 2.5 }]),
        ],
        {
          figure: fig,
          title: 'mean excess: E[X − u | X > u]',
          x: { label: 'threshold u' },
          y: { label: 'mean excess' },
        },
      ),
    [excess, t],
  )

  const lineProps = {
    axis: 'x' as const,
    value: threshold,
    onChange: (v: number) => set({ level: toLevel(v) }),
    min: range[0],
    max: range[1],
    colour: t.tab0,
    label: 'threshold t',
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A generalised Pareto tail fitted above a threshold"
      caption={
        <>
          {`${n.toLocaleString('en-GB')} draws from a ${TAIL_SOURCES[source].label}. Left: the largest 10% of the sample as exceedance probabilities on a log scale (grey), the true tail (ink dashed), a Gaussian fitted to the whole sample (orange) and the generalised Pareto distribution fitted by maximum likelihood to the excesses over the threshold `}
          <Tex>{'t'}</Tex>
          {` (blue). `}
          The ink diamond is <Tex>{'z_q'}</Tex>
          {`, the score the fit says is exceeded with probability `}
          <Tex>{'q'}</Tex>
          {`. Right: the mean excess above each threshold with a 95% band; it is close to linear where the generalised Pareto approximation holds. Drag the threshold in either panel.`}
        </>
      }
      controls={
        <>
          <Select label="scores" value={source} options={SOURCES} onChange={(v) => set({ source: v })} />
          <NumberField
            label="false-alarm probability q"
            value={q}
            onChange={(v) => set({ q: v })}
            min={1e-6}
            max={0.01}
            log
            ladder={[1e-3, 1e-4, 1e-5]}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={500}
            max={100000}
            step={500}
            integer
            ladder={[2000, 10000, 50000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'threshold t (quantile)', value: `${formatNumber(threshold)} (${formatNumber(100 * level)}%)` },
        {
          label: (
            <>
              excesses <Tex>{'N_t'}</Tex>
            </>
          ),
          value: String(fit?.exceedances ?? 0),
        },
        {
          label: 'shape ξ: fitted, true',
          value: `${fit ? formatNumber(fit.xi) : 'n/a'}, ${formatNumber(TAIL_SOURCES[source].xi)}`,
        },
        { label: 'scale σ', value: fit ? formatNumber(fit.sigma) : 'n/a' },
        {
          label: (
            <>
              <Tex>{'z_q'}</Tex> from the tail fit (95% interval)
            </>
          ),
          value: fit
            ? `${formatNumber(fit.zq)} (${formatNumber(fit.interval[0])} to ${formatNumber(fit.interval[1])})`
            : 'too few excesses',
        },
        {
          label: (
            <>
              true <Tex>{'z_q'}</Tex>
            </>
          ),
          value: formatNumber(truth),
        },
        {
          label: (
            <>
              Gaussian <Tex>{'z_q'}</Tex>
            </>
          ),
          value: fit ? formatNumber(fit.gaussian) : 'n/a',
        },
        { label: 'empirical (1 − q) quantile', value: formatNumber(empirical) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildTail} overlay={<DraggableLine {...lineProps} />} />
        <ResponsiveChart aspect={1.2} build={buildExcess} overlay={<DraggableLine {...lineProps} />} />
      </div>
    </FigureFrame>
  )
}
