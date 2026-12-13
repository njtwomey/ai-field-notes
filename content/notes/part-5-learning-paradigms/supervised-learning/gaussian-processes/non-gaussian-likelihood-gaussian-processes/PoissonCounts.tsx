import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { COUNT_GRID, trueLogRate, type CountInput, type CountResult } from './likelihoods.stage'

const X_RANGE: [number, number] = [0, 10]
const Y_RANGE: [number, number] = [-3, 14]
const Z90 = 1.645
const TRUE_RATE = COUNT_GRID.map((x) => Math.exp(trueLogRate(x)))
const rmse = (rate: readonly number[]) =>
  Math.sqrt(rate.reduce((s, v, i) => s + (v - TRUE_RATE[i]) ** 2, 0) / Math.max(rate.length, 1))

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Counts along a line: a Poisson GP with a log link beside a Gaussian GP fitted to the raw counts. */
export function PoissonCounts() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 40, seed: 3, ell: 1.5 })
  const input = useMemo<CountInput>(() => ({ n: state.n, seed: state.seed, ell: state.ell }), [state])
  const stages = useMemo(
    () => [
      contentStage<undefined, CountResult>({
        name: 'fitting',
        module: 'non-gaussian-likelihood-gaussian-processes/likelihoods',
        fn: 'countFits',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CountResult>({ stages, inputs: [input] })
  const r = useLastResult<CountResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const summary = useMemo(() => {
    if (!r) return null
    const p = r.poisson
    const g = r.gaussian
    return {
      poissonRate: p.mean.map(Math.exp),
      poissonLower: p.mean.map((m, i) => Math.exp(m - Z90 * p.sd[i])),
      poissonUpper: p.mean.map((m, i) => Math.exp(m + Z90 * p.sd[i])),
      gaussLower: g.mean.map((m, i) => m - Z90 * g.sd[i]),
      gaussUpper: g.mean.map((m, i) => m + Z90 * g.sd[i]),
    }
  }, [r])

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.45 : 1
      const fits =
        r && summary
          ? [
              band([
                {
                  name: 'Gaussian GP 90% band',
                  x: COUNT_GRID,
                  lower: summary.gaussLower,
                  upper: summary.gaussUpper,
                  colour: t.tab0,
                  opacity: 0.12,
                },
                {
                  name: 'Poisson GP 90% band',
                  x: COUNT_GRID,
                  lower: summary.poissonLower,
                  upper: summary.poissonUpper,
                  colour: t.tab1,
                  opacity: 0.18,
                },
              ]),
              lines([
                { name: 'zero', x: X_RANGE, y: [0, 0], colour: t.muted, width: 1 },
                { name: 'Gaussian GP mean', x: COUNT_GRID, y: r.gaussian.mean, colour: t.tab0, opacity },
                { name: 'Poisson GP rate $e^{\\mu}$', x: COUNT_GRID, y: summary.poissonRate, colour: t.tab1, opacity },
              ]),
              points([{ name: 'counts', x: r.x, y: r.y, colour: t.fg, size: 5 }]),
            ]
          : []
      return cartesian(
        [lines([{ name: 'true rate', x: COUNT_GRID, y: TRUE_RATE, colour: t.muted, dash: 'dashed' }]), ...fits],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'count', limits: Y_RANGE } },
      )
    },
    [r, summary, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Counts with a Poisson likelihood"
      caption="Counts drawn from a Poisson distribution whose rate $e^{f(x)}$ (dashed) has log rate $f(x) = 1 + \sin(x) - 0.1x$. The Poisson GP puts the GP prior on the log rate and approximates its posterior by a variational Gaussian; the line is the posterior median rate $e^{\mu}$ and the band its 90% interval, which is skewed and stays positive. The Gaussian GP treats the counts as real numbers with constant noise: its band has the same width where the rate is near 0 as where it is near 7, and it runs below zero."
      controls={
        <>
          <NumberField
            label="counts $N$"
            value={state.n}
            onChange={(n) => set({ n })}
            min={10}
            max={120}
            step={1}
            integer
            ladder={[10, 20, 40, 80, 120]}
          />
          <NumberField
            label="length-scale $\ell$"
            value={state.ell}
            onChange={(ell) => set({ ell })}
            min={0.3}
            max={5}
            step={0.1}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'Poisson GP: rate RMSE',
          value: summary ? formatNumber(Number(rmse(summary.poissonRate).toFixed(3))) : '…',
        },
        { label: 'Gaussian GP: rate RMSE', value: r ? formatNumber(Number(rmse(r.gaussian.mean).toFixed(3))) : '…' },
        {
          label: 'Gaussian GP: lowest band edge',
          value: summary ? formatNumber(Number(Math.min(...summary.gaussLower).toFixed(2))) : '…',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
