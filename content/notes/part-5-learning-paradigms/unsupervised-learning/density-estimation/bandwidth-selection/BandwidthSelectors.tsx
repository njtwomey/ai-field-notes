import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { DOMAIN } from '../_shared/bimodal'
import type { SelectorsInput, SelectorsResult } from './selectors.stage'

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Each selector's palette slot, fixed across both panels. */
const slot = (t: Tokens, i: number) => [t.tab0, t.tab1, t.tab2, t.tab3][i] ?? t.fg

/**
 * Four bandwidth selectors on one bimodal sample: the kernel estimate each one gives over the true density, and the
 * least-squares cross-validation score beside the integrated squared error it estimates, over a grid of bandwidths.
 */
export function BandwidthSelectors() {
  const t = useTokens()
  const { values, set } = useParams({ n: 200, seed: 17 })
  const { n, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, SelectorsResult>({
        name: 'selecting bandwidths',
        module: 'bandwidth-selection/selectors',
        fn: 'selectors',
        input: (): SelectorsInput => ({ n, seed }),
      }),
    ],
    [n, seed],
  )
  const job = useJob<SelectorsResult>({ stages, inputs: [stages] })
  const run = useLastResult<SelectorsResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                { name: 'true density', x: run.grid, y: run.truth, colour: t.fg, width: 1.5, dash: 'dashed' },
                ...run.selections.map((s, i) => ({
                  name: s.name,
                  x: run.grid,
                  y: s.estimate,
                  colour: slot(t, i),
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                })),
              ]),
              points([
                { name: 'sample', x: run.data, y: run.data.map(() => -0.015), colour: t.muted, size: 4, opacity: 0.6 },
              ]),
            ]
          : [],
        { figure: fig, x: { label: '$x$', limits: DOMAIN }, y: { label: 'density', limits: [-0.03, 0.4] } },
      ),
    [run, stale, t],
  )

  const curveTop = run ? Math.max(...run.ise, ...run.lscv.filter(Number.isFinite)) : 0.05
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                { name: 'ISE on this sample', x: run.hs, y: run.ise, colour: t.fg, width: 2 },
                {
                  name: 'LSCV score + $R(f)$',
                  x: run.hs,
                  y: run.lscv,
                  colour: t.muted,
                  width: 2,
                  dash: 'dashed',
                },
              ]),
              points(
                run.selections.map((s, i) => ({
                  name: s.name,
                  x: [s.h],
                  y: [s.ise],
                  colour: slot(t, i),
                  symbol: 'diamond' as const,
                  size: 12,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'bandwidth $h$', limits: [0, 1.2] },
          y: { label: 'squared error', limits: [Math.min(0, ...(run?.lscv ?? [0])), curveTop * 1.05] },
        },
      ),
    [run, t, curveTop],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four bandwidth selectors on one sample"
      caption="Left: Gaussian kernel density estimates of a sample (grey dots below the axis) from $0.7\,\mathcal{N}(0, 1) + 0.3\,\mathcal{N}(3, 0.5^2)$ (dashed ink) with the bandwidth chosen by Silverman's rule (blue), least-squares cross-validation (orange), the Sheather–Jones plug-in (green) and likelihood cross-validation (amber). Right: the integrated squared error of the estimate on this sample at each bandwidth $h$ (solid ink), and the least-squares cross-validation score shifted up by the constant $R(f) = \int f^2$ (dashed grey), which makes it an unbiased estimate of the mean integrated squared error; each selector's choice is a diamond in its colour on the error curve. Silverman's rule assumes one Gaussian mode; on the default sample it picks the widest bandwidth, which flattens the narrow mode. Change the seed to see how much the cross-validated choices move from sample to sample, and raise $n$ to see the data-driven choices close in on the best bandwidth."
      controls={
        <>
          <NumberField
            label="sample size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...(run?.selections ?? []).map((s) => ({
          label: s.name,
          value: `h = ${formatNumber(s.h)}, ISE ${formatNumber(s.ise)}`,
        })),
        { label: 'best h on the grid', value: run ? formatNumber(run.bestH) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildDensity} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
