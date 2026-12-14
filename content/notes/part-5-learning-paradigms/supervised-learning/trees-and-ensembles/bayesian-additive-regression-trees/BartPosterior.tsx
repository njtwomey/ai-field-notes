import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { BART_GRID, BART_RANGE, type BartInput, type BartResult, bartTruth } from '../_shared/bart'

/**
 * BART fitted by backfitting MCMC to noisy draws from a step plus a sine: the posterior mean, a pointwise 90% band and
 * thin posterior draws on the left; the noise standard deviation after every sweep on the right.
 */
export function BartPosterior() {
  const t = useTokens()
  const { values, set } = useParams({ trees: 50, k: 2, n: 100, noise: 0.3, burn: 200, kept: 300, draws: 5, seed: 1 })
  const { trees, k, n, noise, burn, kept, draws, seed } = values
  const input = useMemo(
    (): BartInput => ({ n, noise, trees, burn, draws: kept, k, seed }),
    [n, noise, trees, burn, kept, k, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, BartResult>({
        name: 'running the backfitting sampler',
        module: 'trees-and-ensembles/_shared/bart',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BartResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<BartResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const buildFit = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: '$x$', limits: BART_RANGE },
        y: { label: '$y$', limits: [-1.2, 2.2] as [number, number] },
      }
      if (run === undefined) return cartesian([], axes)
      const shown = run.samples.slice(0, draws)
      return cartesian(
        [
          points([{ name: 'training data', x: run.x, y: run.y, colour: t.muted, size: 3 }]),
          band([
            {
              name: 'pointwise 90% posterior band',
              x: BART_GRID,
              lower: run.lower,
              upper: run.upper,
              colour: t.tab0,
              opacity: 0.2,
            },
          ]),
          lines([
            ...shown.map((s, i) => ({
              name: i === 0 ? 'posterior draws' : undefined,
              x: BART_GRID,
              y: s,
              colour: t.tab0,
              width: 0.7,
              opacity: 0.6,
            })),
            { name: 'posterior mean', x: BART_GRID, y: run.mean, colour: t.tab0, width: 2 },
            {
              name: 'true curve',
              x: BART_GRID,
              y: BART_GRID.map(bartTruth),
              colour: t.fg,
              width: 1.2,
              dash: 'dashed' as const,
            },
          ]),
        ],
        axes,
      )
    },
    [run, draws, t],
  )

  const buildSigma = useCallback(
    (fig: Figure) => {
      const top = run === undefined ? 0.6 : 1.1 * Math.max(noise, ...run.sigma)
      const axes = {
        figure: fig,
        x: { label: 'sweep' },
        y: { label: 'noise sd $\\sigma$', limits: [0, top] as [number, number] },
      }
      if (run === undefined) return cartesian([], axes)
      const sweeps = run.sigma.map((_, i) => i + 1)
      return cartesian(
        [
          lines([
            { name: '$\\sigma$ after each sweep', x: sweeps, y: run.sigma, colour: t.tab1, width: 1 },
            {
              name: 'true $\\sigma$',
              x: [1, sweeps.length],
              y: [noise, noise],
              colour: t.fg,
              width: 1.2,
              dash: 'dashed' as const,
            },
            {
              name: 'end of burn-in',
              x: [burn, burn],
              y: [0, top],
              colour: t.muted,
              width: 1,
              dash: 'dotted' as const,
            },
          ]),
        ],
        axes,
      )
    },
    [run, noise, burn, t],
  )

  const status = job.phase === 'running' ? ` (sampling… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The BART posterior on a step plus a sine"
      caption={`${n} points (grey) from the dashed ink curve with noise of standard deviation ${noise}, fitted by a sum of $m = ${trees}$ trees with Chipman et al.'s default priors: split probability $0.95\\,(1 + \\text{depth})^{-2}$, leaf means with prior standard deviation $0.5/(k\\sqrt{m})$ on the target rescaled to $[-0.5, 0.5]$, and a noise prior with $\\nu = 3$ and $q = 0.9$. The sampler starts from single-leaf trees, discards ${burn} sweeps and keeps ${kept}. Left: the posterior mean of the curve (thick blue), a pointwise 90% band (shaded blue) and single posterior draws (thin blue). Right: the noise standard deviation $\\sigma$ after every sweep (orange), its true value (dashed ink) and the end of burn-in (dotted grey). A small $k$ lets each tree fit more of the noise, so $\\sigma$ settles below its true value; a large $k$ shrinks the leaves so much that the trees cannot follow the step, and $\\sigma$ absorbs the misfit. With $m = 1$ the model is a single Bayesian CART tree.${status}`}
      controls={
        <>
          <NumberField
            label="trees $m$"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 50, 200]}
          />
          <NumberField
            label="prior strength $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={0.25}
            max={6}
            step={0.25}
            ladder={[0.5, 1, 2, 5]}
          />
          <NumberField
            label="training points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            step={1}
            integer
            ladder={[30, 100, 400]}
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="burn-in sweeps"
            value={burn}
            onChange={(v) => set({ burn: v })}
            min={0}
            max={1000}
            step={1}
            integer
            ladder={[0, 50, 200, 1000]}
          />
          <NumberField
            label="kept sweeps"
            value={kept}
            onChange={(v) => set({ kept: v })}
            min={20}
            max={1000}
            step={1}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="posterior draws drawn"
            value={draws}
            onChange={(v) => set({ draws: v })}
            min={0}
            max={20}
            step={1}
            integer
            ladder={[0, 5, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'mean squared error of the posterior mean', value: run ? formatNumber(run.mse) : '…' },
        { label: 'share of the true curve inside the 90% band', value: run ? formatNumber(run.coverage) : '…' },
        {
          label: 'posterior mean of σ',
          value: run
            ? formatNumber(run.sigma.slice(burn).reduce((a, v) => a + v, 0) / Math.max(1, run.sigma.length - burn))
            : '…',
        },
        { label: 'mean leaves per tree', value: run ? formatNumber(run.meanLeaves) : '…' },
        { label: 'share of tree moves accepted', value: run ? formatNumber(run.acceptance) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <ResponsiveChart aspect={3 / 2} build={buildFit} />
        </div>
        <ResponsiveChart aspect={3 / 4} build={buildSigma} />
      </div>
    </FigureFrame>
  )
}
