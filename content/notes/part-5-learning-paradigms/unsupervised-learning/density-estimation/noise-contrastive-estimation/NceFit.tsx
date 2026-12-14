import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { DOMAIN } from '../_shared/bimodal'
import type { NceInput, NceResult } from './nce.stage'

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const MASS_LIMIT = 0.15
const clampMass = (v: number) => Math.max(-MASS_LIMIT, Math.min(MASS_LIMIT, v))

/**
 * Noise-contrastive estimation of a quartic exponential-family model with a free log-normaliser c, fitted to a bimodal
 * sample against normal noise, beside maximum likelihood with the normaliser by quadrature; and the total mass of the
 * fitted model over a sweep of noise ratios ν and noise draws.
 */
export function NceFit() {
  const t = useTokens()
  const { values, set } = useParams({ nu: 4, noiseScale: 1, n: 300, seed: 1 })
  const { nu, noiseScale, n, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, NceResult>({
        name: 'fitting',
        module: 'noise-contrastive-estimation/nce',
        fn: 'nceStudy',
        input: (): NceInput => ({ n, nu, noiseScale, seed }),
      }),
    ],
    [n, nu, noiseScale, seed],
  )
  const job = useJob<NceResult>({ stages, inputs: [stages] })
  const run = useLastResult<NceResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                { name: 'noise density $q$', x: run.grid, y: run.noise, colour: t.muted, width: 1.5, dash: 'dotted' },
                { name: 'true density', x: run.grid, y: run.truth, colour: t.fg, width: 1.5, dash: 'dashed' },
                {
                  name: 'maximum likelihood',
                  x: run.grid,
                  y: run.mle,
                  colour: t.tab1,
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                },
                {
                  name: 'noise-contrastive fit',
                  x: run.grid,
                  y: run.nce,
                  colour: t.tab0,
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
              points([
                { name: 'sample', x: run.data, y: run.data.map(() => -0.012), colour: t.muted, size: 4, opacity: 0.5 },
              ]),
            ]
          : [],
        { figure: fig, x: { label: 'x', limits: DOMAIN }, y: { label: 'density', limits: [-0.025, 0.45] } },
      ),
    [run, stale, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([{ name: 'normalised', x: [0.8, 80], y: [0, 0], colour: t.muted, width: 1, dash: 'dashed' }]),
              points([
                {
                  name: 'one noise draw',
                  x: run.sweepNu,
                  y: run.sweepLogMass.map(clampMass),
                  colour: t.tab0,
                  size: 6,
                  opacity: stale ? 0.3 : 0.7,
                },
                {
                  name: 'current fit',
                  x: [nu],
                  y: [clampMass(run.logMass)],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 12,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'noise points per data point $\\nu$', scale: 'log', limits: [0.8, 80] },
          y: { label: 'log of the fitted model’s total mass', limits: [-MASS_LIMIT, MASS_LIMIT] },
        },
      ),
    [run, stale, nu, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning the normaliser by classification"
      caption="Left: a sample from $0.7\,\mathcal{N}(0, 1) + 0.3\,\mathcal{N}(3, 0.5^2)$ (ink, dashed) fitted with the unnormalised model $\log \tilde{p}(x) = \theta_1 u + \theta_2 u^2 + \theta_3 u^3 + \theta_4 u^4 + c$, with $u$ the standardised $x$. Noise-contrastive estimation (blue) trains a logistic classifier to tell the sample from $\nu$ times as many draws of the normal noise $q$ (grey, dotted), with $c$ as one more weight; maximum likelihood (orange) computes the normaliser by quadrature at every step. Right: $\log \int \tilde{p}$ of the noise-contrastive fit for five noise draws at each $\nu$ (blue dots; values beyond $\pm 0.15$ sit on the edge), with the current fit as an ink diamond. At a noise width of 1 the fits normalise themselves to within a few hundredths, and the spread shrinks as $\nu$ grows. Narrow the noise to 0.5: the data's tails then hold no noise, $\theta_4$ turns positive, so $\tilde{p}$ grows without bound in the tails and has no finite normaliser."
      controls={
        <>
          <NumberField
            label="noise ratio $\nu$"
            value={nu}
            onChange={(v) => set({ nu: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[1, 4, 16, 64]}
          />
          <NumberField
            label="noise width / data sd"
            value={noiseScale}
            onChange={(v) => set({ noiseScale: v })}
            min={0.3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="sample size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="noise seed"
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
        { label: 'fitted c (noise-contrastive)', value: run ? formatNumber(run.c) : '…' },
        { label: '−log Z of the likelihood fit', value: run ? formatNumber(run.cMle) : '…' },
        {
          label: '$\\log \\int \\tilde{p}$ of the noise-contrastive fit',
          value: run ? formatNumber(run.logMass) : '…',
        },
        { label: 'ISE, noise-contrastive', value: run ? formatNumber(run.iseNce) : '…' },
        { label: 'ISE, maximum likelihood', value: run ? formatNumber(run.iseMle) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildFit} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildSweep} />
      </div>
    </FigureFrame>
  )
}
