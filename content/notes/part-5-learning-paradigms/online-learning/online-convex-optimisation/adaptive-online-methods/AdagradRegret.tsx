import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, regretChart, regretRange, useLastResult } from '../_shared/figure'
import type { AdagradInput, AdagradResult } from './adagrad.stage'

/**
 * AdaGrad against online gradient descent on linear losses with sparse sign gradients over the box [-1, 1]^d: regret
 * against the best corner, and the final weight of each feature beside the comparator.
 */
export function AdagradRegret() {
  const t = useTokens()
  const { values, set } = useParams({
    dim: 100,
    rounds: 2000,
    exponent: 1.5,
    pull: 0.7,
    ogdScale: 1,
    adagradEta: Math.SQRT2,
    seed: 1,
  })
  const { dim, rounds, exponent, pull, ogdScale, adagradEta, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, AdagradResult>({
        name: 'running',
        module: 'adaptive-online-methods/adagrad',
        fn: 'adagradStudy',
        input: (): AdagradInput => ({ dim, rounds, exponent, pull, ogdScale, adagradEta, seed }),
      }),
    ],
    [dim, rounds, exponent, pull, ogdScale, adagradEta, seed],
  )
  const job = useJob<AdagradResult>({ stages, inputs: [stages] })
  const run = useLastResult<AdagradResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1

  const yLimits = useHeldRange(
    regretRange(run ? [run.ogdRegret, run.adagradRegret] : []),
    `${dim}-${rounds}-${exponent}-${pull}-${seed}`,
  )

  const buildRegret = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              { name: 'online gradient descent', regret: run.ogdRegret, colour: learnerColour(t, 'ogd'), opacity },
              { name: 'AdaGrad', regret: run.adagradRegret, colour: learnerColour(t, 'adagrad'), opacity },
            ]
          : [],
        { yLimits, yLabel: 'regret against the best corner' },
      ),
    [run, yLimits, opacity, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) => {
      const features = run ? run.comparator.map((_, i) => i + 1) : []
      return cartesian(
        run
          ? [
              points([
                {
                  name: 'best corner $u$',
                  x: features,
                  y: run.comparator,
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 7,
                },
                {
                  name: 'online gradient descent',
                  x: features,
                  y: run.ogdWeights,
                  colour: learnerColour(t, 'ogd'),
                  size: 5,
                  opacity: 0.8 * opacity,
                },
                {
                  name: 'AdaGrad',
                  x: features,
                  y: run.adagradWeights,
                  colour: learnerColour(t, 'adagrad'),
                  size: 5,
                  opacity: 0.8 * opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'feature $i$ (rarer to the right)', scale: 'log', limits: [1, dim] },
          y: { label: 'final weight $w_{T,i}$', limits: [-1.15, 1.15] },
        },
      )
    },
    [run, opacity, dim, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Per-coordinate steps on sparse gradients"
      caption="Linear losses $f_t(w) = \langle g_t, w \rangle$ on the box $[-1, 1]^d$. Coordinate $i$ of $g_t$ is non-zero with probability $i^{-\mathrm{exponent}}$, and then $-1$ with probability $p$ (the sign pull, 0.7 by default) and $+1$ otherwise, so the best fixed point is the corner $u_i = -\operatorname{sign}(\sum_t g_{t,i})$. Left: regret of online gradient descent with one step size (by default the best fixed step in hindsight, $D_2/\sqrt{\sum_t \|g_t\|^2}$) and of diagonal AdaGrad with $\eta = D_\infty/\sqrt{2} = \sqrt{2}$. Right: each learner's final weights against the corner, features on a log axis. Frequent features (left) are learned by both. A feature seen a handful of times gets one step of size $\eta/|g| = \sqrt{2}$ from AdaGrad, which reaches the edge of the box, while online gradient descent moves it by its small global step. Exponent 0 makes every feature dense, and the advantage disappears."
      controls={
        <>
          <NumberField
            label="features $d$"
            value={dim}
            onChange={(v) => set({ dim: v })}
            min={5}
            max={300}
            step={1}
            integer
            ladder={[10, 100, 300]}
          />
          <NumberField
            label="sparsity exponent"
            value={exponent}
            onChange={(v) => set({ exponent: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="sign pull"
            value={pull}
            onChange={(v) => set({ pull: v })}
            min={0.5}
            max={1}
            step={0.05}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={100}
            max={5000}
            step={100}
            integer
            ladder={[500, 2000, 5000]}
          />
          <NumberField
            label="OGD step ÷ best fixed step"
            value={ogdScale}
            onChange={(v) => set({ ogdScale: v })}
            min={0.01}
            max={100}
            log
            ladder={[0.1, 1, 10]}
          />
          <NumberField
            label="AdaGrad $\eta$"
            value={adagradEta}
            onChange={(v) => set({ adagradEta: v })}
            min={0.01}
            max={100}
            log
            ladder={[0.1, Math.SQRT2, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'OGD regret', value: last(run?.ogdRegret) },
        { label: 'OGD bound $D_2 \\sqrt{\\sum_t \\|g_t\\|^2}$', value: run ? formatNumber(run.ogdBound) : '…' },
        { label: 'AdaGrad regret', value: last(run?.adagradRegret) },
        {
          label: 'AdaGrad bound $\\sqrt{2} D_\\infty \\sum_i \\|g_{1:T,i}\\|$',
          value: run ? formatNumber(run.adagradBound) : '…',
        },
        { label: 'OGD step $\\eta$', value: run ? formatNumber(run.ogdEta) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildRegret} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
