import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  DraggableLine,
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
import type { CompareInput, CompareSweep, CompareTraces } from './compare.stage'

/**
 * Online gradient descent, AdaGrad, the online Newton step and follow the regularised leader on one stream of
 * logistic losses: regret traces at the chosen sparsity and drift, and final regret over a sweep of sparsities.
 */
export function CompareLearners() {
  const t = useTokens()
  const { values, set } = useParams({
    sparsity: 2,
    drift: 0,
    dim: 20,
    rounds: 2000,
    ogdRate: 1,
    adagradEta: 1,
    onsGamma: 0.3,
    ftrlRate: 1,
    seed: 1,
  })
  const { sparsity, drift, dim, rounds, ogdRate, adagradEta, onsGamma, ftrlRate, seed } = values
  const traceStages = useMemo(
    () => [
      contentStage<undefined, CompareTraces>({
        name: 'running four learners',
        module: 'comparing-online-learners/compare',
        fn: 'compareTraces',
        input: (): CompareInput => ({ dim, rounds, sparsity, drift, ogdRate, adagradEta, onsGamma, ftrlRate, seed }),
      }),
    ],
    [dim, rounds, sparsity, drift, ogdRate, adagradEta, onsGamma, ftrlRate, seed],
  )
  const sweepStages = useMemo(
    () => [
      contentStage<undefined, CompareSweep>({
        name: 'sweeping sparsity',
        module: 'comparing-online-learners/compare',
        fn: 'compareSweep',
        input: (): CompareInput => ({ dim, rounds, sparsity: 0, drift, ogdRate, adagradEta, onsGamma, ftrlRate, seed }),
      }),
    ],
    [dim, rounds, drift, ogdRate, adagradEta, onsGamma, ftrlRate, seed],
  )
  const traceJob = useJob<CompareTraces>({ stages: traceStages, inputs: [traceStages] })
  const sweepJob = useJob<CompareSweep>({ stages: sweepStages, inputs: [sweepStages] })
  const run = useLastResult<CompareTraces | null>(traceJob.phase === 'done' ? traceJob.result : undefined, null)
  const sweep = useLastResult<CompareSweep | null>(sweepJob.phase === 'done' ? sweepJob.result : undefined, null)
  const opacity = traceJob.phase === 'running' ? 0.4 : 1
  const sweepOpacity = sweepJob.phase === 'running' ? 0.4 : 1

  const yLimits = useHeldRange(
    regretRange(run ? [run.ogd, run.adagrad, run.ons, run.ftrl] : []),
    `${dim}-${rounds}-${sparsity}-${drift}-${seed}`,
  )

  const buildTraces = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              { name: 'online gradient descent', regret: run.ogd, colour: learnerColour(t, 'ogd'), opacity },
              { name: 'AdaGrad', regret: run.adagrad, colour: learnerColour(t, 'adagrad'), opacity },
              { name: 'online Newton step', regret: run.ons, colour: learnerColour(t, 'ons'), opacity },
              { name: 'FTRL', regret: run.ftrl, colour: learnerColour(t, 'ftrl'), opacity },
            ]
          : [],
        { yLimits, yLabel: 'regret against the logistic fit' },
      ),
    [run, yLimits, opacity, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const all = sweep ? [...sweep.ogd, ...sweep.adagrad, ...sweep.ons, ...sweep.ftrl] : []
      const y = niceRange(padRange(extentOf([0, ...all]) ?? [0, 1], 0.06))
      const curve = (name: string, ys: number[], colour: string) => ({
        name,
        x: sweep ? sweep.sparsity : [],
        y: ys,
        colour,
        markers: true,
        opacity: sweepOpacity,
      })
      return cartesian(
        sweep
          ? [
              lines([
                curve('online gradient descent', sweep.ogd, learnerColour(t, 'ogd')),
                curve('AdaGrad', sweep.adagrad, learnerColour(t, 'adagrad')),
                curve('online Newton step', sweep.ons, learnerColour(t, 'ons')),
                curve('FTRL', sweep.ftrl, learnerColour(t, 'ftrl')),
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'sparsity exponent', limits: [0, 2.5] },
          y: { label: 'regret after $T$ rounds', limits: y },
        },
      )
    },
    [sweep, sweepOpacity, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four online learners on one logistic stream"
      caption="Logistic losses on $d$ binary-sign features: feature $i$ is active with probability $\max(0.01, i^{-\mathrm{sparsity}})$, and rare features carry larger weights. The generating weights turn by drift quarter turns over the stream. Regret is measured against the logistic fit to the whole stream. Left: cumulative regret at the chosen settings. Right: regret after $T$ rounds for six sparsity exponents, with the same step sizes; drag the vertical line to choose the sparsity shown on the left. Dense features (exponent 0) favour plain online gradient descent and FTRL. Once rare features matter, AdaGrad's per-coordinate steps and the online Newton step's full preconditioner reach their weights quickly and finish with a fraction of the regret. With drift, the fixed comparator is a weak target and the adaptive learners finish below it."
      controls={
        <>
          <NumberField
            label="sparsity exponent"
            value={sparsity}
            onChange={(v) => set({ sparsity: v })}
            min={0}
            max={2.5}
            step={0.1}
          />
          <NumberField
            label="drift (quarter turns)"
            value={drift}
            onChange={(v) => set({ drift: v })}
            min={0}
            max={4}
            step={0.25}
          />
          <NumberField
            label="features $d$"
            value={dim}
            onChange={(v) => set({ dim: v })}
            min={2}
            max={40}
            step={1}
            integer
            ladder={[5, 20, 40]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={200}
            max={4000}
            step={100}
            integer
            ladder={[500, 2000, 4000]}
          />
          <NumberField
            label="OGD: $\eta_t = c/\sqrt{t}$, $c$"
            value={ogdRate}
            onChange={(v) => set({ ogdRate: v })}
            min={0.01}
            max={30}
            log
            ladder={[0.1, 1, 3]}
          />
          <NumberField
            label="AdaGrad $\eta$"
            value={adagradEta}
            onChange={(v) => set({ adagradEta: v })}
            min={0.01}
            max={30}
            log
            ladder={[0.3, 1, 7]}
          />
          <NumberField
            label="Newton step $\gamma$"
            value={onsGamma}
            onChange={(v) => set({ onsGamma: v })}
            min={0.01}
            max={30}
            log
            ladder={[0.1, 0.3, 1]}
          />
          <NumberField
            label="FTRL: $\eta_t = c/\sqrt{t}$, $c$"
            value={ftrlRate}
            onChange={(v) => set({ ftrlRate: v })}
            min={0.01}
            max={30}
            log
            ladder={[0.1, 1, 3]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'online gradient descent', value: last(run?.ogd) },
        { label: 'AdaGrad', value: last(run?.adagrad) },
        { label: 'online Newton step', value: last(run?.ons) },
        { label: 'FTRL', value: last(run?.ftrl) },
        {
          label: 'comparator $\\|u\\|_2$ ($\\max_i |u_i|$)',
          value: run ? `${formatNumber(run.comparatorNorm)} (${formatNumber(run.comparatorMax)})` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildTraces} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={sparsity}
              onChange={(v) => set({ sparsity: v })}
              min={0}
              max={2.5}
              step={0.1}
              label="sparsity"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
