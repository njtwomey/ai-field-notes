import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, regretChart, regretRange, useLastResult } from '../_shared/figure'
import type { OmdInput, OmdResult, OmdSweep } from './omd.stage'

type Scenario = 'fixed' | 'switching'

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'fixed', label: 'expert 1 best' },
  { value: 'switching', label: 'best expert switches halfway' },
]

const H = Math.sqrt(3) / 2
/** A point of the 3-simplex in the plane: e1 at (0, 0), e2 at (1, 0), e3 at (1/2, sqrt(3)/2). */
const planar = (p: readonly number[]): [number, number] => [(p[1] ?? 0) + (p[2] ?? 0) / 2, (p[2] ?? 0) * H]

/**
 * Online gradient descent with Euclidean projection against exponentiated gradient (entropic mirror descent) on three
 * experts: their plays on the simplex, their regret against the best expert, and the regret of both as the number of
 * experts grows.
 */
export function SimplexPaths() {
  const t = useTokens()
  const { values, set } = useParams({ eta: 0.1, rounds: 500, gap: 0.1, scenario: 'fixed' as Scenario, seed: 1 })
  const { eta, rounds, gap, scenario, seed } = values
  const switching = scenario === 'switching'
  const pathStages = useMemo(
    () => [
      contentStage<undefined, OmdResult>({
        name: 'running',
        module: 'online-mirror-descent/omd',
        fn: 'omdStudy',
        input: (): OmdInput => ({ eta, rounds, gap, switching, seed }),
      }),
    ],
    [eta, rounds, gap, switching, seed],
  )
  const sweepStages = useMemo(
    () => [
      contentStage<undefined, OmdSweep>({
        name: 'sweeping experts',
        module: 'online-mirror-descent/omd',
        fn: 'omdSweep',
        input: (): OmdInput => ({ eta: 0, rounds, gap, switching, seed }),
      }),
    ],
    [rounds, gap, switching, seed],
  )
  const pathJob = useJob<OmdResult>({ stages: pathStages, inputs: [pathStages] })
  const sweepJob = useJob<OmdSweep>({ stages: sweepStages, inputs: [sweepStages] })
  const run = useLastResult<OmdResult | null>(pathJob.phase === 'done' ? pathJob.result : undefined, null)
  const sweep = useLastResult<OmdSweep | null>(sweepJob.phase === 'done' ? sweepJob.result : undefined, null)
  const opacity = pathJob.phase === 'running' ? 0.4 : 1

  const buildSimplex = useCallback(
    (fig: Figure) => {
      const path = (plays: number[][]) => {
        const xy = plays.map(planar)
        return { x: xy.map((p) => p[0]), y: xy.map((p) => p[1]) }
      }
      return cartesian(
        [
          lines([{ name: 'simplex', x: [0, 1, 0.5, 0], y: [0, 0, H, 0], colour: t.muted, width: 1 }]),
          ...(run
            ? [
                lines([
                  {
                    name: 'gradient descent',
                    ...path(run.ogdPlays),
                    colour: learnerColour(t, 'ogd'),
                    width: 1.5,
                    opacity,
                  },
                  {
                    name: 'exponentiated gradient',
                    ...path(run.egPlays),
                    colour: learnerColour(t, 'eg'),
                    width: 1.5,
                    opacity,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'experts',
              x: [0, 1, 0.5],
              y: [0, 0, H],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
            {
              name: 'expert labels',
              x: [-0.07, 1.07, 0.5],
              y: [-0.05, -0.05, H + 0.07],
              symbol: 'none',
              labels: ['1', '2', '3'],
              labelPosition: 'inside',
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { show: false, splitLine: false, limits: [-0.12, 1.12] },
          y: { show: false, splitLine: false, limits: [-0.12, H + 0.12] },
        },
      )
    },
    [run, opacity, t],
  )

  const yLimits = useHeldRange(
    regretRange(run ? [run.ogdRegret, run.egRegret] : []),
    `${rounds}-${gap}-${scenario}-${seed}`,
  )
  const buildRegret = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              { name: 'gradient descent', regret: run.ogdRegret, colour: learnerColour(t, 'ogd'), opacity },
              { name: 'exponentiated gradient', regret: run.egRegret, colour: learnerColour(t, 'eg'), opacity },
            ]
          : [],
        { yLimits, yLabel: 'regret against the best expert' },
      ),
    [run, yLimits, opacity, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const y = niceRange(padRange(extentOf([0, ...(sweep ? [...sweep.ogd, ...sweep.eg] : [])]) ?? [0, 1], 0.06))
      const op = sweepJob.phase === 'running' ? 0.4 : 1
      return cartesian(
        sweep
          ? [
              lines([
                {
                  name: 'gradient descent, $\\eta = \\sqrt{2/(NT)}$',
                  x: sweep.experts,
                  y: sweep.ogd,
                  colour: learnerColour(t, 'ogd'),
                  markers: true,
                  opacity: op,
                },
                {
                  name: 'exponentiated gradient, $\\eta = \\sqrt{8 \\ln N / T}$',
                  x: sweep.experts,
                  y: sweep.eg,
                  colour: learnerColour(t, 'eg'),
                  markers: true,
                  opacity: op,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'number of experts N', scale: 'log', limits: [2, 128] },
          y: { label: 'regret after T rounds', limits: y },
        },
      )
    },
    [sweep, sweepJob.phase, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two geometries on the simplex"
      caption="Expert losses in $\{0, 1\}$: the best expert has mean loss $0.5 - \text{gap}$, the others 0.5. Top left: the plays of online gradient descent with Euclidean projection (blue) and of exponentiated gradient, mirror descent with the negative entropy (pink), from the centre of the simplex, both with step $\eta$. Euclidean steps move by the same amount in every direction and are cut by the projection at the edges; multiplicative steps shrink a weight in proportion to its size, so the entropic path bends into the winning vertex. Top right: regret against the best expert so far. Bottom: regret after $T$ rounds as the number of experts $N$ grows, each learner with the step its worst-case bound picks. The Euclidean bound has $G = \sqrt{N}$ and its step shrinks as $1/\sqrt{N}$; the entropic bound pays $\ln N$."
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.003}
            max={10}
            log
            ladder={[0.03, 0.1, 0.3, 1]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={50}
            max={2000}
            step={50}
            integer
            ladder={[200, 500, 2000]}
          />
          <NumberField label="gap" value={gap} onChange={(v) => set({ gap: v })} min={0} max={0.4} step={0.02} />
          <Choice label="losses" value={scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'regret, gradient descent', value: last(run?.ogdRegret) },
        { label: 'regret, exponentiated gradient', value: last(run?.egRegret) },
        { label: 'entropic step √(8 ln 3/T)', value: formatNumber(Math.sqrt((8 * Math.log(3)) / rounds)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart className="min-w-0" square build={buildSimplex} />
        <ResponsiveChart className="min-w-0" aspect={480 / 340} build={buildRegret} />
      </div>
      <ResponsiveChart className="mt-4" aspect={720 / 240} narrowAspect={360 / 260} build={buildSweep} />
    </FigureFrame>
  )
}
