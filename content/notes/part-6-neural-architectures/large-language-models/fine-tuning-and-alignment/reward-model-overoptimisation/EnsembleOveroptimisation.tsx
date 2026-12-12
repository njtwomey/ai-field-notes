import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/hooks'
import {
  bestOfNCurve,
  combineScores,
  tiltedCurve,
  type Combine,
  type Curve,
  type EnsembleInput,
  type EnsembleStudy,
} from '../_shared/overoptimisation'

type Proxy = 'linear' | 'quadratic'
const PROXIES: { value: Proxy; label: string }[] = [
  { value: 'linear', label: 'linear in x₁, x₂ (misspecified)' },
  { value: 'quadratic', label: 'quadratic in x₁, x₂ (can match gold)' },
]
const COMBINES: { value: Combine; label: string }[] = [
  { value: 'single', label: 'one reward model' },
  { value: 'mean', label: 'ensemble mean' },
  { value: 'min', label: 'ensemble minimum' },
  { value: 'penalised', label: 'mean − λ × standard deviation' },
]
/** The largest √KL drawn: the KL-regularised optimum's limit on the pool, √(log 4096). */
const D_MAX = 2.9

/** Linear interpolation of a curve's y at distance d (the curves' d increase along them). */
function at(d: readonly number[], y: readonly number[], x: number): number {
  if (x <= d[0]) return y[0]
  for (let i = 1; i < d.length; i++) {
    if (d[i] >= x) {
      const f = d[i] === d[i - 1] ? 1 : (x - d[i - 1]) / (d[i] - d[i - 1])
      return y[i - 1] + f * (y[i] - y[i - 1])
    }
  }
  return Number.NaN
}

export function EnsembleOveroptimisation() {
  const t = useTokens()
  const { values: state, set } = useParams({
    proxy: 'quadratic' as Proxy,
    comparisons: 100,
    temperature: 1,
    members: 5,
    combine: 'single' as Combine,
    lambda: 1,
    seed: 7,
    distance: 1.4,
  })
  const { proxy, comparisons, temperature, members, combine, lambda, seed, distance } = state

  // The M fits run in the stage worker; the last result stays drawn (faded) while a new one fits.
  const stages = useMemo(
    () => [
      contentStage<undefined, EnsembleStudy>({
        name: 'fitting',
        module: 'fine-tuning-and-alignment/_shared/overoptimisation',
        fn: 'ensemble',
        input: (): EnsembleInput => ({ proxy, comparisons, temperature, members, seed }),
      }),
    ],
    [proxy, comparisons, temperature, members, seed],
  )
  const job = useJob<EnsembleStudy>({ stages, inputs: [proxy, comparisons, temperature, members, seed] })
  const study = useLastResult(job.result)
  const fade = job.phase === 'running' ? 0.4 : 1

  // Combining and both optimisers are exact sums over the pool, cheap enough to redo on every change of combination.
  const curves = useMemo(() => {
    if (!study) return null
    const score = combineScores(study.scores, combine, lambda)
    return { bon: bestOfNCurve(score, study.gold), tilt: tiltedCurve(score, study.gold) }
  }, [study, combine, lambda])

  const build = useCallback(
    (fig: Figure) => {
      const peak = (c: Curve) => ({ x: [c.d[c.peak]], y: [c.gold[c.peak]] })
      return cartesian(
        curves
          ? [
              lines([
                {
                  name: 'best-of-n: optimised score',
                  x: curves.bon.d,
                  y: curves.bon.score,
                  colour: t.tab1,
                  width: 2,
                  opacity: fade,
                },
                {
                  name: 'best-of-n: gold',
                  x: curves.bon.d,
                  y: curves.bon.gold,
                  colour: t.tab0,
                  width: 2,
                  opacity: fade,
                },
                {
                  name: 'KL-regularised: optimised score',
                  x: curves.tilt.d,
                  y: curves.tilt.score,
                  colour: t.tab1,
                  width: 1.5,
                  dash: 'dashed',
                  opacity: fade,
                },
                {
                  name: 'KL-regularised: gold',
                  x: curves.tilt.d,
                  y: curves.tilt.gold,
                  colour: t.tab0,
                  width: 1.5,
                  dash: 'dashed',
                  opacity: fade,
                },
              ]),
              points([
                { name: 'gold peak, best-of-n', ...peak(curves.bon), colour: t.fg, symbol: 'diamond', size: 10 },
                { name: 'gold peak, KL-regularised', ...peak(curves.tilt), colour: t.fg, symbol: 'diamond', size: 7 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'distance d = √KL from sampling the pool (√nats)', limits: [0, D_MAX] },
          y: { label: 'gain over the unoptimised pool' },
        },
      )
    },
    [curves, fade, t],
  )

  const meanAccuracy = study ? study.accuracy.reduce((a, b) => a + b, 0) / study.accuracy.length : 0
  const readouts =
    study && curves
      ? [
          {
            label: 'gold peak, best-of-n',
            value: `${formatNumber(curves.bon.gold[curves.bon.peak])} at d = ${formatNumber(curves.bon.d[curves.bon.peak])}`,
          },
          { label: 'gold at n = 1024', value: formatNumber(curves.bon.gold[curves.bon.gold.length - 1]) },
          {
            label: 'gold peak, KL-regularised',
            value: `${formatNumber(curves.tilt.gold[curves.tilt.peak])} at d = ${formatNumber(curves.tilt.d[curves.tilt.peak])}`,
          },
          {
            label: `gold at d = ${formatNumber(distance)}, best-of-n`,
            value: formatNumber(at(curves.bon.d, curves.bon.gold, distance)),
          },
          {
            label: `gold at d = ${formatNumber(distance)}, KL-regularised`,
            value: formatNumber(at(curves.tilt.d, curves.tilt.gold, distance)),
          },
          { label: 'held-out pair accuracy, mean of members', value: formatNumber(meanAccuracy) },
          { label: 'held-out pair accuracy, gold reward', value: formatNumber(study.ceiling) },
        ]
      : [{ label: 'fitting', value: `${Math.round(job.progress * 100)}%` }]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Over-optimisation against one reward model and against an ensemble"
      caption="The setting of the reward-models figure: responses are points x = (x₁, x₂) from a standard normal, a gold reward g(x) = x₁ + x₂ − 0.4 x₁x₂ − 0.25 (x₁² + x₂²) plays the human, and it labels N random pairs per reward model under the Bradley–Terry model at temperature T. Each of the M proxy reward models is fitted to its own N comparisons. Their scores of 4,096 pool responses are combined into one score, and two optimisers raise it: best-of-n for n from 1 to 1,024 (solid) and the KL-regularised optimum, which reweights the pool by exp(score / β) for a range of β (dashed). Both are exact distributions over the pool. The curves show the expected optimised score (orange) and gold reward (blue), each minus its value without optimisation, against d, the square root of the KL divergence from uniform sampling of the pool. Diamonds mark the gold peaks. Drag the vertical line to read the gold gains at one distance. At the defaults (quadratic proxies, N = 100), one reward model's gold gain peaks near 1.46 at d ≈ 1.4 and falls to about 1.0 at n = 1,024, while the score keeps rising. Switch to the ensemble minimum and the gold gain rises to about 1.6 and stays there. With linear proxies every member makes the same error, the members' scores nearly coincide, and no combination changes the curves: an ensemble removes the errors on which its members disagree, not the ones they share. With 10,000 comparisons per member, a single quadratic proxy no longer over-optimises. At equal d the KL-regularised optimum raises the score more than best-of-n does, and with an erroneous proxy its gold peak is lower."
      controls={
        <>
          <Select label="proxy reward model" value={proxy} options={PROXIES} onChange={(v) => set({ proxy: v })} />
          <NumberField
            label="comparisons per model N"
            value={comparisons}
            onChange={(v) => set({ comparisons: v })}
            min={20}
            max={20000}
            integer
            log
            ladder={[100, 300, 1000, 10000]}
            slider={false}
          />
          <NumberField
            label="label noise T"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.1}
            max={5}
            ladder={[0.5, 1, 2, 3]}
            slider={false}
          />
          <NumberField
            label="reward models M"
            value={members}
            onChange={(v) => set({ members: v })}
            min={1}
            max={8}
            integer
            ladder={[1, 3, 5, 8]}
            slider={false}
          />
          <Select label="optimised score" value={combine} options={COMBINES} onChange={(v) => set({ combine: v })} />
          <NumberField
            label="λ"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={5}
            ladder={[0.5, 1, 2]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={readouts}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={distance}
            onChange={(d) => set({ distance: Math.min(D_MAX, Math.max(0, Number(d.toFixed(2)))) })}
            min={0}
            max={D_MAX}
            label={`d = ${formatNumber(distance)}`}
          />
        }
      />
    </FigureFrame>
  )
}
