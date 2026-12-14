import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { StudiesInput, Target, Totals } from '../../_shared/knn-bias-variance.stage'

const SIZES = [20, 40, 80, 160, 320, 640]
const REPEATS = 20
const NOISE = 0.5
const NONE: Totals[] = []
const TARGETS: { value: Target; label: string }[] = [
  { value: 'sine', label: 'smooth: $\\sin(\\pi x)$' },
  { value: 'step', label: 'jump: a step at 0' },
]
const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const neighbours = (m: number, exponent: number) => Math.max(1, Math.min(m, Math.round(m ** exponent)))
// A log axis cannot show zeros; a zero term is left out of its curve.
const positive = (v: number) => (v > 0 ? v : NaN)

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * k-nearest-neighbour regression with k growing like m^a: the squared bias, the variance and their sum (the excess
 * risk) against m on log–log axes. Small a leaves the variance stuck, large a leaves the bias stuck; a near 2/3
 * balances them and the excess risk falls like m^(−2/3), the minimax rate for Lipschitz functions of one variable.
 */
export function KnnRates() {
  const t = useTokens()
  const { values, set } = useParams({ target: 'sine' as Target, exponent: 0.65 })
  const { target, exponent } = values
  // Every m's study runs in the stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, Totals[]>({
        name: 'resampling',
        module: 'learning-theory/_shared/knn-bias-variance',
        fn: 'knnStudies',
        input: (): StudiesInput => ({
          path: `nonparametric-rates/${target}`,
          target,
          noise: NOISE,
          repeats: REPEATS,
          studies: SIZES.map((n) => ({ n, k: neighbours(n, exponent) })),
        }),
      }),
    ],
    [target, exponent],
  )
  const job = useJob<Totals[]>({ stages, inputs: [target, exponent] })
  const totals = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'
  const ready = totals.length === SIZES.length
  const { bias2, variance, excess } = useMemo(
    () => ({
      bias2: ready ? totals.map((r) => positive(r.bias2)) : [],
      variance: ready ? totals.map((r) => positive(r.variance)) : [],
      excess: ready ? totals.map((r) => positive(r.bias2 + r.variance)) : [],
    }),
    [totals, ready],
  )
  const first = excess[0]
  const last = excess[SIZES.length - 1]
  const slope =
    ready && first > 0 && last > 0 ? Math.log(last / first) / Math.log(SIZES[SIZES.length - 1] / SIZES[0]) : NaN

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const a = excess[0]
      // A guide of slope −2/3 through the first measured point.
      const guide = [a, a * (SIZES[SIZES.length - 1] / SIZES[0]) ** (-2 / 3)]
      return cartesian(
        ready
          ? [
              lines([
                {
                  name: 'slope $-2/3$',
                  x: [SIZES[0], SIZES[SIZES.length - 1]],
                  y: guide,
                  colour: t.muted,
                  width: 1,
                  opacity: 0.7,
                  dash: 'dashed',
                },
                { name: 'squared bias', x: SIZES, y: bias2, colour: t.tab0, width: 2, opacity },
                { name: 'variance', x: SIZES, y: variance, colour: t.tab1, width: 2, opacity },
                { name: 'excess risk', x: SIZES, y: excess, colour: t.fg, width: 2, markers: true, opacity },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'training points $m$', limits: [10, 1000], scale: 'log', format: (v) => String(Math.round(v)) },
          y: { label: 'squared error above the noise', limits: [1e-4, 1], scale: 'log' },
        },
      )
    },
    [bias2, variance, excess, ready, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Balancing bias and variance sets the rate"
      purpose="A local average over k neighbours has variance about σ²/k and a bias that grows with the neighbourhood k/m. Growing k as a power of m trades one against the other; the best power gives the minimax rate."
      controls={
        <>
          <Select label="regression function" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <NumberField
            label="$k = m^a$, exponent $a$"
            value={exponent}
            onChange={(v) => set({ exponent: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$k$ at $m$ = 20 and 640', value: `${neighbours(20, exponent)}, ${neighbours(640, exponent)}` },
        { label: 'excess risk at $m$ = 640', value: fmt(last) },
        { label: 'measured slope', value: fmt(slope) },
      ]}
      caption="$k$-nearest-neighbour regression of $y = f(x) + 0.5\varepsilon$ with $x$ uniform on $[-1, 1]$, averaged over 20 training sets at each $m$. The ink curve is the excess risk, the expected squared error above the noise variance $\sigma^2 = 0.25$, which is the squared bias (blue) plus the variance (orange). The grey dashed line has slope $-2/3$, drawn through the first point. With $a = 0$ (fixed $k$) the variance stalls near $\sigma^2/k$; with $a = 1$ ($k$ a fixed fraction of $m$) the bias stalls. Near $a = 2/3$ both fall and the sine's excess risk has slope close to $-2/3$. The step function is not Lipschitz: its bias is concentrated near the jump, the best exponent is near $\tfrac{1}{2}$, and the slope is near $-\tfrac{1}{2}$. Computed in the background; the curves appear when the run finishes."
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
