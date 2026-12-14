import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/hooks'
import {
  bestOfNKl,
  bestOfNPoint,
  gold,
  GOLD_OPTIMUM,
  HELD_OUT,
  MAX_N,
  meanResponse,
  NS,
  POOL,
  sortedPool,
  SPAN,
  type OveroptimisationStudy,
} from '../_shared/reward-model'
import type { OveroptimisationInput } from '../_shared/reward-model.stage'

/** Pool responses drawn in the feature-space panel (all of them are used in the computation). */
const SHOWN = 1500
const PANEL = 300

type Proxy = 'linear' | 'quadratic'
const PROXIES: { value: Proxy; label: string }[] = [
  { value: 'linear', label: 'linear in $x_1, x_2$ (misspecified)' },
  { value: 'quadratic', label: 'quadratic in $x_1, x_2$ (can match gold)' },
]

const distance = (n: number) => Math.sqrt(bestOfNKl(n))

/** The n whose distance √KL is nearest d. */
function nearestN(d: number) {
  let lo = 1
  let hi = MAX_N
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (distance(mid) < d) lo = mid
    else hi = mid
  }
  return Math.abs(distance(lo) - d) <= Math.abs(distance(hi) - d) ? lo : hi
}

export function Overoptimisation() {
  const t = useTokens()
  const { values: state, set } = useParams({
    proxy: 'linear' as Proxy,
    comparisons: 1000,
    temperature: 1,
    n: 16,
    seed: 7,
  })
  const { proxy, comparisons, temperature, n, seed } = state

  // The proxy fit and the best-of-n study run in the stage worker; the last study stays drawn (faded) meanwhile.
  const stages = useMemo(
    () => [
      contentStage<undefined, OveroptimisationStudy>({
        name: 'fitting',
        module: 'fine-tuning-and-alignment/_shared/reward-model',
        fn: 'overoptimisation',
        input: (): OveroptimisationInput => ({ proxy, comparisons, temperature, seed }),
      }),
    ],
    [proxy, comparisons, temperature, seed],
  )
  const job = useJob<OveroptimisationStudy>({ stages, inputs: [proxy, comparisons, temperature, seed] })
  const f = useLastResult(job.result)
  const fade = job.phase === 'running' ? 0.4 : 1

  const sorted = useMemo(() => (f ? sortedPool(f.proxyScore, f.goldScore) : null), [f])
  // The chosen n: its point on the curve and best-of-n's mean response, exactly.
  const at = useMemo(() => {
    if (!f || !sorted) return null
    const p = bestOfNPoint(sorted, n)
    return {
      d: Math.sqrt(p.kl),
      kl: p.kl,
      proxy: p.proxy - f.base.proxy,
      gold: p.gold - f.base.gold,
      x: meanResponse(f.pool, sorted.order, p.weights),
    }
  }, [f, sorted, n])

  const goldField = useMemo(() => (f ? f.grid.map((b) => f.grid.map((a) => gold([a, b]))) : null), [f])
  const surface = useMemo(
    () =>
      f && goldField
        ? heatmap(goldField, {
            x: f.grid,
            y: f.grid,
            ramp: palette.sequential,
            range: [-4, 1.2],
            opacity: 0.55,
            label: 'gold reward',
          })
        : null,
    [f, goldField],
  )

  const buildSpace = useCallback(
    (fig: Figure) =>
      cartesian(
        f && at && surface
          ? [
              surface,
              points([
                {
                  name: 'pool',
                  x: f.pool.slice(0, SHOWN).map((p) => p[0]),
                  y: f.pool.slice(0, SHOWN).map((p) => p[1]),
                  colour: t.muted,
                  size: 3,
                  opacity: 0.6,
                },
              ]),
              contours(f.proxyField, {
                x: f.grid,
                y: f.grid,
                levels: f.levels,
                colour: t.tab1,
                labels: false,
                opacity: fade,
              }),
              lines([
                {
                  name: 'best-of-n mean response',
                  x: f.path.map((p) => p[0]),
                  y: f.path.map((p) => p[1]),
                  colour: t.fg,
                  width: 1.5,
                  opacity: fade,
                },
              ]),
              points([
                { name: 'gold maximum', x: [GOLD_OPTIMUM], y: [GOLD_OPTIMUM], colour: t.fg, symbol: 'cross', size: 12 },
                { name: `mean response, $n$ = ${n}`, x: [at.x[0]], y: [at.x[1]], colour: t.fg, size: 9 },
              ]),
            ]
          : [],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'feature $x_1$', limits: [-SPAN, SPAN] },
          y: { label: 'feature $x_2$', limits: [-SPAN, SPAN] },
        },
      ),
    [f, at, surface, n, fade, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        f
          ? [
              lines([
                { name: 'proxy ($\\times T$)', x: f.d, y: f.proxyGain, colour: t.tab1, width: 2, opacity: fade },
                { name: 'gold', x: f.d, y: f.goldGain, colour: t.tab0, width: 2, opacity: fade },
              ]),
              points([{ name: 'gold peak', x: [f.d[f.peak]], y: [f.goldGain[f.peak]], colour: t.fg, size: 8 }]),
            ]
          : [],
        {
          figure: fig,
          x: {
            label: 'distance $d = \\sqrt{\\mathrm{KL}}$ bound ($\\sqrt{\\text{nats}}$)',
            limits: [0, distance(MAX_N)],
          },
          y: { label: 'reward gain over n = 1' },
        },
      ),
    [f, fade, t],
  )

  const peakN = f ? NS[f.peak] : 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reward overoptimisation"
      caption={`Responses are points $x = (x_1, x_2)$ drawn from a standard normal. The gold reward $g(x) = x_1 + x_2 - 0.4 x_1 x_2 - 0.25 (x_1^2 + x_2^2)$ (left, shaded; darker is higher) plays the human and is largest at $x_1 = x_2 \\approx 1.11$ (the ink cross). It labels $N$ random pairs under the Bradley–Terry model at temperature $T$, and a proxy reward model is fitted to them by Bradley–Terry logistic regression. Best-of-$n$ draws $n$ of ${POOL} pool responses (grey dots, ${SHOWN} shown) and keeps the one the proxy scores highest. Left: the proxy's level lines (orange) at the pool's 50th, 90th, 99th and 99.9th percentiles, and best-of-$n$'s mean response as $n$ grows (ink path; the dot is the chosen $n$). Right: the exact expected proxy and gold rewards of best-of-$n$, each minus its value at $n = 1$, against $d = \\sqrt{\\log n - (n - 1)/n}$, the square root of the KL bound. The proxy is multiplied by $T$, because Bradley–Terry estimates $g / T$. Drag the vertical line on the right to set $n$. With the linear proxy, best-of-$n$ moves along the proxy's gradient and past the gold peak: the proxy keeps rising, while gold peaks near $n = 13$ and falls by about 1 by $n = 1024$, whatever $N$ and $T$. The linear proxy's held-out pair accuracy, on ${HELD_OUT} fresh noisy pairs, is within about 0.01 of the gold reward's own accuracy on them, which is the ceiling the label noise sets, so held-out accuracy does not reveal the misspecification. The quadratic proxy can represent $g$. With 10,000 comparisons gold rises to its maximum and stays there; with 100 comparisons, or with noisy labels ($T = 3$), it often peaks and falls again, by less than with the linear proxy.`}
      controls={
        <>
          <Select label="proxy reward model" value={proxy} options={PROXIES} onChange={(v) => set({ proxy: v })} />
          <NumberField
            label="comparisons $N$"
            value={comparisons}
            onChange={(v) => set({ comparisons: v })}
            min={20}
            max={20000}
            integer
            log
            ladder={[100, 300, 1000, 3000, 10000]}
          />
          <NumberField
            label="label noise $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.1}
            max={5}
            ladder={[0.25, 0.5, 1, 2, 3]}
          />
          <NumberField
            label="best of $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={MAX_N}
            integer
            log
            ladder={[1, 4, 16, 64, 256, 1024]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={
        f && at
          ? [
              { label: 'n at the gold peak', value: String(peakN) },
              { label: 'gold gain at the peak', value: formatNumber(f.goldGain[f.peak]) },
              { label: `KL bound at n = ${n} (nats)`, value: formatNumber(at.kl) },
              { label: `proxy gain at n = ${n}`, value: formatNumber(at.proxy) },
              { label: `gold gain at n = ${n}`, value: formatNumber(at.gold) },
              { label: 'held-out pair accuracy, proxy', value: formatNumber(f.accuracy) },
              { label: 'held-out pair accuracy, gold reward', value: formatNumber(f.ceiling) },
            ]
          : [{ label: 'fitting', value: `${Math.round(job.progress * 100)}%` }]
      }
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / PANEL} narrowAspect={1.1} build={buildSpace} />
        <ResponsiveChart
          aspect={360 / PANEL}
          narrowAspect={1.2}
          build={buildCurve}
          overlay={
            at ? (
              <DraggableLine
                colour={t.tab2}
                axis="x"
                value={at.d}
                onChange={(d) => set({ n: nearestN(d) })}
                min={0}
                max={distance(MAX_N)}
                label={`$n$ = ${n}`}
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}
