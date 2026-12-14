import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { THIN, zeroRange } from '../../_shared/figure-helpers'

const N = 2000
const STREAMS = 200
const Y = 1.2
/** Most streams that can be drawn; their running means are recorded while the miss rates are simulated. */
const MAX_DRAWN = 50
/** Drawn points of each running mean: every observation up to 20, then every fifth. */
const DRAWN_IDX = Array.from({ length: N }, (_, i) => i).filter((i) => i < 20 || (i + 1) % 5 === 0)
type Alpha = '0.01' | '0.05' | '0.1'
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]

/** Half-width of the normal-mixture confidence sequence for a mean of N(θ, 1) data after n observations. */
function csHalfWidth(n: number, rho: number, alpha: number): number {
  const r2 = rho * rho
  return Math.sqrt(((1 + n * r2) / (n * n * r2)) * (2 * Math.log(1 / alpha) + Math.log(1 + n * r2)))
}

/**
 * Streams of N(0, 1) observations. After each observation, the pointwise 1 − α interval x̄ ± z/√n and the normal-mixture
 * confidence sequence x̄ ± w(n) are formed. The right chart counts, over 200 streams, how many intervals have excluded
 * the true mean at least once so far.
 */
export function ConfidenceSequence() {
  const t = useTokens()
  const { values, set } = useParams({ rho: 0.5, alpha: '0.05' as Alpha, drawn: 10, seed: 1 })
  const { rho, alpha, drawn, seed } = values

  const r = useMemo(() => {
    const a = Number(alpha)
    const z = item(ndtri(1 - a / 2))
    const ns = Array.from({ length: N }, (_, i) => i + 1)
    const ci = ns.map((n) => z / Math.sqrt(n))
    const cs = ns.map((n) => csHalfWidth(n, rho, a))
    const g = new Generator(keyFromPath(0, seed * 104729))
    const firstMissCi = new Array<number>(N).fill(0)
    const firstMissCs = new Array<number>(N).fill(0)
    // The first MAX_DRAWN of the 200 streams are recorded for drawing, so the paths slider never reruns the simulation.
    const shown: number[][] = []
    for (let s = 0; s < STREAMS; s++) {
      let sum = 0
      let missedCi = false
      let missedCs = false
      const record = s < MAX_DRAWN
      const means: number[] = []
      for (let i = 0; i < N; i++) {
        sum += item(g.normal([]))
        const m = sum / (i + 1)
        if (record) means.push(m)
        if (!missedCi && Math.abs(m) >= ci[i]) {
          missedCi = true
          firstMissCi[i]++
        }
        if (!missedCs && Math.abs(m) >= cs[i]) {
          missedCs = true
          firstMissCs[i]++
        }
      }
      if (record) shown.push(DRAWN_IDX.map((i) => means[i]))
    }
    const cumulative = (first: number[]) => {
      let c = 0
      return first.map((f) => (c += f) / STREAMS)
    }
    const edge = (w: number[], sign: number) => w.map((v) => sign * Math.min(v, Y * 2))
    const missCi = cumulative(firstMissCi)
    const missCs = cumulative(firstMissCs)
    return {
      a,
      ns,
      shown,
      ciBand: [...edge(ci, 1), NaN, ...edge(ci, -1)],
      csBand: [...edge(cs, 1), NaN, ...edge(cs, -1)],
      missCi,
      missCs,
      finalCi: missCi[N - 1],
      finalCs: missCs[N - 1],
      ratio: cs[N - 1] / ci[N - 1],
    }
  }, [rho, alpha, seed])

  const buildPaths = useCallback(
    (fig: Figure) => {
      const many = drawn > 1
      // Every drawn running mean in one curve, separated by NaN breaks, so the legend lists them once.
      const x = DRAWN_IDX.map((i) => i + 1)
      const paths = r.shown.slice(0, drawn)
      const xs = paths.flatMap(() => [...x, NaN])
      const ys = paths.flatMap((y) => [...y, NaN])
      const twice = [...r.ns, NaN, ...r.ns]
      return cartesian(
        [
          lines([
            {
              name: many ? 'running means' : 'running mean',
              x: xs,
              y: ys,
              colour: t.tab0,
              ...(many ? THIN : { width: 2 }),
            },
            { name: 'pointwise interval', x: twice, y: r.ciBand, colour: t.tab1, dash: 'dashed', width: 2 },
            { name: 'confidence sequence', x: twice, y: r.csBand, colour: t.tab2, width: 2 },
            { name: 'true mean', x: [1, N], y: [0, 0], colour: t.fg, dash: 'dashed', width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'observations $n$', limits: [1, N] }, y: { label: 'mean', limits: [-Y, Y] } },
      )
    },
    [r, drawn, t],
  )

  const missY = useHeldRange(zeroRange([...r.missCi, ...r.missCs, r.a]))
  const buildMiss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'pointwise interval', x: r.ns, y: r.missCi, colour: t.tab1, width: 2 },
            { name: 'confidence sequence', x: r.ns, y: r.missCs, colour: t.tab2, width: 2 },
            { name: '$\\alpha$', x: [1, N], y: [r.a, r.a], colour: t.fg, dash: 'dashed', width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'observations $n$', limits: [1, N] },
          y: { label: '$P$(interval has missed by $n$)', limits: missY },
        },
      ),
    [r, missY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pointwise intervals against a confidence sequence"
      caption="Left: running means of streams of standard normal observations with true mean 0, one thin blue line per stream; the paths slider sets how many of the 200 simulated streams are drawn. After each observation, the pointwise interval $\bar{x} \pm z_{1-\alpha/2}/\sqrt{n}$ (dashed) has coverage $1 - \alpha$ at that $n$; the confidence sequence is wider, and covers the true mean at every $n$ simultaneously with probability at least $1 - \alpha$. Right: over 200 streams, the share whose interval has excluded the true mean at least once by observation $n$. For pointwise intervals it keeps rising, as with peeking; for the confidence sequence it stays below $\alpha$. The mixing scale $\rho$ sets the sample size at which the sequence is tightest."
      controls={
        <>
          <NumberField
            label="mixing scale $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0.05}
            max={2}
            step={0.05}
          />
          <Choice label="$\alpha$" value={alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
          <NumberField
            label="paths"
            value={drawn}
            onChange={(v) => set({ drawn: v })}
            min={1}
            max={MAX_DRAWN}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: `pointwise: ever missed by $n = ${N}$`, value: formatNumber(r.finalCi) },
        { label: 'sequence: ever missed', value: formatNumber(r.finalCs) },
        { label: `width ratio at $n = ${N}$`, value: formatNumber(r.ratio) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 320} build={buildPaths} />
        <ResponsiveChart aspect={360 / 320} build={buildMiss} />
      </div>
    </FigureFrame>
  )
}
