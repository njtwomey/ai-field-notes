import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { kernelMatrix, medianHeuristic, mmd2, twoDimensionalPair } from '../_shared/twoSample'

const BOX = 4
const RESAMPLES = 400
const BINS = 30
const STEP = 0.05
const clamp = (v: number) => Math.min(BOX - 0.5, Math.max(-BOX + 0.5, v))
const snap = (v: number) => Number((Math.round(clamp(v) / STEP) * STEP).toFixed(2))

/** The value once it has stopped changing for `ms` milliseconds, so heavy work follows a slider when it is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * The kernel two-sample test built one permutation at a time: each step shuffles the pooled sample's labels, splits it
 * into groups of the original sizes, and adds that split's MMD² to the null histogram. The p-value is the share of
 * splits at least as extreme as the observed one, with the +1 correction that the engine's `permutationTest` uses.
 */
export function PermutationBuild() {
  const tokens = useTokens()
  const { values, set } = useParams({
    mx: 0.4,
    my: 0,
    rho: 0,
    median: true as boolean,
    logSigma: 0,
    n: 60,
    seed: 1,
  })

  const data = useMemo(
    () => twoDimensionalPair(values.seed, values.n, values.n, [values.mx, values.my], values.rho),
    [values.seed, values.n, values.mx, values.my, values.rho],
  )

  // The shuffles are the slow part: recompute when a slider is released.
  const latest = useMemo(
    () => ({ data, median: values.median, logSigma: values.logSigma, seed: values.seed }),
    [data, values.median, values.logSigma, values.seed],
  )
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => {
    const { data: d, median, logSigma, seed } = settled
    const pooled = [...d.x, ...d.y]
    const N = pooled.length
    const n = d.x.length
    const sigma = median ? medianHeuristic(pooled) : 10 ** logSigma
    const K = kernelMatrix(pooled, sigma)
    const observed = mmd2(
      K,
      N,
      Array.from({ length: n }, (_, i) => i),
      Array.from({ length: N - n }, (_, i) => n + i),
    )
    // Each permutation's first n indices form the relabelled first sample.
    const orders = Array.from({ length: RESAMPLES }, (_, i) =>
      Int32Array.from(toFlat(new Generator(keyFromPath(0, seed, 'permutation', i)).permutation(N))),
    )
    const nulls = orders.map((o) => mmd2(K, N, o.subarray(0, n), o.subarray(n)))
    // One bin range for every step, and the final histogram's tallest bin as the height, so the bars grow into a
    // fixed chart as shuffles accumulate.
    const lo = Math.min(...nulls, observed)
    const hi = Math.max(...nulls, observed)
    const pad = 0.05 * (hi - lo)
    const binRange: [number, number] = [lo - pad, hi + pad]
    const top = 1.1 * Math.max(...toFlat(binCounts(nulls, { bins: BINS, range: binRange }).counts))
    return { pooled, n, sigma, observed, orders, nulls, binRange, top }
  }, [settled])

  // The walk-through restarts at step 0 whenever the run changes.
  const playback = usePlayback(RESAMPLES + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [r, pause, seek])
  const k = playback.frame

  // Step 0 shows the observed labels; step k ≥ 1 shows the k-th relabelling and the first k null values.
  const firstGroup = useMemo(() => {
    const inFirst = new Uint8Array(r.pooled.length)
    if (k === 0) inFirst.fill(1, 0, r.n)
    else for (const i of r.orders[k - 1].subarray(0, r.n)) inFirst[i] = 1
    return inFirst
  }, [r, k])
  const seen = useMemo(() => r.nulls.slice(0, k), [r, k])
  const extreme = seen.filter((v) => v >= r.observed).length
  const pValue = (1 + extreme) / (1 + k)

  const buildPoints = useCallback(
    (fig: Figure) => {
      const pts = (keep: 0 | 1) => r.pooled.filter((_, i) => firstGroup[i] === keep)
      const first = pts(1)
      const second = pts(0)
      return cartesian(
        [
          points([
            {
              name: 'labelled first sample',
              x: first.map((p) => p[0]),
              y: first.map((p) => p[1]),
              colour: tokens.tab0,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'labelled second sample',
              x: second.map((p) => p[0]),
              y: second.map((p) => p[1]),
              colour: tokens.tab1,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [r, firstGroup, stale, tokens],
  )
  const buildNull = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(seen.length > 1
            ? [
                histogram(seen, {
                  bins: BINS,
                  range: r.binRange,
                  name: 'MMD² of the shuffles',
                  colour: tokens.tab2,
                  opacity: stale ? 0.3 : 0.75,
                }),
              ]
            : []),
          lines([{ name: 'observed MMD²', x: [r.observed, r.observed], y: [0, r.top], colour: tokens.fg, width: 2 }]),
        ],
        {
          figure: fig,
          x: { label: 'MMD²', limits: r.binRange },
          y: { label: 'shuffles', limits: [0, r.top] },
        },
      ),
    [r, seen, stale, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Building the permutation null"
      caption="Left: the pooled points, labelled as the first or second sample. At step 0 the labels are the real ones; each later step shuffles them, as the null hypothesis allows when both samples come from one distribution. Right: the MMD² of every shuffle so far, against the observed MMD² (black line). Play to watch the null fill in and the p-value settle. Drag the marker to move Q's mean: near P's mean the observed value sits inside the null, far from it the observed value sits beyond every shuffle."
      controls={
        <>
          <NumberField
            label="correlation of Q, ρ"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <Toggle
            label="kernel width by the median heuristic"
            value={values.median}
            onChange={(v) => set({ median: v })}
          />
          <NumberField
            label="log₁₀ kernel width σ"
            value={values.logSigma}
            onChange={(v) => set({ logSigma: v })}
            min={-1}
            max={1}
            step={0.02}
          />
          <NumberField
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={150}
            step={1}
            integer
            ladder={[20, 60, 150]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `permutation ${f} of ${RESAMPLES}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'permutations', value: k },
        { label: 'observed MMD²', value: formatNumber(r.observed) },
        { label: "this shuffle's MMD²", value: k ? formatNumber(r.nulls[k - 1]) : '—' },
        { label: 'shuffles at least as large', value: `${extreme} of ${k}` },
        { label: 'p-value (1 + b)/(1 + k)', value: formatNumber(pValue) },
        { label: 'σ', value: formatNumber(r.sigma) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPoints}
          overlay={
            <DraggablePoints
              points={[[values.mx, values.my]]}
              constrain={inBox([-BOX + 0.5, BOX - 0.5], [-BOX + 0.5, BOX - 0.5])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mx: snap(p[0]), my: snap(p[1]) })
              }}
              colour={tokens.fg}
              labels={['mean of Q']}
            />
          }
        />
        <ResponsiveChart square build={buildNull} />
      </div>
    </FigureFrame>
  )
}
