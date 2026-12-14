import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { stump } from 'omai-engine/timeseries'

const N = 480

type Scenario = 'motif' | 'discord'
const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'motif', label: 'pattern planted twice' },
  { value: 'discord', label: 'heartbeat with one abnormal beat' },
]
const TIMES = Array.from({ length: N }, (_, i) => i)

const fitted = (values: Iterable<number>): Range => niceRange(padRange(extentOf([...values]) ?? [-1, 1], 0.04))

/** Windows of length m starting at each start, as one curve broken by NaN (one legend entry). */
const windows = (x: readonly number[], starts: readonly number[], m: number) => ({
  x: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => s + j)]),
  y: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => x[s + j])]),
})

/**
 * Two synthetic series. `motif`: mild noise with one distinctive pattern planted twice, so the matrix profile's minimum
 * finds the pair. `discord`: a repeating heartbeat-like signal with one abnormal beat, so every normal beat has a close
 * neighbour and the abnormal one stands out as the maximum. Each scenario isolates one idea: in plain noise every
 * stretch is unusual, and in a repeating signal every stretch is a motif.
 */
function series(scenario: Scenario, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  if (scenario === 'motif') {
    const x: number[] = []
    let level = 0
    for (let t = 0; t < N; t++) {
      level += 0.02 * item(g.normal([]))
      x.push(level + 0.4 * item(g.normal([])))
    }
    const shape = Array.from({ length: 40 }, (_, k) => {
      const u = k / 40
      return 2.5 * Math.exp(-(((u - 0.3) / 0.1) ** 2)) - 1.8 * Math.exp(-(((u - 0.7) / 0.06) ** 2))
    })
    const planted = [70, 300]
    for (const a of planted) shape.forEach((v, k) => (x[a + k] += v))
    return { x, planted }
  }
  const beat = (length: number, abnormal: boolean) =>
    Array.from({ length }, (_, k) => {
      const u = k / (length - 1)
      const p = 0.15 * Math.exp(-(((u - 0.2) / 0.05) ** 2))
      return abnormal
        ? p + 0.6 * Math.exp(-(((u - 0.4) / 0.06) ** 2)) - 0.3 * Math.exp(-(((u - 0.55) / 0.06) ** 2))
        : p +
            Math.exp(-(((u - 0.35) / 0.015) ** 2)) -
            0.25 * Math.exp(-(((u - 0.39) / 0.02) ** 2)) +
            0.3 * Math.exp(-(((u - 0.65) / 0.07) ** 2))
    })
  const x: number[] = []
  let abnormalAt = 0
  for (let i = 0; x.length < N; i++) {
    const length = 40 + Math.floor(item(g.uniform([])) * 7) - 3
    if (i === 6) abnormalAt = x.length
    x.push(...beat(length, i === 6))
  }
  return { x: x.slice(0, N).map((v) => v + 0.03 * item(g.normal([]))), planted: [abnormalAt] }
}

/**
 * The matrix profile by omai's STUMP: for each length-m subsequence, the z-normalised distance d = √(2m(1 − ρ)) to its
 * nearest neighbour, ρ the Pearson correlation of the two subsequences. Neighbours closer than ⌈m/4⌉ overlap too much
 * to count as a match (trivial matches) and are excluded.
 */
function matrixProfile(x: number[], m: number) {
  const mp = stump(Float64Array.from(x), m)
  return { profile: Array.from(mp.P), index: Array.from(mp.I) }
}

export function MatrixProfileExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({ scenario: 'motif' as Scenario, m: 40, seed: 3 })

  const r = useMemo(() => {
    const s = series(state.scenario, state.seed)
    const { profile, index } = matrixProfile(s.x, state.m)
    let motif = 0
    let discord = 0
    profile.forEach((v, i) => {
      if (v < profile[motif]) motif = i
      if (v > profile[discord]) discord = i
    })
    return { ...s, profile, index, motif, pair: index[motif], discord }
  }, [state.scenario, state.m, state.seed])

  const yRange = useHeldRange(fitted(r.x))
  const pRange = useHeldRange(fitted(r.profile))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: TIMES, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'motif pair', ...windows(r.x, [r.motif, r.pair], state.m), colour: tk.tab1, width: 2 },
            { name: 'discord', ...windows(r.x, [r.discord], state.m), colour: tk.tab2, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: [0, N - 1] }, y: { label: '$x$', limits: yRange } },
      ),
    [r, state.m, tk, yRange],
  )
  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'matrix profile', x: r.profile.map((_, i) => i), y: r.profile, colour: tk.tab0, width: 2 }]),
          points([
            {
              name: 'motif (minimum)',
              x: [r.motif, r.pair],
              y: [r.profile[r.motif], r.profile[r.pair]],
              colour: tk.tab1,
              size: 9,
            },
            { name: 'discord (maximum)', x: [r.discord], y: [r.profile[r.discord]], colour: tk.tab2, size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'subsequence start $i$', limits: [0, N - 1] },
          y: { label: '$P[i]$', limits: pRange },
        },
      ),
    [r, tk, pRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Motifs and discords from one profile"
      caption="Top: a time series. Bottom: its matrix profile, the distance from each length-$m$ subsequence to its nearest non-overlapping neighbour after z-normalisation. With a pattern planted twice in noise, the two lowest points of the profile find the pair: the top motif. With a repeating heartbeat-like signal, every normal beat has a close neighbour, so the one abnormal beat is the highest point: the top discord. The window may land a few samples off the planted start when the pattern has quiet edges. Change $m$: too short and chance fragments match, far too long and the pattern is diluted."
      controls={
        <>
          <Select label="series" value={state.scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField
            label="subsequence length $m$"
            value={state.m}
            onChange={(v) => set({ m: v })}
            min={8}
            max={80}
            step={4}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={
        state.scenario === 'motif'
          ? [
              { label: 'motif pair found at', value: `${Math.min(r.motif, r.pair)}, ${Math.max(r.motif, r.pair)}` },
              { label: 'pattern planted at', value: r.planted.join(', ') },
              { label: 'motif distance', value: formatNumber(r.profile[r.motif]) },
            ]
          : [
              { label: 'discord found at', value: String(r.discord) },
              { label: 'abnormal beat starts at', value: String(r.planted[0]) },
              { label: 'discord distance', value: formatNumber(r.profile[r.discord]) },
            ]
      }
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildSeries} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}
