import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { item, softmax as softmaxOf, toFlat } from 'omai-engine/tensor'
import { slotColour } from '../../../_shared/charts'

const WORDS = ['valve', 'tube', 'circuit', 'transistor', 'chip', 'software', 'network', 'data'] as const
type Word = (typeof WORDS)[number]
const V = WORDS.length
const T = 12
const SLICES = Array.from({ length: T }, (_, t) => t + 1)
const WORD_OPTIONS = WORDS.map((w) => ({ value: w, label: w }))

const softmax = (b: number[]): number[] => toFlat(softmaxOf(b))

/** Natural parameters of one "computing" topic over 12 slices: smooth trends plus a small seeded random walk. */
function trueTopic(): number[][] {
  const r = new Generator(7)
  const walk = new Array<number>(V).fill(0)
  return SLICES.map((t) => {
    for (let w = 0; w < V; w++) walk[w] += 0.08 * item(r.normal([]))
    const trend = [
      1.6 - 0.3 * t,
      2 - 0.35 * t,
      1,
      0.2 + 1.8 * Math.exp(-((t - 4) ** 2) / 6),
      -0.5 + 2 / (1 + Math.exp(-(t - 7))),
      -1 + 0.25 * t,
      -1.5 + 0.3 * t,
      0.3,
    ]
    return trend.map((b, w) => b + walk[w])
  })
}

/** Word counts per slice: N tokens drawn from the slice's topic. */
function sampleCounts(p: number[][], n: number, seed: number): number[][] {
  const r = new Generator(keyFromPath(0, seed))
  return p.map((pt) => {
    const c = new Array<number>(V).fill(0)
    for (let i = 0; i < n; i++) {
      let u = item(r.uniform([]))
      let w = 0
      while (w < V - 1 && (u -= pt[w]) > 0) w++
      c[w]++
    }
    return c
  })
}

/**
 * Kalman filter and RTS smoother for one word's natural parameter: a random walk with drift variance s2, observed
 * through a pseudo-observation log((n + ½)/(N + V/2)) with variance 1/(n + ½), the delta-method variance of a log count.
 */
function smoothWord(obs: number[], obsVar: number[], s2: number): number[] {
  const m: number[] = []
  const P: number[] = []
  let mPrev = obs[0]
  let pPrev = 10
  for (let t = 0; t < obs.length; t++) {
    const pred = t === 0 ? pPrev : pPrev + s2
    const gain = pred / (pred + obsVar[t])
    const mt = mPrev + gain * (obs[t] - mPrev)
    const pt = (1 - gain) * pred
    m.push(mt)
    P.push(pt)
    mPrev = mt
    pPrev = pt
  }
  const out = [...m]
  for (let t = obs.length - 2; t >= 0; t--) {
    const j = P[t] / (P[t] + s2)
    out[t] = m[t] + j * (out[t + 1] - m[t])
  }
  return out
}

export function TopicDrift() {
  const { values: state, set } = useParams({ slice: 4, tokens: 60, drift: 0.3, word: 'transistor' as Word })
  const tk = useTokens()
  const wi = WORDS.indexOf(state.word)

  const truth = useMemo(() => trueTopic().map(softmax), [])
  const counts = useMemo(() => sampleCounts(truth, state.tokens, 3), [truth, state.tokens])
  const raw = useMemo(() => counts.map((c) => c.map((n) => n / state.tokens)), [counts, state.tokens])
  const smoothed = useMemo(() => {
    const perWord = WORDS.map((_, w) =>
      smoothWord(
        counts.map((c) => Math.log((c[w] + 0.5) / (state.tokens + V / 2))),
        counts.map((c) => 1 / (c[w] + 0.5)),
        state.drift * state.drift,
      ),
    )
    return SLICES.map((_, t) => softmax(perWord.map((b) => b[t])))
  }, [counts, state.tokens, state.drift])
  const pooled = useMemo(() => {
    const tot = WORDS.map((_, w) => counts.reduce((s, c) => s + c[w], 0))
    return tot.map((n) => n / (state.tokens * T))
  }, [counts, state.tokens])

  const mae = (est: (t: number, w: number) => number) => {
    let e = 0
    for (let t = 0; t < T; t++) for (let w = 0; w < V; w++) e += Math.abs(est(t, w) - truth[t][w])
    return e / (T * V)
  }
  const t0 = state.slice - 1
  const top = (p: number[]) =>
    p
      .map((v, w) => [v, w] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, 3)
      .map(([, w]) => WORDS[w])
      .join(', ')

  const allTop = useHeldRange([0, Math.max(...truth.flat())])
  const wordTop = useHeldRange([
    0,
    Math.max(...truth.map((p) => p[wi]), ...raw.map((p) => p[wi]), ...smoothed.map((p) => p[wi]), pooled[wi]),
  ])

  const buildAll = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            WORDS.map((w, i) => ({
              name: w,
              x: SLICES,
              y: truth.map((p) => p[i]),
              colour: slotColour(tk, i),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'time slice $t$', limits: [1, T] },
          y: { label: '$p(\\text{word} \\mid \\text{topic}, t)$', limits: [0, allTop[1] * 1.05] },
        },
      ),
    [truth, allTop, tk],
  )
  const buildWord = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'true', x: SLICES, y: truth.map((p) => p[wi]), colour: tk.fg, width: 2 }]),
          points([{ name: 'per-slice frequency', x: SLICES, y: raw.map((p) => p[wi]), colour: tk.tab0 }]),
          lines([
            {
              name: 'smoothed (DTM)',
              x: SLICES,
              y: smoothed.map((p) => p[wi]),
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
            {
              name: 'static (LDA)',
              x: SLICES,
              y: SLICES.map(() => pooled[wi]),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time slice $t$', limits: [1, T] },
          y: { label: `$p(\\text{${state.word}} \\mid \\text{topic}, t)$`, limits: [0, wordTop[1] * 1.05] },
        },
      ),
    [truth, raw, smoothed, pooled, wi, state.word, wordTop, tk],
  )
  const sliceLine = (
    <DraggableLine
      colour={tk.tab2}
      axis="x"
      value={state.slice}
      onChange={(slice) => set({ slice })}
      min={1}
      max={T}
      step={1}
      label="slice"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A topic drifting across time slices"
      controls={
        <>
          <NumberField
            label="time slice $t$"
            value={state.slice}
            onChange={(slice) => set({ slice })}
            min={1}
            max={T}
            step={1}
            integer
          />
          <NumberField
            label="tokens per slice $N$"
            value={state.tokens}
            onChange={(tokens) => set({ tokens })}
            min={10}
            max={600}
            step={10}
            integer
          />
          <NumberField
            label="drift standard deviation $\sigma$"
            value={state.drift}
            onChange={(drift) => set({ drift })}
            min={0.02}
            max={2}
            step={0.02}
          />
          <Select label="word" value={state.word} options={WORD_OPTIONS} onChange={(word) => set({ word })} />
        </>
      }
      caption="One topic over 12 time slices. Left: the true word probabilities, softmax of natural parameters that follow a random walk. Right, for one word: the true probability (ink), the per-slice frequency among $N$ tokens (blue points), the Kalman-smoothed estimate that the dynamic topic model's variational update computes (orange, dashed), and the single static topic that LDA would fit to the pooled corpus (grey). With few tokens per slice the raw frequencies are noisy and smoothing borrows strength from neighbouring slices. A very small drift variance flattens the topic towards the static fit; a very large one reproduces the raw frequencies. Drag the green slice line on either chart, or type the slice."
      readouts={[
        { label: `top words at t = ${state.slice} (true)`, value: top(truth[t0]) },
        { label: 'top words (smoothed)', value: top(smoothed[t0]) },
        { label: 'mean abs. error, raw', value: formatNumber(mae((t, w) => raw[t][w])) },
        { label: 'smoothed', value: formatNumber(mae((t, w) => smoothed[t][w])) },
        { label: 'static', value: formatNumber(mae((_, w) => pooled[w])) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildAll}
          overlay={sliceLine}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildWord}
          overlay={sliceLine}
        />
      </div>
    </FigureFrame>
  )
}
