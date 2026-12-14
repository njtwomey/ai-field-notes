import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mass } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { discords, scrumpAlgorithm, stump } from 'omai-engine/timeseries'
import { iterate } from 'omai-engine/trace'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i)

/**
 * The planted test series: a Gaussian random walk (step sd 0.3, from 0) with one shape, 1.5 periods of a sine of
 * amplitude 3 and length m, added at round(n/7) and round(2n/3), and a discord, six periods of a fast sine of amplitude
 * 2.5 over 30 samples, added at round(0.43n). A shape that runs past the end is cut short.
 */
function motifSeries(n: number, m: number): number[] {
  const steps = toFlat(new Generator(keyFromPath(0, 'content/matrix-profile/seed-1')).normal([n]))
  const y: number[] = []
  let v = 0
  for (let t = 0; t < n; t++) {
    if (t > 0) v += 0.3 * steps[t]
    y.push(v)
  }
  for (const at of [Math.round(n / 7), Math.round((2 * n) / 3)])
    for (let j = 0; j < m && at + j < n; j++) y[at + j] += 3 * Math.sin((3 * Math.PI * j) / (m - 1))
  const discord = Math.round(0.43 * n)
  for (let j = 0; j < 30 && discord + j < n; j++) y[discord + j] += 2.5 * Math.sin((12 * Math.PI * j) / 29)
  return y
}

/** The top motif pair of a (partial) profile: its smallest finite value, paired with that window's nearest neighbour. */
function topMotif(P: Float64Array, I: Int32Array) {
  let a = -1
  for (let i = 0; i < P.length; i++) if (Number.isFinite(P[i]) && I[i] >= 0 && (a < 0 || P[i] < P[a])) a = i
  return a < 0 ? undefined : { a: Math.min(a, I[a]), b: Math.max(a, I[a]), distance: P[a] }
}

export function MatrixProfileFigureExplorer() {
  const tk = useTokens()
  const [n, setN] = useState(600)
  const [mRaw, setMRaw] = useState(40)
  const [probe, setProbe] = useState(90)

  const m = Math.min(mRaw, Math.floor(n / 4))
  const y = useMemo(() => motifSeries(n, m), [n, m])
  const series = useMemo(() => Float64Array.from(y), [y])
  const t = useMemo(() => range(0, n), [n])

  // SCRIMP++: PreSCRIMP (sampling every ⌊m/4⌋-th row) at step 0, then 12 random diagonals per step until exact.
  const run = useMemo(() => {
    const alg = scrumpAlgorithm(series, m, { percentage: 1, batch: 12, s: Math.max(1, Math.floor(m / 4)) })
    return {
      steps: Array.from(iterate(alg, { key: keyFromPath(0, 'content/scrimp'), maxSteps: 100000 }), (x) => x.state),
    }
  }, [series, m])
  const playback = usePlayback(run.steps.length, { fps: 10 })

  const exact = useMemo(() => stump(series, m, { batch: n }), [series, m, n])

  const at = Math.min(playback.frame, run.steps.length - 1)
  const mp = run.steps[at].profile
  const profile = Array.from(mp.P, (v) => (Number.isFinite(v) ? v : Number.NaN))
  const exactProfile = Array.from(exact.P)
  const top = topMotif(mp.P, mp.I)
  const worst = discords(mp.P, m, 1)
  const odd = worst.indices.length > 0 ? { at: worst.indices[0], distance: worst.distances[0] } : undefined

  const p = Math.max(0, Math.min(n - m, Math.round(probe)))
  const dp = useMemo(() => Array.from(mass(series.slice(p, p + m), series)), [p, m, series])
  const best = dp.reduce((b, v, i) => (Math.abs(i - p) > Math.ceil(m / 4) && v < dp[b] ? i : b), p === 0 ? m : 0)

  const windowAt = useCallback(
    (start: number) => ({ x: t.slice(start, start + m), y: y.slice(start, start + m) }),
    [t, y, m],
  )
  const k = t.slice(0, n - m + 1)
  const top2 = Math.sqrt(4 * m)
  const vRange = useHeldRange(niceRange(padRange(extentOf(y) ?? [-1, 1], 0.04)), `${n}-${m}`)

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: t, y, colour: tk.muted, width: 1, opacity: 0.7 },
            ...(top
              ? [
                  { name: 'motif instance A', ...windowAt(top.a), colour: tk.tab0, width: 2.5 },
                  { name: 'motif instance B', ...windowAt(top.b), colour: tk.tab1, width: 2.5 },
                ]
              : []),
            ...(odd ? [{ name: 'discord', ...windowAt(odd.at), colour: tk.tab7, width: 2.5 }] : []),
            { name: 'probe window', ...windowAt(p), colour: tk.fg, width: 1.5, dash: 'dashed' as const },
          ]),
        ],
        { figure: fig, x: { label: 'time index', limits: [0, n] }, y: { label: 'amplitude', limits: vRange } },
      ),
    [t, y, top, odd, p, windowAt, n, tk, vRange],
  )
  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact (STOMP)', x: k, y: exactProfile, colour: tk.fg, width: 1, dash: 'dashed' },
            { name: 'SCRIMP++ so far', x: k, y: profile, colour: tk.tab2, width: 2 },
          ]),
          ...(top
            ? [
                points([
                  {
                    name: 'motif points',
                    x: [top.a, top.b],
                    y: [top.distance, top.distance],
                    colour: tk.tab0,
                    size: 8,
                  },
                ]),
              ]
            : []),
          ...(odd
            ? [points([{ name: 'discord point', x: [odd.at], y: [odd.distance], colour: tk.tab7, size: 8 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'time index', limits: [0, n] },
          y: { label: 'profile (NN dist)', limits: [0, top2] },
        },
      ),
    [k, exactProfile, profile, top, odd, n, top2, tk],
  )
  const buildDistance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'distance profile', x: k, y: dp, colour: tk.tab3, width: 2 },
            { x: [p, p], y: [0, top2], colour: tk.fg, width: 1, dash: 'dashed' },
          ]),
          points([
            { name: 'nearest match', x: [best], y: [dp[best]], colour: tk.fg, size: 8 },
            { x: [p], y: [top2], symbol: 'none', labels: ['query'], labelPosition: 'right', labelColour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time index', limits: [0, n] },
          y: { label: `distance to [${p}, ${p + m})`, limits: [0, top2] },
        },
      ),
    [k, dp, p, best, m, n, top2, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The matrix profile: motif discovery, discords, and distance profiles"
      purpose="Every subsequence records the z-normalised Euclidean distance to its nearest non-overlapping neighbour. Minima in the profile pinpoint repeated shapes (motifs); maxima locate unique, anomalous behaviour (discords)."
      playback={playback}
      controls={
        <>
          <NumberField
            label="series length $n$"
            value={n}
            onChange={(val) => {
              setN(val)
              playback.seek(0)
            }}
            min={200}
            max={1000}
            step={50}
            ladder={[400, 600, 800]}
            integer
          />
          <NumberField
            label="subsequence length $m$"
            value={mRaw}
            onChange={(val) => {
              setMRaw(val)
              playback.seek(0)
            }}
            min={10}
            max={80}
            step={5}
            ladder={[20, 40, 60]}
            integer
          />
          <NumberField
            label="probe window start"
            value={p}
            onChange={setProbe}
            min={0}
            max={n - m}
            step={5}
            ladder={[30, 90, 200, 400]}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `SCRIMP++ diagonals: step ${f} of ${run.steps.length - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Top motif pair', value: top ? `[${top.a}, ${top.b}] (dist: ${fmt(top.distance)})` : '—' },
        { label: 'Top discord', value: odd ? `[${odd.at}] (dist: ${fmt(odd.distance)})` : '—' },
        { label: 'SCRIMP++ progress', value: `${Math.round((100 * at) / Math.max(1, run.steps.length - 1))}%` },
      ]}
      caption="Top: a random walk with one shape planted twice and a fast oscillation planted once, with the top motif pair (blue and orange) and the top discord (red) of the current profile highlighted. Drag the pink line to move the dashed ink probe window. Middle: the exact STOMP matrix profile (dashed ink) against the SCRIMP++ profile computed so far (green); play to add random diagonals until the two agree. Bottom: the MASS distance profile (amber) from the probe window to every offset, with its nearest match."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.8}
          build={buildSeries}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={p}
              onChange={(v) => setProbe(Math.round(v))}
              min={0}
              max={n - m}
              step={1}
              label="window"
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildProfile} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildDistance} />
      </div>
    </FigureFrame>
  )
}
