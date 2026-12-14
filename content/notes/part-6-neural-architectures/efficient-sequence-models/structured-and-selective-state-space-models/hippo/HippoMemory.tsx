import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator } from 'omai-engine/random'
import { cumsum, toFlat } from 'omai-engine/tensor'
import { hippoOnline, hippoReconstruct, hippoWindow, type HippoMeasure } from '../_shared/ssm'

const T = 1000
const DT = 1 / T
const TIMES = Array.from({ length: T }, (_, k) => (k + 1) * DT)

type Signal = 'steps' | 'smooth' | 'walk'

const SIGNALS: Record<Signal, number[]> = {
  steps: TIMES.map((x) => (x >= 0.2 && x < 0.4 ? 1 : x >= 0.55 && x < 0.7 ? -0.5 : x >= 0.85 ? 0.8 : 0)),
  smooth: TIMES.map((x) => Math.sin(2 * Math.PI * 3 * x) + 0.5 * Math.sin(2 * Math.PI * 7 * x)),
  // A random walk: the running sum of T normal steps of standard deviation 0.06.
  walk: toFlat(cumsum(new Generator(11).normal([T], 0, 0.06), 0)),
}

const SIGNAL_OPTIONS: { value: Signal; label: string }[] = [
  { value: 'steps', label: 'steps' },
  { value: 'smooth', label: 'two sinusoids' },
  { value: 'walk', label: 'random walk' },
]
const MEASURES: { value: HippoMeasure; label: string }[] = [
  { value: 'legs', label: 'LegS (whole history)' },
  { value: 'legt', label: 'LegT (sliding window)' },
]
// The stopping times the player steps through: 0.05 to 1 in steps of 0.005 (191 frames).
const T_STEP = 0.005
const T_MIN = 0.05
const STOPS = Array.from({ length: Math.round((1 - T_MIN) / T_STEP) + 1 }, (_, i) =>
  Number((T_MIN + i * T_STEP).toFixed(3)),
)
const frameOf = (v: number) => Math.min(STOPS.length - 1, Math.max(0, Math.round((v - T_MIN) / T_STEP)))

/**
 * The HiPPO state as a memory. An input is fed to the LegS or LegT system of order N, discretised by the bilinear
 * rule, and the state at the chosen time t is decoded back into a polynomial approximation of the history it
 * summarises: [0, t] for LegS, [t − θ, t] for LegT.
 */
export function HippoMemory() {
  const tk = useTokens()
  const { values, set } = useParams({
    signal: 'steps' as Signal,
    measure: 'legs' as HippoMeasure,
    order: 16,
    theta: 0.3,
  })
  const { signal, measure, order, theta } = values
  const u = SIGNALS[signal]

  const states = useMemo(() => hippoOnline(u, DT, { measure, order, theta }), [u, measure, order, theta])

  // The player feeds the input up to the stopping time t; dragging the line labelled t seeks.
  const playback = usePlayback(STOPS.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const goTo = useCallback(
    (v: number) => {
      pause()
      seek(frameOf(v))
    },
    [pause, seek],
  )
  const t = STOPS[playback.frame] ?? T_MIN

  const k = Math.min(T - 1, Math.max(0, Math.round(t / DT) - 1))
  const tk1 = (k + 1) * DT
  const h = states[k]
  const [a, b] = hippoWindow(measure, tk1, theta)
  const view = useMemo(() => {
    const xs = Array.from({ length: 241 }, (_, i) => a + ((b - a) * i) / 240).filter((x) => x >= 0)
    const recon = hippoReconstruct(h, measure, tk1, theta, xs)
    // Error over the summarised window, against the input it saw (zero before time 0).
    const seen: number[] = []
    const inputs: number[] = []
    for (let j = 0; j <= k; j++) {
      const x = (j + 1) * DT
      if (x < a) continue
      seen.push(x)
      inputs.push(u[j])
    }
    const decoded = hippoReconstruct(h, measure, tk1, theta, seen)
    const se = decoded.reduce((acc, r, i) => acc + (r - inputs[i]) ** 2, 0)
    return { xs, recon, rmse: Math.sqrt(se / Math.max(seen.length, 1)) }
  }, [h, measure, tk1, theta, a, b, k, u])

  const index = useMemo(() => h.map((_, n) => n), [h])
  const yRange = useHeldRange(fitRange([...u, ...view.recon]), signal)
  const cRange = useHeldRange(fitRange([0, ...h]), `${signal}-${measure}`)

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $u$', x: TIMES, y: u, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'decoded from $h(t)$', x: view.xs, y: view.recon, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'time $s$', limits: [0, 1] }, y: { label: '$u(s)$', limits: yRange } },
      ),
    [u, view, yRange, tk],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian([columns([{ x: index, height: h, width: 0.8, name: 'state $h_n(t)$', colour: tk.tab1, opacity: 1 }])], {
        figure: fig,
        x: { label: 'coefficient $n$', limits: [-0.5, 63.5] },
        y: { label: '$h_n(t)$', limits: cRange },
      }),
    [index, h, cRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reading the history back from a HiPPO state"
      caption="The input is fed one sample at a time (1000 samples on [0, 1]) to the HiPPO system of order $N$, discretised by the bilinear rule. Play to feed the input forward in time and watch the decoded history and the state change; drag the line labelled $t$ to choose when to stop. The top panel decodes the $N$ numbers of the state at $t$ into the polynomial $\sum_n h_n g_n(s)$ over the history the state summarises: all of $[0, t]$ for LegS, the last $\theta$ for LegT. The bottom panel shows the $N$ coefficients. More coefficients resolve finer detail; with LegS the same $N$ must cover a longer history as $t$ grows, so detail far in the past blurs."
      controls={
        <>
          <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(STOPS[f] ?? T_MIN)}`} />
          <Select label="input" value={signal} options={SIGNAL_OPTIONS} onChange={(v) => set({ signal: v })} />
          <Select label="measure" value={measure} options={MEASURES} onChange={(v) => set({ measure: v })} />
          <NumberField
            label="state size $N$"
            value={order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[4, 8, 16, 32, 64]}
          />
          {measure === 'legt' && (
            <NumberField
              label="window $\theta$"
              value={theta}
              onChange={(v) => set({ theta: v })}
              min={0.05}
              max={1}
              step={0.05}
            />
          )}
        </>
      }
      playback={playback}
      readouts={[
        { label: 'summarised window', value: `[${formatNumber(Math.max(a, 0))}, ${formatNumber(b)}]` },
        { label: 'RMS reconstruction error', value: formatNumber(view.rmse) },
        { label: 'numbers stored', value: `${order}` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={2.25}
          narrowAspect={1.4}
          build={buildTop}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={t}
              onChange={goTo}
              min={T_MIN}
              max={1}
              step={T_STEP}
              label="$t$"
            />
          }
        />
        <ResponsiveChart aspect={4.5} narrowAspect={2.8} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}
