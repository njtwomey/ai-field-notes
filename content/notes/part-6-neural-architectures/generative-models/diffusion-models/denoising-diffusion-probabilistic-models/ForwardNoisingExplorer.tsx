import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { multivariateNormal } from 'omai-engine/dists'
import { mixture } from 'omai-engine/dists/compose'
import { keyFromPath } from 'omai-engine/random'
import { cosineBetas, discreteSchedule, forwardSample, linearBetas } from 'omai-engine/stochastic'
import { toArray, type Value } from 'omai-engine/tensor'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')

/** A 2-D mixture of three components: two elongated blobs and a small round one. */
const MIX = mixture({ probs: [0.4, 0.35, 0.25] }, [
  multivariateNormal([-1.5, -0.5], {
    covariance: [
      [0.35, 0.2],
      [0.2, 0.2],
    ],
  }),
  // Standard deviations 0.25 and 0.45 along the axes.
  multivariateNormal([1.2, 1.2], {
    covariance: [
      [0.0625, 0],
      [0, 0.2025],
    ],
  }),
  // Standard deviation 0.2 in every direction.
  multivariateNormal([1.5, -1.3], {
    covariance: [
      [0.04, 0],
      [0, 0.04],
    ],
  }),
])

const DATA = MIX.sample(keyFromPath(0, 'diffusion-data'), [600])
const NOISE_KEY = keyFromPath(0, 'diffusion-eps')

const columns = (x: Value) => {
  const rows = toArray(x) as number[][]
  return { x: rows.map((r) => r[0]), y: rows.map((r) => r[1]) }
}

const RANGE: [number, number] = [-3.5, 3.5]
/** Discrete schedules of 1,000 steps (Ho et al.'s linear and Nichol and Dhariwal's cosine), step t at time t / 1000. */
const STEPS = 1000
const SCHEDULES = { linear: discreteSchedule(linearBetas(STEPS)), cosine: discreteSchedule(cosineBetas(STEPS)) }
type ScheduleId = keyof typeof SCHEDULES
const TICKS = Array.from({ length: 101 }, (_, k) => k * 10)

const SCHEDULE_OPTIONS: { value: ScheduleId; label: string }[] = [
  { value: 'linear', label: 'linear (Ho et al.)' },
  { value: 'cosine', label: 'cosine (Nichol & Dhariwal)' },
]

const SCALES = (Object.keys(SCHEDULES) as ScheduleId[]).map((name) => ({
  name,
  signal: TICKS.map((s) => SCHEDULES[name].alpha(s / STEPS)),
  noise: TICKS.map((s) => SCHEDULES[name].sigma(s / STEPS)),
}))

const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1][k] ?? t.fg

export function ForwardNoisingExplorer() {
  const tokens = useTokens()
  const [scheduleId, setScheduleId] = useState<ScheduleId>('linear')
  // The player is the one source of truth for the step: the field and the line on the chart seek it.
  const playback = usePlayback(TICKS.length, { fps: 60 })
  const k = playback.frame
  const seekStep = (v: number) => playback.seek(Math.round(Math.max(0, Math.min(1000, v)) / 10))

  const schedule = SCHEDULES[scheduleId]
  const t = TICKS[k]
  const ab = schedule.alpha(t / STEPS) ** 2

  // The same noise draw at every t, so each point moves smoothly from its data position towards N(0, I).
  const xt = useMemo(() => columns(forwardSample(schedule, DATA, t / STEPS, NOISE_KEY).xt), [schedule, t])

  const snr = ab / Math.max(1e-9, 1 - ab)

  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: '$x_t$', x: xt.x, y: xt.y, colour: tokens.tab0 }])], {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: RANGE },
        y: { label: '$x_2$', limits: RANGE },
      }),
    [xt, tokens],
  )

  const buildScales = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            SCALES.flatMap((c, slot) => [
              { name: `$\\sqrt{\\bar{\\alpha}}$ (${c.name})`, x: TICKS, y: c.signal, colour: slotColour(tokens, slot) },
              {
                name: `$\\sqrt{1 - \\bar{\\alpha}}$ (${c.name})`,
                x: TICKS,
                y: c.noise,
                colour: slotColour(tokens, slot),
                dash: 'dashed' as const,
              },
            ]),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', limits: [0, 1000] },
          y: { label: 'scale', limits: [0, 1] },
        },
      ),
    [tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward noising of a 2-D mixture"
      purpose="The forward process shrinks data by √ᾱ_t and adds noise with standard deviation √(1 − ᾱ_t), blurring multimodal structures into standard normal noise. The cosine schedule preserves signal contrast for longer in early steps."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="Schedule" options={SCHEDULE_OPTIONS} value={scheduleId} onChange={setScheduleId} />
            <NumberField
              label="Step $t$"
              value={t}
              onChange={seekStep}
              min={0}
              max={1000}
              step={10}
              integer
              ladder={[0, 100, 250, 500, 750, 1000]}
            />
          </div>
          <Player controller={playback} stamp={(i) => `$t$ = ${TICKS[i]}`} />
        </div>
      }
      readouts={[
        { label: '$t$', value: String(t) },
        { label: '$\\bar{\\alpha}_t$', value: fmt(ab) },
        { label: '$\\sqrt{\\bar{\\alpha}_t}$ (signal)', value: fmt(Math.sqrt(ab)) },
        { label: '$\\sqrt{1 - \\bar{\\alpha}_t}$ (noise)', value: fmt(Math.sqrt(1 - ab)) },
        { label: 'SNR', value: fmt(snr) },
      ]}
      caption="Left: 600 samples from a 2-D Gaussian mixture (blue) noised under $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$ with the chosen schedule, at step $t$. Play from $t = 0$, or drag the green vertical line on the right to set $t$. Right: signal (solid) and noise (dashed) amplitudes for the linear (blue) and cosine (orange) schedules across 1,000 diffusion steps."
    >
      <div className="grid gap-4 md:grid-cols-[1fr_1.2fr]">
        <ResponsiveChart className="min-w-0" aspect={1.17} narrowAspect={1.17} build={buildPoints} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.4}
          narrowAspect={1.4}
          build={buildScales}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={t}
              onChange={seekStep}
              min={0}
              max={1000}
              step={10}
              label="$t$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
