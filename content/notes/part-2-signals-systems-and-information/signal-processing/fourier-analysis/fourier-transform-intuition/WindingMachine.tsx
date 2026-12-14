import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { centreAt, centreCurve, FS, SIGNALS, type SignalId, sampleTimes, wind } from './winding'

/** The winding frequency the figure opens at, in Hz. */
const OPENING_F = 0.5
/** Winding frequencies on the right-hand panel: 0 to 5 Hz in steps of 0.01 Hz, one player frame each. */
const STEP = 0.01
const F_MAX = 5
const FRAMES = Math.round(F_MAX / STEP) + 1

type Plot = 'real' | 'both' | 'magnitude'
const PLOTS: { value: Plot; label: string }[] = [
  { value: 'real', label: 'real part' },
  { value: 'both', label: 'real and imaginary' },
  { value: 'magnitude', label: 'magnitude' },
]
const SIGNAL_OPTIONS = (Object.keys(SIGNALS) as SignalId[]).map((id) => ({ value: id, label: SIGNALS[id].label }))

const snap = (v: number) => Math.min(F_MAX, Math.max(0, Math.round(v / STEP) * STEP))

/**
 * Sanderson's winding machine. A signal g(t) on [0, T) is wrapped around the origin at f turns per second, the points
 * g(t) e^{−2πi f t}; the ink diamond is their centre of mass. The right-hand panel traces the centre of mass against
 * f, the almost-Fourier transform, or T times it, the transform over [0, T).
 */
export function WindingMachine() {
  const t = useTokens()
  const { values, set } = useParams({
    signal: 'shifted3' as SignalId,
    duration: 4.5,
    divide: true as boolean,
    plot: 'real' as Plot,
  })
  const { signal, duration, divide, plot } = values

  // The player's position is the winding frequency f: playing sweeps f from 0 to 5 Hz, and the field and the line on
  // the right move the player. The figure opens at f = 0.5 Hz.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { frame, pause, seek } = playback
  const f = frame * STEP
  const setF = useCallback(
    (v: number) => {
      pause()
      seek(Math.round(snap(v) / STEP))
    },
    [pause, seek],
  )
  useEffect(() => {
    seek(Math.round(OPENING_F / STEP))
  }, [seek])

  const data = useMemo(() => {
    const ts = sampleTimes(duration)
    const g = ts.map(SIGNALS[signal].g)
    const curve = centreCurve(g, STEP, FRAMES)
    // T = N / FS turns the centre of mass, (1/N) Σ, into the Riemann sum Δt Σ of the transform over [0, T).
    const scale = divide ? 1 : ts.length / FS
    const re = curve.re.map((v) => v * scale)
    const im = curve.im.map((v) => v * scale)
    const magnitude = re.map((v, k) => Math.hypot(v, im[k]))
    const reach = 1.1 * Math.max(...g.map(Math.abs))
    const gRange = niceRange(padRange(extentOf(g) ?? [0, 1], 0.08))
    return { ts, g, f: curve.f, re, im, magnitude, reach, gRange, scale }
  }, [signal, duration, divide])

  const centre = useMemo(() => centreAt(data.g, f), [data.g, f])
  const wound = useMemo(() => wind(data.ts, data.g, f), [data.ts, data.g, f])

  const series = useMemo((): Curve[] => {
    if (plot === 'magnitude') return [{ name: 'magnitude', x: data.f, y: data.magnitude, colour: t.tab3 }]
    const out: Curve[] = [{ name: 'real part', x: data.f, y: data.re, colour: t.tab1 }]
    if (plot === 'both') out.push({ name: 'imaginary part', x: data.f, y: data.im, colour: t.tab2 })
    return out
  }, [plot, data, t])
  const yRange = useMemo(
    () => niceRange(padRange(extentOf(series.flatMap((c) => Array.from(c.y as readonly number[]))) ?? [0, 1], 0.06)),
    [series],
  )
  const here = {
    re: centre[0] * data.scale,
    im: centre[1] * data.scale,
    magnitude: Math.hypot(centre[0], centre[1]) * data.scale,
  }
  const marks = plot === 'magnitude' ? [here.magnitude] : plot === 'both' ? [here.re, here.im] : [here.re]

  // One vertical mark per turn of the winding, at t = k / f.
  const turns = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    if (f >= 0.05) {
      for (let k = 0; k / f <= duration + 1e-9; k++) {
        x.push(k / f, k / f, NaN)
        y.push(data.gRange[0], data.gRange[1], NaN)
      }
    }
    return { x, y }
  }, [f, duration, data.gRange])

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(turns.x.length
              ? [
                  {
                    name: 'one turn ($1/f$ s)',
                    x: turns.x,
                    y: turns.y,
                    colour: t.muted,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]
              : []),
            { name: '$g(t)$', x: data.ts, y: data.g, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (s)', limits: [0, duration] },
          y: { label: '$g(t)$', limits: data.gRange },
        },
      ),
    [turns, data, duration, t],
  )

  const buildWound = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$g(t)\\,e^{-2\\pi i f t}$', x: wound.x, y: wound.y, colour: t.tab0, width: 1.25 }]),
          points([
            {
              name: 'centre of mass',
              x: [centre[0]],
              y: [centre[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'real part', limits: [-data.reach, data.reach] },
          y: { label: 'imaginary part', limits: [-data.reach, data.reach] },
        },
      ),
    [wound, centre, data.reach, t],
  )

  const buildTransform = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(series),
          points([
            {
              name: 'at the current $f$',
              x: marks.map(() => f),
              y: marks,
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'winding frequency $f$ (Hz)', limits: [0, F_MAX] },
          y: { label: divide ? 'centre of mass' : '$\\hat g(f)$', limits: yRange },
        },
      ),
    [series, marks, f, divide, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The winding machine"
      playback={playback}
      caption="Top: the signal $g(t)$ over $T$ seconds, with a dashed mark at every turn of the winding. Left: the same graph wound around the origin, the point at distance $g(t)$ in direction $-2\pi f t$, with its centre of mass as the ink diamond. Right: the centre of mass against the winding frequency $f$, the almost-Fourier transform; with “divide by $T$” off it is the transform over $[0, T)$. Drag the vertical line on the right, use the slider, or press play to sweep $f$ from 0 to 5 Hz. It opens on $1 + \cos(2\pi \cdot 3t)$ for 4.5 s wound at 0.5 Hz: the centre of mass sits near the origin, at $0.074 - 0.069i$. At $f = 3$ Hz every peak lands on the right and the centre moves out to $0.50$; at $f = 0$ it sits at the signal's mean, $1.00$."
      controls={
        <>
          <Choice label="signal" value={signal} options={SIGNAL_OPTIONS} onChange={(v) => set({ signal: v })} />
          <NumberField
            label="duration $T$ (s)"
            value={duration}
            onChange={(v) => set({ duration: v })}
            min={1}
            max={10}
            step={0.5}
          />
          <NumberField label="winding frequency $f$ (Hz)" value={f} onChange={setF} min={0} max={F_MAX} step={STEP} />
          <Toggle label="divide by $T$" value={divide} onChange={(v) => set({ divide: v })} />
          <Choice label="plot" value={plot} options={PLOTS} onChange={(v) => set({ plot: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `f = ${(k * STEP).toFixed(2)} Hz`} />
          </div>
        </>
      }
      readouts={[
        { label: 'winding frequency $f$', value: `${f.toFixed(2)} Hz` },
        {
          label: 'centre of mass',
          value: `${formatNumber(centre[0])} ${centre[1] < 0 ? '−' : '+'} ${formatNumber(Math.abs(centre[1]))}i`,
        },
        {
          label: '$|\\hat g(f)|$, the transform over $[0, T)$',
          value: formatNumber((data.ts.length / FS) * Math.hypot(...centre)),
        },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildTime} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart square build={buildWound} />
          <ResponsiveChart
            aspect={1}
            build={buildTransform}
            overlay={
              <DraggableLine
                colour={t.tab4}
                axis="x"
                value={f}
                onChange={setF}
                min={0}
                max={F_MAX}
                step={STEP}
                label="f"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
