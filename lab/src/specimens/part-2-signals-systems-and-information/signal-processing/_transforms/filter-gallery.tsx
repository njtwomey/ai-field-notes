/**
 * "Filter design gallery": every design family with its responses and a pole–zero plot whose poles and zeros can be
 * dragged; the IIR families compared at equal order; a design applied causally and with zero phase. Designs,
 * responses and filtering are omai-engine's (`butter` … `bessel` in zeros–poles–gain form, `firwin`, `remez`,
 * `freqzZpk`, `frequencyResponse`, `groupDelay`, `sosfilt`, `sosfiltfilt`, `lfilter`, `filtfilt`).
 */
import {
  bessel,
  butter,
  cheby1,
  cheby2,
  ellip,
  filtfilt,
  firwin,
  frequencyResponse,
  freqzZpk,
  groupDelay,
  lfilter,
  remez,
  sosfilt,
  sosfiltfilt,
  unwrap,
  type WindowSpec,
} from 'omai-engine/signal'
import { tf2zpk, toSos, zpk as zpkSystem } from 'omai-engine/systems'
import { absComplex, angle, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { useCallback, useMemo, useState } from 'react'
import { slot } from '@lab/kit/plot/data'
import { db, fmt, noise, range, stems } from './common'

const FS = 1000
type Band = 'lowpass' | 'highpass' | 'bandpass' | 'bandstop'
const BANDS: readonly Band[] = ['lowpass', 'highpass', 'bandpass', 'bandstop']

type Family = 'butter' | 'cheby1' | 'cheby2' | 'ellip' | 'bessel' | 'firwin' | 'remez'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'butter', label: 'Butterworth' },
  { value: 'cheby1', label: 'Chebyshev I' },
  { value: 'cheby2', label: 'Chebyshev II' },
  { value: 'ellip', label: 'Elliptic' },
  { value: 'bessel', label: 'Bessel' },
  { value: 'firwin', label: 'FIR, window method' },
  { value: 'remez', label: 'FIR, Parks–McClellan' },
]
type FirWindow = 'hamming' | 'hann' | 'blackman' | 'rectangular'

/** A design's parameters (each family reads its own). */
type Params = { order: number; rp: number; rs: number; taps: number; window: FirWindow; transition: number }

type Complex = { re: number; im: number }
type Roots = { re: number[]; im: number[] }

/** A design at fs = 1 kHz: IIR in zeros–poles–gain form, FIR as its taps. */
type Design = { kind: 'fir'; b: number[] } | { kind: 'zpk'; zeros: Roots; poles: Roots; gain: number }

/** The Parks–McClellan band edges and gains of a band type, with a transition of `tw` Hz beside each edge. */
function remezBands(band: Band, f1: number, f2: number, tw: number): { bands: number[]; desired: number[] } {
  const ny = FS / 2
  const c = (v: number) => Math.min(ny, Math.max(0, v))
  if (band === 'lowpass') return { bands: [0, c(f1), c(f1 + tw), ny], desired: [1, 0] }
  if (band === 'highpass') return { bands: [0, c(f1 - tw), c(f1), ny], desired: [0, 1] }
  if (band === 'bandpass') return { bands: [0, c(f1 - tw), c(f1), c(f2), c(f2 + tw), ny], desired: [0, 1, 0] }
  return { bands: [0, c(f1), c(f1 + tw), c(f2 - tw), c(f2), ny], desired: [1, 0, 1] }
}

function design(family: Family, p: Params, band: Band, f1: number, f2: number): Design {
  const wn = band === 'lowpass' || band === 'highpass' ? f1 : [f1, f2]
  const opts = { btype: band, fs: FS, output: 'zpk' as const }
  const iir = (z: { zeros: Roots; poles: Roots; gain: number }): Design => ({
    kind: 'zpk',
    zeros: z.zeros,
    poles: z.poles,
    gain: z.gain,
  })
  if (family === 'butter') return iir(butter(p.order, wn, opts))
  if (family === 'cheby1') return iir(cheby1(p.order, p.rp, wn, opts))
  if (family === 'cheby2') return iir(cheby2(p.order, p.rs, wn, opts))
  if (family === 'ellip') return iir(ellip(p.order, p.rp, p.rs, wn, opts))
  if (family === 'bessel') return iir(bessel(p.order, wn, opts))
  // FIR: an odd length, which every band type allows.
  const N = 2 * p.taps + 1
  if (family === 'firwin') {
    const window: WindowSpec = p.window === 'rectangular' ? 'boxcar' : p.window
    return { kind: 'fir', b: toFlat(firwin(N, wn, { fs: FS, passZero: band, window })) }
  }
  const { bands, desired } = remezBands(band, f1, f2, p.transition)
  return { kind: 'fir', b: toFlat(remez(N, bands, desired, { fs: FS })) }
}

/** Zeros, poles and gain of a design; an FIR filter of N taps has N − 1 poles at the origin. */
function zpkOf(d: Design): { zeros: Roots; poles: Roots; gain: number } {
  if (d.kind === 'zpk') return d
  const r = tf2zpk(d.b, [1, ...new Array<number>(d.b.length - 1).fill(0)])
  return { zeros: r.zeros, poles: r.poles, gain: r.gain }
}

const listOf = (r: Roots): Complex[] => r.re.map((re, i) => ({ re, im: r.im[i] ?? 0 }))
const rootsOf = (l: readonly Complex[]): Roots => ({ re: l.map((c) => c.re), im: l.map((c) => c.im) })

const LEN = 120
const IMPULSE = range(LEN).map((i) => (i === 0 ? 1 : 0))
const ONES = range(LEN).map(() => 1)

/**
 * Magnitude (dB), unwrapped phase, group delay, impulse and step responses on 512 frequencies in [0, fs/2). An IIR
 * design runs as second-order sections, and its group delay is the sum of the sections' (each from omai-engine
 * `groupDelay`), which stays accurate where the expanded polynomials would not.
 */
function responses(d: Design) {
  if (d.kind === 'fir') {
    const h = frequencyResponse({ b: d.b }, 512, { fs: FS })
    return shape(
      h,
      toFlat(groupDelay(d.b, [1], 512, { fs: FS }).delay),
      toFlat(lfilter(d.b, [1], IMPULSE)),
      toFlat(lfilter(d.b, [1], ONES)),
    )
  }
  const h = freqzZpk(d, 512, { fs: FS })
  const sos = toSos(zpkSystem(d.zeros, d.poles, d.gain, { dt: 1 / FS }))
  const rows = toFlat(sos.sections)
  const gd = new Array<number>(512).fill(0)
  for (let s = 0; s + 6 <= rows.length; s += 6) {
    const delay = toFlat(groupDelay(rows.slice(s, s + 3), rows.slice(s + 3, s + 6), 512, { fs: FS }).delay)
    delay.forEach((v, k) => (gd[k] = (gd[k] ?? 0) + v))
  }
  return shape(h, gd, toFlat(sosfilt(sos, IMPULSE)), toFlat(sosfilt(sos, ONES)))
}

function shape(h: ReturnType<typeof freqzZpk>, gd: number[], impulse: number[], step: number[]) {
  const mag = toFlat(absComplex(h.h))
  return {
    f: toFlat(h.w),
    db: mag.map((v) => db(v, -140)),
    mag,
    phase: toFlat(unwrap(angle(h.h))),
    gd: gd.map((v) => (Number.isFinite(v) ? v : Number.NaN)),
    impulse,
    step,
  }
}

const UNIT = range(201).map((i) => (2 * Math.PI * i) / 200)
const FREQ_AXIS = { label: 'frequency (Hz)', limits: [0, FS / 2] as [number, number] }
const PLANE = inBox([-1.5, 1.5], [-1.5, 1.5])

// ── 1. The gallery ────────────────────────────────────────────────────────────────────────────────────────────────

const IIR_FAMILIES: readonly Family[] = ['butter', 'cheby1', 'cheby2', 'ellip', 'bessel']

export function FilterGalleryFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'ellip' as Family,
    order: 4,
    rp: 1,
    rs: 40,
    taps: 20,
    window: 'hamming' as FirWindow,
    transition: 50,
    btype: 'lowpass' as Band,
    f1: 120,
    f2: 250,
  })
  const { family, btype, f1: e1, f2: e2 } = values
  const isBand = btype.startsWith('band')
  const [f1, f2] = isBand ? [Math.min(e1, e2 - 5), Math.max(e2, e1 + 5)] : [e1, e2]
  const params: Params = {
    order: values.order,
    rp: values.rp,
    rs: values.rs,
    taps: values.taps,
    window: values.window,
    transition: values.transition,
  }
  const key = JSON.stringify([family, params, btype, f1, f2])
  const base = useMemo(() => {
    const [k, p, b, a, c] = JSON.parse(key) as [Family, Params, Band, number, number]
    return design(k, p, b, a, c)
  }, [key])
  const baseZpk = useMemo(() => {
    const r = zpkOf(base)
    return { z: listOf(r.zeros), p: listOf(r.poles), k: r.gain }
  }, [base])
  const [edit, setEdit] = useState<{ key: string; z: Complex[]; p: Complex[] } | null>(null)
  const edited = edit !== null && edit.key === key
  const zpk = useMemo(
    () => (edit !== null && edit.key === key ? { ...baseZpk, z: edit.z, p: edit.p } : baseZpk),
    [baseZpk, edit, key],
  )
  const sys = useMemo((): Design => {
    if (!edited) return base
    // Rescale an edited design so its largest gain is 1 again.
    const zeros = rootsOf(zpk.z)
    const poles = rootsOf(zpk.p)
    const peak = Math.max(...toFlat(absComplex(freqzZpk({ zeros, poles, gain: zpk.k }, 512).h)))
    return { kind: 'zpk', zeros, poles, gain: zpk.k / (peak || 1) }
  }, [base, edited, zpk])
  const r = useMemo(() => responses(sys), [sys])
  const radius = Math.max(0, ...zpk.p.map((p) => Math.hypot(p.re, p.im)))
  /** Moves root i of a list (and its conjugate partner) to a new upper-half-plane position; real roots stay real. */
  const move = (which: 'z' | 'p', i: number, [x, y]: readonly [number, number]) => {
    const list = (which === 'z' ? zpk.z : zpk.p).map((c) => ({ ...c }))
    const r0 = list[i]
    if (r0 === undefined) return
    if (Math.abs(r0.im) < 1e-9) list[i] = { re: x, im: 0 }
    else {
      const j = list.findIndex((c, k) => k !== i && Math.abs(c.re - r0.re) < 1e-9 && Math.abs(c.im + r0.im) < 1e-9)
      const im = Math.max(1e-3, Math.abs(y))
      list[i] = { re: x, im }
      if (j >= 0) list[j] = { re: x, im: -im }
    }
    setEdit({ key, z: which === 'z' ? list : zpk.z, p: which === 'p' ? list : zpk.p })
  }
  const draggable = (which: 'z' | 'p') =>
    (which === 'z' ? zpk.z : zpk.p)
      .map((c, i) => ({ c, i }))
      .filter(({ c }) => c.im >= -1e-9 && Math.hypot(c.re, c.im) > 1e-6 && Math.hypot(c.re, c.im) < 3)
  const showZ = draggable('z')
  const showP = draggable('p')
  /** The handler of one DraggablePoints overlay: finds the handle that moved and moves its root. */
  const onDrag =
    (which: 'z' | 'p', shown: { c: Complex; i: number }[]) => (pts: readonly (readonly [number, number])[]) => {
      const k = pts.findIndex((p, j) => {
        const c = shown[j]?.c
        return c !== undefined && (p[0] !== c.re || p[1] !== c.im)
      })
      const target = shown[k]
      const p = pts[k]
      if (target !== undefined && p !== undefined) move(which, target.i, p)
    }
  const phaseRange = useHeldRange(padRange(extentOf(r.phase) ?? [-1, 1], 0.05), key)
  const gdShown = useMemo(() => r.gd.map((v) => (Math.abs(v) > 500 ? Number.NaN : v)), [r])
  const delayRange = useHeldRange(padRange(extentOf(gdShown.filter(Number.isFinite)) ?? [0, 1], 0.05), key)
  const impulseRange = useHeldRange(padRange(extentOf(r.impulse) ?? [-1, 1], 0.05), key)
  const stepRange = useHeldRange(padRange(extentOf([...r.step, 0, 1]) ?? [0, 1], 0.05), key)
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '|H| (dB)', x: r.f, y: r.db, colour: t.tab0 }])], {
        figure: fig,
        x: FREQ_AXIS,
        y: { label: 'gain (dB)', limits: [-100, 5] },
      }),
    [r, t],
  )
  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: UNIT.map(Math.cos), y: UNIT.map(Math.sin), colour: t.muted, width: 1 }]),
          points([
            { name: 'zeros', x: zpk.z.map((c) => c.re), y: zpk.z.map((c) => c.im), colour: t.tab1, size: 12 },
            {
              name: 'poles',
              x: zpk.p.map((c) => c.re),
              y: zpk.p.map((c) => c.im),
              colour: t.tab0,
              size: 14,
              symbol: 'diamond',
            },
          ]),
        ],
        { figure: fig, x: { label: 'Re z', limits: [-1.5, 1.5] }, y: { label: 'Im z', limits: [-1.5, 1.5] } },
      ),
    [zpk, t],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'phase', x: r.f, y: r.phase, colour: t.tab0 }])], {
        figure: fig,
        x: FREQ_AXIS,
        y: { label: 'phase (rad, unwrapped)', limits: phaseRange },
      }),
    [r, phaseRange, t],
  )
  const buildDelay = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'group delay', x: r.f, y: gdShown, colour: t.tab0 }])], {
        figure: fig,
        x: FREQ_AXIS,
        y: { label: 'group delay (samples)', limits: delayRange },
      }),
    [r, gdShown, delayRange, t],
  )
  const buildImpulse = useCallback(
    (fig: Figure) => {
      const s = stems(range(r.impulse.length), r.impulse)
      return cartesian([lines([{ name: 'impulse response', x: s.x, y: s.y, colour: t.tab0, width: 1.5 }])], {
        figure: fig,
        x: { label: 'sample n', limits: [0, LEN] },
        y: { label: 'impulse response', limits: impulseRange },
      })
    },
    [r, impulseRange, t],
  )
  const buildStep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [1] }, { colour: t.muted }),
          lines([{ name: 'step response', x: range(r.step.length), y: r.step, colour: t.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'sample n', limits: [0, LEN] },
          y: { label: 'step response', limits: stepRange },
        },
      ),
    [r, stepRange, t],
  )
  const iir = IIR_FAMILIES.includes(family)
  const gdFinite = r.gd.filter(Number.isFinite)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filter design gallery"
      purpose="Each classical design places its poles and zeros by a different rule: Butterworth for a flat passband, Chebyshev and elliptic for a sharper edge bought with ripple, Bessel for a constant delay, and FIR designs for exactly linear phase."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · family" columns={3}>
            <Select label="design" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
            {iir && (
              <NumberField
                label="order n"
                value={values.order}
                onChange={(v) => set({ order: v })}
                min={1}
                max={10}
                step={1}
                integer
              />
            )}
            {(family === 'cheby1' || family === 'ellip') && (
              <NumberField
                label="passband ripple r_p (dB)"
                value={values.rp}
                onChange={(v) => set({ rp: v })}
                min={0.1}
                max={3}
                step={0.1}
              />
            )}
            {(family === 'cheby2' || family === 'ellip') && (
              <NumberField
                label="stopband attenuation r_s (dB)"
                value={values.rs}
                onChange={(v) => set({ rs: v })}
                min={20}
                max={80}
                step={1}
              />
            )}
            {!iir && (
              <NumberField
                label="half-length h (taps N = 2h + 1)"
                value={values.taps}
                onChange={(v) => set({ taps: v })}
                min={4}
                max={50}
                step={1}
                integer
              />
            )}
            {family === 'firwin' && (
              <Select
                label="window"
                value={values.window}
                options={['hamming', 'hann', 'blackman', 'rectangular'] as const}
                onChange={(v) => set({ window: v })}
              />
            )}
            {family === 'remez' && (
              <NumberField
                label="transition width (Hz)"
                value={values.transition}
                onChange={(v) => set({ transition: v })}
                min={10}
                max={150}
                step={5}
              />
            )}
          </ControlPanel>
          <ControlPanel title="2 · band" columns={3}>
            <Select label="band type" value={btype} options={BANDS} onChange={(v) => set({ btype: v })} />
            <NumberField label="edge f₁ (Hz)" value={e1} onChange={(v) => set({ f1: v })} min={10} max={480} step={1} />
            {isBand && (
              <NumberField
                label="edge f₂ (Hz, band types)"
                value={e2}
                onChange={(v) => set({ f2: v })}
                min={20}
                max={490}
                step={1}
              />
            )}
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'poles, zeros', value: `${zpk.p.length}, ${zpk.z.length}` },
        { label: 'largest |pole|', value: fmt(radius, 4) },
        { label: 'stable', value: radius < 1 ? 'yes' : 'no' },
        { label: 'edited by hand', value: edited ? 'yes' : 'no' },
        { label: 'gain at f₁', value: `${fmt(r.db[Math.round((f1 / (FS / 2)) * 512)] ?? Number.NaN, 2)} dB` },
        {
          label: 'max group delay',
          value: `${gdFinite.length ? fmt(Math.max(...gdFinite), 1) : '–'} samples`,
        },
      ]}
      caption="fs = 1 kHz. Pick a family and band type; drag the edge lines on the magnitude panel. On the pole–zero plot (diamonds: poles, dots: zeros, each under a drag handle; the unit circle in grey) drag any pole or zero in the upper half-plane: its conjugate follows, real ones slide along the axis, and every response updates (the gain is rescaled to a peak of 0 dB). A pole dragged outside the circle makes the impulse response grow. Changing any control restores the design. FIR designs keep their poles at the origin, so only their zeros move; their group delay is constant, (N − 1)/2."
    >
      <div className="grid gap-2 lg:grid-cols-[1.4fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.45}
          narrowAspect={1.3}
          build={buildGain}
          overlay={
            <>
              <DraggableLine
                axis="x"
                value={e1}
                onChange={(v) => set({ f1: v })}
                min={10}
                max={480}
                step={1}
                label="f₁"
              />
              {isBand && (
                <DraggableLine
                  axis="x"
                  value={e2}
                  onChange={(v) => set({ f2: v })}
                  min={20}
                  max={490}
                  step={1}
                  label="f₂"
                />
              )}
            </>
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <>
              <DraggablePoints
                points={showP.map(({ c }): [number, number] => [c.re, c.im])}
                onChange={onDrag('p', showP)}
                constrain={PLANE}
                shape="square"
                colour={t.tab0}
                labels={showP.map(({ i }) => `pole ${i + 1}`)}
              />
              <DraggablePoints
                points={showZ.map(({ c }): [number, number] => [c.re, c.im])}
                onChange={onDrag('z', showZ)}
                constrain={PLANE}
                colour={t.tab1}
                labels={showZ.map(({ i }) => `zero ${i + 1}`)}
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={2.2} narrowAspect={1.6} build={buildPhase} />
        <ResponsiveChart className="min-w-0" aspect={1.6} narrowAspect={1.6} build={buildDelay} />
        <ResponsiveChart className="min-w-0" aspect={2.2} narrowAspect={1.6} build={buildImpulse} />
        <ResponsiveChart className="min-w-0" aspect={1.6} narrowAspect={1.6} build={buildStep} />
      </div>
    </FigureFrame>
  )
}

// ── 2. The IIR families at equal order ────────────────────────────────────────────────────────────────────────────

const IIR = [
  { key: 'butter', label: 'Butterworth' },
  { key: 'cheby1', label: 'Chebyshev I' },
  { key: 'cheby2', label: 'Chebyshev II' },
  { key: 'ellip', label: 'elliptic' },
  { key: 'bessel', label: 'Bessel' },
] as const satisfies readonly { key: Family; label: string }[]

const LOWPASS: Omit<Params, 'order' | 'rp' | 'rs'> = { taps: 30, window: 'hamming', transition: 60 }

export function FamiliesFigure() {
  const t = useTokens()
  const { values, set } = useParams({ order: 5, rp: 1, rs: 50, cutoff: 150, zoom: false as boolean })
  const { order: n, rp: p, rs: s, cutoff: fc, zoom } = values
  const all = useMemo(
    () => IIR.map(({ key }) => responses(design(key, { ...LOWPASS, order: n, rp: p, rs: s }, 'lowpass', fc, fc))),
    [n, p, s, fc],
  )
  const width = all.map((r) => {
    // Transition: from the last frequency within 3 dB of the peak to the first 40 dB down.
    const pass = r.f.filter((_, i) => (r.db[i] ?? Number.NEGATIVE_INFINITY) > -3).pop() ?? 0
    const stop = r.f.find((v, i) => v > pass && (r.db[i] ?? 0) < -40) ?? Number.NaN
    return stop - pass
  })
  const delays = useMemo(() => all.map((r) => r.gd.map((v) => (Math.abs(v) > 200 ? Number.NaN : v))), [all])
  const delayRange = useHeldRange(padRange(extentOf(delays.flat().filter(Number.isFinite)) ?? [0, 1], 0.05), `${n}`)
  const phaseRange = useHeldRange(padRange(extentOf(all.flatMap((r) => r.phase)) ?? [-1, 1], 0.05), `${n}`)
  const series = useCallback(
    (y: (i: number) => number[], x: (i: number) => number[]) =>
      lines(IIR.map((f, i) => ({ name: f.label, x: x(i), y: y(i), colour: slot(t, i) }))),
    [t],
  )
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          series(
            (i) => all[i]?.db ?? [],
            (i) => all[i]?.f ?? [],
          ),
        ],
        {
          figure: fig,
          x: FREQ_AXIS,
          y: { label: 'gain (dB)', limits: zoom ? [-4, 0.5] : [-100, 5] },
        },
      ),
    [all, zoom, series],
  )
  const buildDelay = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          series(
            (i) => delays[i] ?? [],
            (i) => all[i]?.f ?? [],
          ),
        ],
        {
          figure: fig,
          x: FREQ_AXIS,
          y: { label: 'group delay (samples)', limits: delayRange },
        },
      ),
    [all, delays, delayRange, series],
  )
  const buildStep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [1] }, { colour: t.muted }),
          series(
            (i) => all[i]?.step.slice(0, 60) ?? [],
            () => range(60),
          ),
        ],
        { figure: fig, x: { label: 'sample n', limits: [0, 60] }, y: { label: 'step response', limits: [0, 1.4] } },
      ),
    [all, series, t],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          series(
            (i) => all[i]?.phase ?? [],
            (i) => all[i]?.f ?? [],
          ),
        ],
        {
          figure: fig,
          x: FREQ_AXIS,
          y: { label: 'phase (rad)', limits: phaseRange },
        },
      ),
    [all, phaseRange, series],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The IIR families at equal order"
      purpose="At one order and cutoff, ripple buys steepness: the elliptic filter falls fastest, Butterworth sits between, and Bessel falls slowest but has the flattest group delay and a step response without overshoot."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · specification" columns={3}>
            <NumberField
              label="order n (every family)"
              value={n}
              onChange={(v) => set({ order: v })}
              min={1}
              max={10}
              step={1}
              integer
            />
            <NumberField label="r_p (dB)" value={p} onChange={(v) => set({ rp: v })} min={0.1} max={3} step={0.1} />
            <NumberField label="r_s (dB)" value={s} onChange={(v) => set({ rs: v })} min={20} max={80} step={1} />
          </ControlPanel>
          <ControlPanel title="2 · view">
            <Toggle label="zoom on the passband" value={zoom} onChange={(v) => set({ zoom: v })} />
          </ControlPanel>
        </div>
      }
      readouts={IIR.map((f, i) => {
        const w = width[i] ?? Number.NaN
        return { label: `−3 to −40 dB width, ${f.label}`, value: Number.isFinite(w) ? `${fmt(w, 0)} Hz` : '> Nyquist' }
      })}
      caption="Low-pass designs at fs = 1 kHz; drag the cutoff line. Chebyshev I and elliptic edges are passband edges, Chebyshev II's the stopband edge, Butterworth's and Bessel's the −3 dB and phase-matched points, so the curves cross the cutoff at different levels. Zoom on the passband to see the ripple of r_p dB."
    >
      <div className="grid gap-2 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 260}
          narrowAspect={1.3}
          build={buildGain}
          overlay={
            <DraggableLine
              axis="x"
              value={fc}
              onChange={(v) => set({ cutoff: v })}
              min={20}
              max={450}
              step={1}
              label="cutoff"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} narrowAspect={1.3} build={buildDelay} />
        <ResponsiveChart className="min-w-0" aspect={360 / 190} narrowAspect={1.6} build={buildStep} />
        <ResponsiveChart className="min-w-0" aspect={360 / 190} narrowAspect={1.6} build={buildPhase} />
      </div>
    </FigureFrame>
  )
}

// ── 3. Applying a design: causal against zero phase ───────────────────────────────────────────────────────────────

type ApplyFamily = (typeof IIR)[number]['key'] | 'remez'
const APPLY_FAMILIES: { value: ApplyFamily; label: string }[] = [
  ...IIR.map((f) => ({ value: f.key, label: f.label })),
  { value: 'remez', label: 'FIR, Parks–McClellan (61 taps)' },
]

export function ApplyFilterFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'ellip' as ApplyFamily,
    order: 4,
    cutoff: 40,
    zero: true as boolean,
    clean: true as boolean,
  })
  const { family, order, cutoff } = values
  const len = 600
  const sig = useMemo(() => {
    const tt = range(len).map((i) => i / FS)
    const clean = tt.map((s) => Math.sin(2 * Math.PI * 4 * s) + 0.5 * Math.sin(2 * Math.PI * 11 * s + 1))
    const w = noise('gallery-apply', len, 0.25)
    const x = tt.map((s, i) => (clean[i] ?? 0) + 0.6 * Math.sin(2 * Math.PI * 120 * s) + (w[i] ?? 0))
    return { t: tt, clean, x }
  }, [])
  const d = useMemo(
    () => design(family, { ...LOWPASS, order, rp: 1, rs: 50 }, 'lowpass', cutoff, 0),
    [family, order, cutoff],
  )
  const out = useMemo(() => {
    if (d.kind === 'fir') return { causal: toFlat(lfilter(d.b, [1], sig.x)), zero: toFlat(filtfilt(d.b, [1], sig.x)) }
    const sos = toSos(zpkSystem(d.zeros, d.poles, d.gain, { dt: 1 / FS }))
    return { causal: toFlat(sosfilt(sos, sig.x)), zero: toFlat(sosfiltfilt(sos, sig.x)) }
  }, [d, sig])
  const rmse = (y: number[]) => Math.sqrt(y.reduce((a, v, i) => a + (v - (sig.clean[i] ?? 0)) ** 2, 0) / len)
  // Delay of the causal output: the lag in samples maximising its correlation with the clean signal.
  const lag = useMemo(() => {
    let best = 0
    let bestV = Number.NEGATIVE_INFINITY
    for (let L = 0; L < 80; L++) {
      let s = 0
      for (let i = 0; i + L < len; i++) s += (sig.clean[i] ?? 0) * (out.causal[i + L] ?? 0)
      if (s > bestV) [bestV, best] = [s, L]
    }
    return best
  }, [sig, out])
  const resp = useMemo(() => responses(d), [d])
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '|H| (dB)', x: resp.f, y: resp.db, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [0, 300] },
        y: { label: 'gain (dB)', limits: [-80, 5] },
      }),
    [resp, t],
  )
  const buildSignals = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input', x: sig.t, y: sig.x, colour: t.muted, width: 1 },
            { name: 'lfilter (causal)', x: sig.t, y: out.causal, colour: t.tab1 },
            ...(values.zero ? [{ name: 'filtfilt (zero phase)', x: sig.t, y: out.zero, colour: t.tab2 }] : []),
            ...(values.clean ? [{ name: 'clean', x: sig.t, y: sig.clean, colour: t.fg, dash: 'dashed' as const }] : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time (s)', limits: [0, (len - 1) / FS] },
          y: { label: 'signal', limits: [-2.8, 2.8] },
        },
      ),
    [sig, out, values.zero, values.clean, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Causal filtering delays; zero-phase filtering does not"
      purpose="A causal filter delays each frequency by its group delay, so the output lags the clean signal; filtering forwards then backwards cancels the phase (squaring the magnitude) and lines the output up with the input."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · design" columns={2}>
            <Select label="family" value={family} options={APPLY_FAMILIES} onChange={(v) => set({ family: v })} />
            <NumberField
              label="order n (IIR)"
              value={order}
              onChange={(v) => set({ order: v })}
              min={1}
              max={8}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="reveal" columns={2}>
            <Toggle label="filtfilt (zero phase)" value={values.zero} onChange={(v) => set({ zero: v })} />
            <Toggle label="the clean signal" value={values.clean} onChange={(v) => set({ clean: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'causal lag', value: `${lag} samples = ${lag} ms` },
        { label: 'rms error, causal', value: fmt(rmse(out.causal), 3) },
        { label: 'rms error, filtfilt', value: fmt(rmse(out.zero), 3) },
      ]}
      caption="Input: 4 Hz and 11 Hz tones (the clean signal), a 120 Hz hum of amplitude 0.6 and white noise of sd 0.25, at 1 kHz. Drag the cutoff on the response panel. The causal output lags by roughly the passband group delay (largest for the elliptic and Chebyshev designs near their edge); filtfilt removes the lag at any order."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart
          aspect={720 / 180}
          narrowAspect={1.8}
          build={buildResponse}
          overlay={
            <DraggableLine
              axis="x"
              value={cutoff}
              onChange={(v) => set({ cutoff: v })}
              min={10}
              max={200}
              step={1}
              label="cutoff"
            />
          }
        />
        <ResponsiveChart aspect={720 / 290} narrowAspect={1.3} build={buildSignals} />
      </div>
    </FigureFrame>
  )
}
