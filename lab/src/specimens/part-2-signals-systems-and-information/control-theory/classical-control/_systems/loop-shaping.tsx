/**
 * "Root locus, Bode and Nyquist": one open loop K·L(s) given by draggable poles and zeros, read three ways at once:
 * the root locus with the closed-loop poles at K, the Bode plot with its margins, and the Nyquist plot with its
 * encirclements of −1 (omai-engine/systems `zpk`, `rootLocus`, `bode`, `stabilityMargins`, `nyquist`, `routh`,
 * `phaseCrossoverFrequencies`).
 */
import { useCallback, useMemo, useState } from 'react'
import {
  bode,
  nyquist,
  phaseCrossoverFrequencies,
  poles,
  rootLocus,
  routh,
  stabilityMargins,
  toTf,
  zpk,
} from 'omai-engine/systems'
import { imag, real, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  alongAxis,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '∞')
type C = { re: number; im: number }
type LoopName = 'third' | 'resonant' | 'unstable'

const LOOPS: Record<LoopName, { label: string; p: C[]; z: C[]; logK: number }> = {
  third: {
    label: '1/(s(s + 1)(s + 2))',
    p: [
      { re: 0, im: 0 },
      { re: -1, im: 0 },
      { re: -2, im: 0 },
    ],
    z: [],
    logK: 0.3,
  },
  resonant: {
    label: '(s + 3)/(s(s² + 0.4s + 4))',
    p: [
      { re: 0, im: 0 },
      { re: -0.2, im: 1.99 },
      { re: -0.2, im: -1.99 },
    ],
    z: [{ re: -3, im: 0 }],
    logK: 0,
  },
  unstable: {
    label: '(s + 2)/((s − 1)(s + 4))',
    p: [
      { re: 1, im: 0 },
      { re: -4, im: 0 },
    ],
    z: [{ re: -2, im: 0 }],
    logK: 0.5,
  },
}
const LOOP_OPTIONS = (Object.keys(LOOPS) as LoopName[]).map((value) => ({ value, label: LOOPS[value].label }))
const W = Array.from({ length: 500 }, (_, i) => 10 ** (-2 + (4 * i) / 499))
const W_RANGE: [number, number] = [W[0] ?? 0.01, W[W.length - 1] ?? 100]
/** The gains the locus is drawn at: 0, then 300 log-spaced from 10⁻³ to 10⁵. */
const LOCUS_GAINS = [0, ...Array.from({ length: 300 }, (_, i) => 10 ** (-3 + (8 * i) / 299))]
const parts = (cs: readonly C[]) => ({ re: cs.map((c) => c.re), im: cs.map((c) => c.im) })
const formatPole = (re: number, im: number) =>
  `${fmt(re)}${Math.abs(im) > 1e-9 ? `${im < 0 ? '−' : '+'}${fmt(Math.abs(im))}i` : ''}`

export function LoopShapingSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ loop: 'third' as LoopName, logK: LOOPS.third.logK })
  const key = values.loop
  const K = 10 ** values.logK
  const [edit, setEdit] = useState<{ key: string; p: C[]; z: C[] } | null>(null)
  const pz = useMemo(() => (edit && edit.key === key ? edit : { key, p: LOOPS[key].p, z: LOOPS[key].z }), [edit, key])
  const move = (which: 'z' | 'p', i: number, [x, y]: readonly [number, number]) => {
    const list = (which === 'z' ? pz.z : pz.p).map((c) => ({ ...c }))
    const r0 = list[i]
    if (!r0) return
    if (Math.abs(r0.im) < 1e-9) list[i] = { re: x, im: 0 }
    else {
      const j = list.findIndex((c, k) => k !== i && Math.abs(c.re - r0.re) < 1e-9 && Math.abs(c.im + r0.im) < 1e-9)
      const im = Math.max(0.05, Math.abs(y))
      list[i] = { re: x, im }
      if (j >= 0) list[j] = { re: x, im: -im }
    }
    setEdit({ key, p: which === 'p' ? list : pz.p, z: which === 'z' ? list : pz.z })
  }
  const L1 = useMemo(() => zpk(parts(pz.z), parts(pz.p), 1), [pz])
  const LK = useMemo(() => zpk(parts(pz.z), parts(pz.p), K), [pz, K])
  const locus = useMemo(() => rootLocus(L1, LOCUS_GAINS), [L1])
  const atK = useMemo(() => {
    const r = rootLocus(L1, [K]).roots[0] ?? { re: [], im: [] }
    return r.re.map((re, j) => ({ re, im: r.im[j] ?? 0 }))
  }, [L1, K])
  // The locus meets the imaginary axis where K·L(iω) = −1: at the real values L(iω) < 0, K = −1/L(iω).
  const crossings = useMemo(
    () =>
      phaseCrossoverFrequencies(L1)
        .gains.filter((g) => g < 0)
        .map((g) => -1 / g),
    [L1],
  )
  const b = useMemo(() => bode(LK, W), [LK])
  const m = useMemo(() => stabilityMargins(LK), [LK])
  const ny = useMemo(() => {
    const r = nyquist(LK)
    const re = toFlat(real(r.h))
    const im = toFlat(imag(r.h))
    const clip = (v: number) => Math.max(-12, Math.min(12, v))
    // The contour for ω ≥ 0 and its mirror image for ω ≤ 0.
    const P = poles(LK).re.filter((v) => v > 1e-12).length
    const N = r.count === 0 ? 0 : r.count
    return {
      x: [...re.map(clip), ...[...re].reverse().map(clip)],
      y: [...im.map(clip), ...[...im].reverse().map((v) => clip(-v))],
      openLoopUnstable: P,
      encirclements: N,
      closedLoopUnstable: N + P,
    }
  }, [LK])
  const test = useMemo(() => {
    // The closed-loop characteristic polynomial den + K·num.
    const t = toTf(L1)
    const num = toFlat(t.num)
    const den = toFlat(t.den)
    return routh(den.map((d, i) => d + K * (num[i - (den.length - num.length)] ?? 0)))
  }, [L1, K])
  const branches = useMemo(() => {
    const n = locus.roots[0]?.re.length ?? 0
    return Array.from({ length: n }, (_, j) => ({
      x: locus.roots.map((r) => r.re[j] ?? Number.NaN),
      y: locus.roots.map((r) => r.im[j] ?? Number.NaN),
    }))
  }, [locus])
  const asym = useMemo(() => {
    const c = locus.asymptotes.centroid
    return {
      x: locus.asymptotes.angles.flatMap((a) => [c, c + 8 * Math.cos(a), Number.NaN]),
      y: locus.asymptotes.angles.flatMap((a) => [0, 8 * Math.sin(a), Number.NaN]),
    }
  }, [locus])
  const db = useMemo(() => toFlat(b.mag), [b])
  const ph = useMemo(() => toFlat(b.phase), [b])
  const phRange = useHeldRange(padRange(extentOf([...ph, -180]) ?? [-270, 0], 0.05), key)
  const draggable = (which: 'z' | 'p') =>
    (which === 'z' ? pz.z : pz.p).map((c, i) => ({ c, i })).filter(({ c }) => c.im >= -1e-9)
  const dragP = draggable('p')
  const dragZ = draggable('z')
  const stable = test.stable
  const gainMarginDb = 20 * Math.log10(m.gm)

  const buildLocus = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [0] }, { colour: tk.muted, dash: 'solid' }),
          lines([
            ...branches.map((br, j) => ({
              name: j === 0 ? 'locus, K from 0 to ∞' : undefined,
              x: br.x,
              y: br.y,
              colour: tk.muted,
              width: 1.5,
            })),
            { name: 'asymptotes', x: asym.x, y: asym.y, colour: tk.muted, width: 1, dash: 'dashed' as const },
          ]),
          points([
            {
              name: 'open-loop poles',
              x: pz.p.map((c) => c.re),
              y: pz.p.map((c) => c.im),
              colour: tk.tab0,
              symbol: 'cross',
              size: 11,
            },
            ...(pz.z.length > 0
              ? [
                  {
                    name: 'open-loop zeros',
                    x: pz.z.map((c) => c.re),
                    y: pz.z.map((c) => c.im),
                    colour: tk.tab1,
                    symbol: 'emptyCircle',
                    size: 9,
                  },
                ]
              : []),
            {
              name: 'closed-loop poles at K',
              x: atK.map((c) => c.re),
              y: atK.map((c) => c.im),
              colour: tk.fg,
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'root locus',
          x: { label: 'Re s', limits: [-6, 2.5] },
          y: { label: 'Im s', limits: [-4, 4] },
        },
      ),
    [branches, asym, pz, atK, tk],
  )
  const buildMag = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [0] }, { colour: tk.muted, dash: 'solid' }),
          ...(Number.isFinite(m.wpc) ? [referenceLines({ x: [m.wpc] }, { colour: tk.muted, dash: 'dashed' })] : []),
          lines([{ name: '|KL| (dB)', x: W, y: db, colour: tk.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'ω (rad/s)', scale: 'log', limits: W_RANGE },
          y: { label: '|KL| (dB)', limits: [-80, 60] },
          legend: false,
        },
      ),
    [db, m.wpc, tk],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [-180] }, { colour: tk.muted, dash: 'solid' }),
          ...(Number.isFinite(m.wgc) ? [referenceLines({ x: [m.wgc] }, { colour: tk.muted, dash: 'dashed' })] : []),
          lines([{ name: '∠KL (°)', x: W, y: ph, colour: tk.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'ω (rad/s)', scale: 'log', limits: W_RANGE },
          y: { label: '∠KL (°)', limits: phRange },
          legend: false,
        },
      ),
    [ph, m.wgc, phRange, tk],
  )
  const buildNyquist = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'KL along the contour', x: ny.x, y: ny.y, colour: tk.tab0 }]),
          points([{ name: '−1', x: [-1], y: [0], colour: tk.danger, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'Nyquist',
          x: { label: 'Re KL(iω)', limits: [-4, 2] },
          y: { label: 'Im KL(iω)', limits: [-3, 3] },
        },
      ),
    [ny, tk],
  )
  const onDrag = (which: 'z' | 'p', list: { c: C; i: number }[]) => (next: readonly (readonly [number, number])[]) => {
    next.forEach((q, j) => {
      const d = list[j]
      if (d && (q[0] !== d.c.re || q[1] !== d.c.im)) move(which, d.i, q)
    })
  }
  const constrainFor = (list: { c: C }[]) => (j: number) =>
    Math.abs(list[j]?.c.im ?? 0) < 1e-9 ? alongAxis('x', 0) : inBox([-6, 2.5], [0.05, 4])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Root locus, Bode and Nyquist"
      purpose="Three readings of one feedback loop: where the closed-loop poles sit as the gain grows, how much gain and phase the open loop has to spare, and how many times its Nyquist plot circles −1. All three agree on stability."
      controls={
        <ControlPanel title="1 · open loop" columns={2}>
          <Select
            label="L(s) to start from"
            value={key}
            options={LOOP_OPTIONS}
            onChange={(v) => set({ loop: v, logK: LOOPS[v].logK })}
          />
          <NumberField
            label="log₁₀ gain K"
            value={values.logK}
            onChange={(v) => set({ logK: v })}
            min={-2}
            max={2.5}
            step={0.02}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'K', value: fmt(K) },
        { label: 'closed-loop poles', value: atK.map((c) => formatPole(c.re, c.im)).join(', ') },
        { label: 'Routh: right-half-plane poles', value: test.signChanges },
        { label: 'verdict', value: stable ? 'stable' : 'unstable' },
        { label: 'open-loop unstable P', value: ny.openLoopUnstable },
        { label: 'clockwise encirclements N', value: ny.encirclements },
        { label: 'closed-loop unstable Z = N + P', value: ny.closedLoopUnstable },
        { label: 'gain margin', value: `${fmt(gainMarginDb)} dB` },
        { label: 'phase margin', value: `${fmt(m.pm)}°` },
        { label: 'crossing gains', value: crossings.map(fmt).join(', ') || 'none' },
      ]}
      caption="Drag any open-loop pole (cross, square handle) or zero (circle, round handle) in the upper half-plane of the root-locus panel; its conjugate follows and real ones slide along the axis. The grey curves are the root locus for K from 0 to ∞, dashed rays its asymptotes; the ink dots are the closed-loop poles at the gain K in the controls. The Bode panels show K·L(iω) with 0 dB and −180° marked; the Nyquist panel shows K·L along the indented contour (clipped to ±12) and the critical point −1. A closed-loop pole crossing into the right half-plane on the locus is the gain at which the Bode margins reach zero and the Nyquist plot first passes through −1. Changing the starting loop restores its poles and zeros."
    >
      <div className="grid gap-2 md:grid-cols-[1.1fr_1fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={0.85}
          build={buildLocus}
          overlay={
            <>
              <DraggablePoints
                points={dragP.map(({ c }): [number, number] => [c.re, c.im])}
                onChange={onDrag('p', dragP)}
                constrainEach={constrainFor(dragP)}
                shape="square"
                colour={tk.fg}
              />
              {dragZ.length > 0 && (
                <DraggablePoints
                  points={dragZ.map(({ c }): [number, number] => [c.re, c.im])}
                  onChange={onDrag('z', dragZ)}
                  constrainEach={constrainFor(dragZ)}
                  shape="circle"
                  colour={tk.fg}
                />
              )}
            </>
          }
        />
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 150}
            narrowAspect={1.6}
            build={buildMag}
            group="loop-bode"
          />
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 150}
            narrowAspect={1.6}
            build={buildPhase}
            group="loop-bode"
          />
        </div>
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={0.8} build={buildNyquist} />
      </div>
    </FigureFrame>
  )
}
