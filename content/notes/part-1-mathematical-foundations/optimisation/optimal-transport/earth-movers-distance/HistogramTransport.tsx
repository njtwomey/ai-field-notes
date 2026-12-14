import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { cartesian, type FieldArrow, heatmap, histogram, lines, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { alongAxis, DraggablePoints, FigureFrame, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { jsDiv, klDiv, monotonePlan, normalise, tvDist } from '../_shared/ot'

const N = 8
const BINS = Array.from({ length: N }, (_, i) => i + 1)
const MAX_H = 0.45
const Y_RANGE: [number, number] = [-0.5, 0.5]
const X_RANGE: [number, number] = [0, N + 1]
const CDF_X: [number, number] = [0, N + 1]

const PRESETS = {
  overlapping: {
    a: [0.05, 0.2, 0.3, 0.25, 0.1, 0.05, 0.03, 0.02],
    b: [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.2, 0.1],
  },
  near: { a: [0.3, 0.3, 0, 0, 0, 0, 0, 0], b: [0, 0, 0.3, 0.3, 0, 0, 0, 0] },
  far: { a: [0.3, 0.3, 0, 0, 0, 0, 0, 0], b: [0, 0, 0, 0, 0, 0, 0.3, 0.3] },
}

const clamp = (v: number) => Math.min(Math.max(v, 0), MAX_H)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '∞')

/** CDF as a step function that jumps at each bin centre k by that bin's mass. */
function steps(values: number[]) {
  const x: number[] = [CDF_X[0], 1]
  const y: number[] = [0, 0]
  values.forEach((v, k) => {
    x.push(k + 1, k + 2)
    y.push(v, v)
  })
  x[x.length - 1] = CDF_X[1]
  return { x, y }
}

/** Bars 0.8 wide centred on the bins. */
const EDGES = BINS.flatMap((k) => [k - 0.4, k + 0.4])

/**
 * Two histograms on eight bins. Bars are draggable; the optimal plan for the cost |i - j| is the monotone coupling,
 * drawn as arrows and as a matrix. The EMD equals the area between the two CDFs.
 */
export function HistogramTransport() {
  const tokens = useTokens()
  const [a, setA] = useState(PRESETS.overlapping.a)
  const [b, setB] = useState(PRESETS.overlapping.b)

  const r = useMemo(() => {
    const safeA = a.some((v) => v > 0) ? a : a.map(() => 1)
    const safeB = b.some((v) => v > 0) ? b : b.map(() => 1)
    const p = normalise(safeA)
    const q = normalise(safeB)
    const plan = monotonePlan(p, q)
    const emd = plan.reduce((s, e) => s + e.mass * Math.abs(e.i - e.j), 0)
    const z = BINS.map((_, i) => BINS.map((_, j) => plan.find((e) => e.i === i && e.j === j)?.mass ?? 0))
    const moved = plan.reduce((s, e) => s + (e.i === e.j ? 0 : e.mass), 0)
    const vectors = plan
      .filter((e) => e.i !== e.j && e.mass > 0.005)
      .map((e): FieldArrow => ({ from: [e.i + 1, a[e.i] / 2], to: [e.j + 1, -b[e.j] / 2], magnitude: 1 }))
    let fa = 0
    let fb = 0
    const cdfA: number[] = []
    const cdfB: number[] = []
    const gap: number[] = []
    p.forEach((v, k) => {
      fa += v
      fb += q[k]
      cdfA.push(fa)
      cdfB.push(fb)
      gap.push(Math.abs(fa - fb))
    })
    return { p, q, z, emd, moved, vectors, cdfA, cdfB, gap }
  }, [a, b])

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(BINS, { bins: EDGES, weights: a, name: '$a$ (source)', colour: tokens.tab0, opacity: 1 }),
          histogram(BINS, {
            bins: EDGES,
            weights: b.map((v) => -v),
            name: '$b$ (target, drawn downwards)',
            colour: tokens.tab1,
            opacity: 1,
          }),
          vectorField(r.vectors, { colour: tokens.fg, head: 8, width: 1.5 }),
        ],
        { figure: fig, x: { label: 'bin', limits: X_RANGE }, y: { label: 'mass', limits: Y_RANGE } },
      ),
    [a, b, r, tokens],
  )

  const plan = useMemo(
    () =>
      heatmap(r.z, {
        x: BINS,
        y: BINS,
        smooth: 'cells',
        range: [0, 0.3],
        ramp: palette.sequential,
        label: 'mass $P_{ij}$',
      }),
    [r],
  )
  const buildPlan = useCallback(
    (fig: Figure) => cartesian([plan], { figure: fig, x: { label: 'target bin $j$' }, y: { label: 'source bin $i$' } }),
    [plan],
  )

  const buildCdfs = useCallback(
    (fig: Figure) => {
      const sa = steps(r.cdfA)
      const sb = steps(r.cdfB)
      const sg = steps(r.gap)
      return cartesian(
        [
          lines([
            { name: '$|A - B|$ (area = EMD)', ...sg, colour: tokens.muted, area: true },
            { name: 'CDF of $a$', ...sa, colour: tokens.tab0 },
            { name: 'CDF of $b$', ...sb, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'bin', limits: CDF_X }, y: { label: 'cumulative mass', limits: [0, 1.05] } },
      )
    },
    [r, tokens],
  )

  // One handle per bar: the top of each bar of a, then the bottom of each bar of b, each moving only up and down.
  const handles = [
    ...BINS.map((x, i): [number, number] => [x, a[i]]),
    ...BINS.map((x, i): [number, number] => [x, -b[i]]),
  ]
  const preset = (key: keyof typeof PRESETS) => () => {
    setA(PRESETS[key].a)
    setB(PRESETS[key].b)
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Moving one histogram onto another"
      caption="Drag the top of any bar of $a$, or the bottom of any bar of $b$, to change its mass. Each histogram is rescaled to total mass 1. Arrows show mass that moves between bins, from the middle of a source bar to the middle of a target bar; the matrix shows how much. The EMD is the shaded area between the two CDFs. With the disjoint presets, total variation and Jensen–Shannon stay at their maxima while the EMD grows with the gap."
      controls={
        <>
          <Button variant="outline" size="sm" onClick={preset('overlapping')}>
            Overlapping
          </Button>
          <Button variant="outline" size="sm" onClick={preset('near')}>
            Disjoint, near
          </Button>
          <Button variant="outline" size="sm" onClick={preset('far')}>
            Disjoint, far
          </Button>
        </>
      }
      readouts={[
        { label: 'EMD (bins)', value: formatNumber(r.emd) },
        { label: 'mass moved', value: formatNumber(r.moved) },
        { label: 'TV', value: formatNumber(tvDist(r.p, r.q)) },
        { label: 'JS (nats, max 0.693)', value: formatNumber(jsDiv(r.p, r.q)) },
        { label: '$\\mathrm{KL}(a \\,\\|\\, b)$', value: fmt(klDiv(r.p, r.q)) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={2.4}
          narrowAspect={1.4}
          build={buildBars}
          overlay={
            <DraggablePoints
              points={handles}
              constrainEach={(i) => alongAxis('y', BINS[i % N])}
              onChange={(pts) => {
                setA(pts.slice(0, N).map((p) => clamp(p[1])))
                setB(pts.slice(N).map((p) => clamp(-p[1])))
              }}
              colour={tokens.tab2}
              labels={[...BINS.map((x) => `a${x}`), ...BINS.map((x) => `b${x}`)]}
            />
          }
        />
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.3} build={buildPlan} />
          <ResponsiveChart aspect={1.3} build={buildCdfs} />
        </div>
      </div>
    </FigureFrame>
  )
}
