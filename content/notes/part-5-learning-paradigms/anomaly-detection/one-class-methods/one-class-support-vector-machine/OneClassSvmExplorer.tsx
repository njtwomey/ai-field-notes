import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { decision, makeData, trainOcSvm, type Point, type Shape } from './ocsvm'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'blob', label: 'one blob' },
  { value: 'blobs', label: 'two blobs' },
  { value: 'ring', label: 'ring' },
  { value: 'banana', label: 'banana' },
]
const LIM = 4
const AXIS = toFlat(linspace(-LIM, LIM, 49))
// A training point counts as outside the region when f is below this; points on the hyperplane sit within the solver
// tolerance (about 1e-7) of zero.
const OUTSIDE = -1e-6
const STEP = 0.05
const snap = (v: number) => Number((Math.round(Math.min(LIM, Math.max(-LIM, v)) / STEP) * STEP).toFixed(2))

const fmt = (v: number) => v.toFixed(2)

/** A one-class SVM with the Gaussian kernel, solved in the browser, with its ν-property read off the fit. */
export function OneClassSvmExplorer() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    shape: 'blob' as Shape,
    nu: 0.1,
    logGamma: Math.log10(0.5),
    seed: 1,
    px: 2.5,
    py: -2.5,
  })
  const gamma = 10 ** values.logGamma

  const x = useMemo(() => {
    const s = new Generator(keyFromPath(0, values.seed))
    return makeData(values.shape, { uniform: () => item(s.uniform([])), normal: () => item(s.normal([])) })
  }, [values.shape, values.seed])
  const r = useMemo(() => {
    const fit = trainOcSvm(x, values.nu, gamma)
    const z = AXIS.map((v) => AXIS.map((u) => decision(fit, x, gamma, [u, v])))
    const top = Math.max(...z.flat().map(Math.abs))
    // 0: inside, α = 0. 1: support vector on the hyperplane, 0 < α < C. 2: support vector at the bound, α = C.
    const kind = fit.alpha.map((a) => (a >= fit.C * (1 - 1e-9) ? 2 : a > 1e-9 ? 1 : 0))
    return {
      fit,
      z,
      top,
      kind,
      outside: fit.f.filter((f) => f < OUTSIDE).length,
      sv: kind.filter((k) => k > 0).length,
      bound: kind.filter((k) => k === 2).length,
    }
  }, [x, values.nu, gamma])

  // The decision surface and its zero line are redrawn only when the fit changes, not while the probe is dragged.
  const surface = useMemo(
    () => [
      heatmap(r.z, {
        x: AXIS,
        y: AXIS,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
        centre: 0,
        range: [-r.top, r.top],
        label: '$f(\\mathbf{x})$',
      }),
      // f = 0 is the colour scale's light midpoint in both themes, so the line is dark in both (ink is white in dark).
      contours(r.z, {
        x: AXIS,
        y: AXIS,
        levels: [0],
        colour: '#0b0b0b',
        width: 2,
        labels: false,
        name: 'boundary $f = 0$',
      }),
    ],
    [r, mode],
  )

  const build = useCallback(
    (fig: Figure) => {
      const group = (k: number) => ({
        x: x.filter((_, i) => r.kind[i] === k).map((p) => p[0]),
        y: x.filter((_, i) => r.kind[i] === k).map((p) => p[1]),
      })
      return cartesian(
        [
          ...surface,
          points([
            { name: 'inside ($\\alpha = 0$)', ...group(0), colour: t.tab0, symbol: 'circle' },
            { name: 'on the boundary ($0 < \\alpha < C$)', ...group(1), colour: t.tab1, symbol: 'rect' },
            { name: 'at the bound ($\\alpha = C$)', ...group(2), colour: t.tab2, symbol: 'triangle' },
          ]),
          points([{ x: [values.px], y: [values.py], symbol: 'none', labels: ['probe'], labelOffset: [8, -10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-LIM, LIM] },
          y: { label: '$x_2$', limits: [-LIM, LIM] },
        },
      )
    },
    [surface, x, r, values.px, values.py, t],
  )

  const probe: Point = [values.px, values.py]
  const score = decision(r.fit, x, gamma, probe)
  const n = x.length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The one-class SVM and its $\nu$-property"
      caption="The colour is the decision function $f(\mathbf{x}) = \sum_i \alpha_i k(\mathbf{x}_i, \mathbf{x}) - \rho$ of a one-class SVM with the Gaussian kernel, fitted to 110 points of the chosen shape and 6 points scattered uniformly. Red is inside the estimated region, blue outside, and the black line is the boundary $f = 0$. Circles (blue) have $\alpha = 0$. Squares (orange) are support vectors on the boundary. Triangles (green) are support vectors at the bound $\alpha = C = 1/(\nu n)$, which include every training point outside. Drag the amber probe to read its score. The readout checks the $\nu$-property: the fraction outside never exceeds $\nu$, and the fraction of support vectors never falls below it. A large $\gamma$ wraps the region tightly around small groups of points; a small $\gamma$ gives one smooth, convex-looking region."
      controls={
        <>
          <Select label="data" value={values.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <NumberField
            label="ν"
            value={values.nu}
            onChange={(v) => set({ nu: v })}
            min={0.02}
            max={0.5}
            step={0.01}
            format={fmt}
          />
          <NumberField
            label="kernel width γ"
            value={gamma}
            onChange={(v) => set({ logGamma: Math.log10(v) })}
            min={10 ** -1.3}
            max={10}
            log
            format={(v) => formatNumber(v)}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'outside ≤ ν ≤ support vectors',
          value: `${fmt(r.outside / n)} ≤ ${fmt(values.nu)} ≤ ${fmt(r.sv / n)}`,
        },
        { label: 'support vectors', value: `${r.sv} of ${n} (${r.bound} at C)` },
        { label: 'ρ', value: formatNumber(r.fit.rho) },
        { label: 'probe f(x)', value: `${formatNumber(score)} (${score >= 0 ? 'normal' : 'anomaly'})` },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[probe]}
              constrain={inBox([-LIM, LIM], [-LIM, LIM])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: snap(p[0]), py: snap(p[1]) })
              }}
              colour={t.tab3}
              labels={['probe']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
