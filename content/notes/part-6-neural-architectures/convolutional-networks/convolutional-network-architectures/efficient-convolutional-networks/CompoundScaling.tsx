import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { efficientnet, EFFICIENTNET_SCALES } from '../_shared/architectures.ts'
import { networkCost } from '../_shared/network-cost.ts'

const PHI_MAX = 6
const STEP = 0.25
const PHIS = Array.from({ length: PHI_MAX / STEP + 1 }, (_, i) => i * STEP)

type Point = {
  phi: number
  depth: number
  width: number
  resolution: number
  params: number
  macs: number
  layers: number
}

function scaled(depth: number, width: number, resolution: number, phi: number): Point {
  const r = Math.round(224 * resolution)
  const m = efficientnet(width, depth, r)
  const c = networkCost(m.stages, m.input)
  return { phi, depth, width, resolution: r, params: c.params / 1e6, macs: c.multiplies / 1e9, layers: c.depth }
}

/** Single-dimension paths: each doubles the multiply-adds per unit of φ by scaling one dimension alone. */
const COARSE = PHIS.filter((_, i) => i % 2 === 0)
const SINGLE = {
  depth: COARSE.map((p) => scaled(2 ** p, 1, 1, p)),
  width: COARSE.map((p) => scaled(1, 2 ** (p / 2), 1, p)),
  resolution: COARSE.map((p) => scaled(1, 1, 2 ** (p / 2), p)),
}
const OFFICIAL = Object.entries(EFFICIENTNET_SCALES).map(([name, [w, d, r]]) => {
  const m = efficientnet(w, d, r)
  const c = networkCost(m.stages, m.input)
  return { name, params: c.params / 1e6, macs: c.multiplies / 1e9 }
})

const xs = (path: Point[]) => path.map((p) => p.macs)
const ys = (path: Point[]) => path.map((p) => p.params)

/**
 * EfficientNet's compound scaling: depth α^φ, width β^φ and resolution γ^φ from the B0 baseline, against scaling one
 * dimension alone, each network counted layer by layer.
 */
export function CompoundScaling() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 1.2, beta: 1.1, gamma: 1.15, phi: 3 })
  const { alpha, beta, gamma } = values
  const compound = useMemo(() => PHIS.map((p) => scaled(alpha ** p, beta ** p, gamma ** p, p)), [alpha, beta, gamma])
  const index = Math.min(PHIS.length - 1, Math.max(0, Math.round(values.phi / STEP)))
  const at = compound[index] ?? compound[0]
  const product = alpha * beta ** 2 * gamma ** 2

  const nearest = (mx: number, py: number) => {
    let best = 0
    let bestD = Infinity
    compound.forEach((p, i) => {
      const d = Math.log(p.macs / mx) ** 2 + Math.log(p.params / py) ** 2
      if (d < bestD) {
        bestD = d
        best = i
      }
    })
    return PHIS[best] ?? 0
  }

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'deeper only', x: xs(SINGLE.depth), y: ys(SINGLE.depth), colour: t.tab0 },
            { name: 'wider only', x: xs(SINGLE.width), y: ys(SINGLE.width), colour: t.tab1 },
            { name: 'higher resolution only', x: xs(SINGLE.resolution), y: ys(SINGLE.resolution), colour: t.tab2 },
            { name: 'compound', x: xs(compound), y: ys(compound), colour: t.fg, markers: true },
          ]),
          points([
            {
              name: 'EfficientNet B0-B7',
              x: OFFICIAL.map((o) => o.macs),
              y: OFFICIAL.map((o) => o.params),
              labels: OFFICIAL.map((o) => o.name),
              colour: t.muted,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'multiply-adds per image (billions)', scale: 'log' },
          y: { label: 'parameters (millions)', scale: 'log' },
        },
      ),
    [compound, t],
  )
  const base = (key: 'alpha' | 'beta' | 'gamma', label: string, max: number) => (
    <NumberField label={label} value={values[key]} onChange={(v) => set({ [key]: v })} min={1} max={max} step={0.01} />
  )
  if (at === undefined) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Compound scaling from EfficientNet-B0"
      caption="Each curve starts at EfficientNet-B0 and scales it, network by network, from $\phi = 0$ to 6: deeper only (repeats $\times 2^\phi$), wider only (channels $\times 2^{\phi/2}$), higher resolution only (input side $\times 2^{\phi/2}$), and the compound rule ($\alpha^\phi, \beta^\phi, \gamma^\phi$), every point counted layer by layer. The single-dimension paths double the multiply-adds per unit of $\phi$ and spend them differently: resolution adds no parameters, while depth and width add parameters about in proportion to the cost. The compound path sits between them, because part of its budget goes to resolution. Grey points are the published B0 to B7. Drag the amber point along the compound curve to set $\phi$; change $\alpha$, $\beta$ and $\gamma$ to move the curve, and watch $\alpha \beta^2 \gamma^2$, the factor by which each unit of $\phi$ multiplies the cost."
      controls={
        <>
          {base('alpha', 'depth base $\\alpha$', 2)}
          {base('beta', 'width base $\\beta$', 1.6)}
          {base('gamma', 'resolution base $\\gamma$', 1.6)}
        </>
      }
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={350 / 340}
        build={build}
        overlay={
          <DraggablePoints
            points={[[at.macs, at.params]]}
            labels={[`φ = ${formatNumber(at.phi)}`]}
            colour={t.tab3}
            onChange={(pts) => {
              const p = pts[0]
              if (p && p[0] > 0 && p[1] > 0) set({ phi: nearest(p[0], p[1]) })
            }}
          />
        }
      />
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">{`at φ = ${formatNumber(at.phi)}`}</div>
          <Readouts
            items={[
              { label: 'depth $\\times \\alpha^\\phi$', value: formatNumber(at.depth) },
              { label: 'width $\\times \\beta^\\phi$', value: formatNumber(at.width) },
              { label: 'input side', value: `${at.resolution} px` },
              { label: 'weight layers', value: at.layers },
              { label: 'parameters', value: `${formatNumber(at.params)} M` },
              { label: 'multiply-adds', value: `${formatNumber(at.macs)} G` },
            ]}
          />
        </div>
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">rule</div>
          <Readouts
            items={[
              { label: '$\\alpha \\beta^2 \\gamma^2$', value: formatNumber(product) },
              {
                label: 'predicted cost, B0 $\\times (\\alpha \\beta^2 \\gamma^2)^\\phi$',
                value: `${formatNumber((compound[0]?.macs ?? 0) * product ** at.phi)} G`,
              },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
