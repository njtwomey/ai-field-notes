import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { rotationCriterion } from 'omai-engine/decomposition'
import { factorRotationStudy, logLikelihoodAt, rotateTwo, type RotationData } from '../_shared/factor-rotation'

const DATA = [
  { value: 'mtcars', label: 'mtcars road tests (11 measurements, 32 cars)' },
  { value: 'blocks', label: 'two blocks of four variables (400 draws)' },
] as const
const VIEW: [number, number] = [-1.15, 1.15]
const REACH = 1.1
const RAD = Math.PI / 180
const SIDES = ['right', 'left', 'top', 'bottom'] as const
/** Angles of the criterion curve, in degrees: V(θ) repeats every 90°, so half a turn shows both orders of the factors. */
const GRID = Array.from({ length: 181 }, (_, i) => i)
const UNIT = {
  x: Array.from({ length: 121 }, (_, i) => Math.cos((2 * Math.PI * i) / 120)),
  y: Array.from({ length: 121 }, (_, i) => Math.sin((2 * Math.PI * i) / 120)),
}
const wrap = (deg: number, period: number) => ((deg % period) + period) % period

type Side = 'right' | 'left' | 'top' | 'bottom'
/** Pixels per unit of loading in a typical panel, and the size of a label character and line, for label placement. */
const PX = 120
const CHAR = 6.5
const LINE = 13
type Box = [number, number, number, number]
const overlap = (a: Box, b: Box) =>
  Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))

/**
 * A side of its dot for each variable's name: the outward side first, then the other side, above and below, taking the
 * first box that covers no other dot or placed name (the least covered one when every side is taken).
 */
function labelSides(xs: readonly number[], ys: readonly number[], names: readonly string[]): Side[] {
  const dots: Box[] = xs.map((x, i) => [x * PX - 4, ys[i]! * PX - 4, x * PX + 4, ys[i]! * PX + 4])
  const placed: Box[] = []
  return names.map((name, i) => {
    const X = xs[i]! * PX
    const Y = ys[i]! * PX
    const w = CHAR * name.length + 2
    const box: Record<Side, Box> = {
      right: [X + 5, Y - LINE / 2, X + 5 + w, Y + LINE / 2],
      left: [X - 5 - w, Y - LINE / 2, X - 5, Y + LINE / 2],
      top: [X - w / 2, Y + 5, X + w / 2, Y + 5 + LINE],
      bottom: [X - w / 2, Y - 5 - LINE, X + w / 2, Y - 5],
    }
    const order: Side[] = X >= 0 ? ['right', 'left', 'top', 'bottom'] : ['left', 'right', 'top', 'bottom']
    const cost = (s: Side) =>
      dots.reduce((a, d, j) => a + (j === i ? 0 : overlap(box[s], d)), 0) +
      placed.reduce((a, b) => a + overlap(box[s], b), 0)
    const side = order.find((s) => cost(s) === 0) ?? order.reduce((a, b) => (cost(b) < cost(a) ? b : a))
    placed.push(box[side])
    return side
  })
}
const axis = (deg: number) => {
  const c = Math.cos(deg * RAD) * REACH
  const s = Math.sin(deg * RAD) * REACH
  return { x: [-c, c], y: [-s, s] }
}

/**
 * Two-factor loadings of a factor-analysis fit in the plane of the factors, with the factor axes turned by a draggable
 * angle; the raw varimax criterion against the angle, with omai's varimax rotation marked; and the loadings on the
 * turned axes as bars. The log-likelihood is read at every angle to show that it does not change.
 */
export function VarimaxRotation() {
  const { values: fig, set } = useParams({ data: 'mtcars' as RotationData, theta: 0 })
  const t = useTokens()
  const theta = fig.theta

  const study = useMemo(() => {
    const s = factorRotationStudy(fig.data)
    return {
      ...s,
      starDeg: s.varimaxAngle / RAD,
      curve: GRID.map((deg) => rotationCriterion(rotateTwo(s.loadings, deg * RAD), 'varimax')),
      unrotated: rotationCriterion(s.loadings, 'varimax'),
      best: rotationCriterion(s.varimax, 'varimax'),
      likelihoodAtZero: logLikelihoodAt(s, 0),
      sides: labelSides(
        s.loadings.map((w) => w[0]!),
        s.loadings.map((w) => w[1]!),
        s.names,
      ),
    }
  }, [fig.data])
  const turned = useMemo(() => rotateTwo(study.loadings, theta * RAD), [study, theta])
  const criterion = rotationCriterion(turned, 'varimax')
  const likelihood = useMemo(() => logLikelihoodAt(study, theta * RAD), [study, theta])
  const tip: [number, number] = [Math.cos(theta * RAD), Math.sin(theta * RAD)]

  const buildPlane = useCallback(
    (f: Figure) => {
      const a1 = axis(theta)
      const a2 = axis(theta + 90)
      const v1 = axis(study.starDeg)
      const v2 = axis(study.starDeg + 90)
      return cartesian(
        [
          lines([
            { x: UNIT.x, y: UNIT.y, colour: t.muted, width: 1 },
            { name: 'varimax axes', x: v1.x, y: v1.y, colour: t.muted, dash: 'dashed', width: 1.5 },
            { x: v2.x, y: v2.y, colour: t.muted, dash: 'dashed', width: 1.5 },
            { name: 'factor 1 axis', x: a1.x, y: a1.y, colour: t.tab0, width: 2.5 },
            { name: 'factor 2 axis', x: a2.x, y: a2.y, colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'variables',
              x: study.loadings.map((w) => w[0]),
              y: study.loadings.map((w) => w[1]),
              colour: t.fg,
              size: 7,
            },
          ]),
          points(
            SIDES.flatMap((side) => {
              const idx = study.sides.flatMap((s, i) => (s === side ? [i] : []))
              return idx.length === 0
                ? []
                : [
                    {
                      x: idx.map((i) => study.loadings[i]![0]!),
                      y: idx.map((i) => study.loadings[i]![1]!),
                      labels: idx.map((i) => study.names[i]!),
                      labelPosition: side,
                      labelColour: t.fg,
                      symbol: 'none',
                    },
                  ]
            }),
          ),
          points(
            [a1, a2].map((a, k) => ({
              x: [a.x[1]!],
              y: [a.y[1]!],
              labels: [`factor ${k + 1}`],
              symbol: 'none',
              // Toward the centre when the end is on the right, so the name stays inside the panel.
              labelPosition: (a.x[1]! > 0.2 ? 'left' : 'right') as Side,
              labelOffset: [0, -12] as [number, number],
              labelColour: t.fg,
            })),
          ),
        ],
        {
          figure: f,
          aspect: 'equal',
          title: 'Loadings in the plane of the two factors',
          x: { label: 'loading on fitted factor 1', limits: VIEW },
          y: { label: 'loading on fitted factor 2', limits: VIEW },
        },
      )
    },
    [study, theta, t],
  )

  const buildCriterion = useCallback(
    (f: Figure) => {
      const top = Math.max(...study.curve) * 1.15
      const stars = [study.starDeg, study.starDeg + 90]
      return cartesian(
        [
          lines([
            { name: 'varimax criterion $V(\\theta)$', x: GRID, y: study.curve, colour: t.tab0, width: 2 },
            {
              name: 'varimax rotation (engine)',
              x: [stars[0], stars[0]],
              y: [0, top],
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
            { x: [stars[1], stars[1]], y: [0, top], colour: t.muted, dash: 'dashed', width: 1.5 },
          ]),
          points([
            {
              name: 'current angle',
              x: [wrap(theta, 180)],
              y: [criterion],
              colour: t.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        {
          figure: f,
          title: 'Varimax criterion against the angle',
          x: {
            label: 'angle of the factor axes $\\theta$ (degrees, mod 180)',
            limits: [0, 180],
            ticks: { interval: 45 },
          },
          y: { label: '$V(\\theta)$', limits: [0, top] },
        },
      )
    },
    [study, theta, criterion, t],
  )

  const buildBars = useCallback(
    (f: Figure) =>
      cartesian(
        [
          bars(study.names, [
            { name: 'factor 1', values: turned.map((w) => w[0]), colour: t.tab0 },
            { name: 'factor 2', values: turned.map((w) => w[1]), colour: t.tab1 },
          ]),
        ],
        {
          figure: f,
          title: 'Loadings on the turned axes',
          x: { label: 'variable' },
          y: { label: 'loading', limits: [-1.05, 1.05] },
        },
      ),
    [study, turned, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rotating the loadings of a two-factor fit"
      caption={`Each dot is a variable at its two loadings as the fit returns them (axes at $\\theta = 0$), on standardised data, so every dot lies inside the unit circle. Drag the blue handle on the circle, or type $\\theta$, to turn the factor axes; the bars below are the loadings on the turned axes (blue for factor 1, orange for factor 2). The right panel is the raw varimax criterion against the angle, with the current angle as an ink diamond: its maxima, 90° apart, are the axes of omai's varimax rotation (grey, dashed). The log-likelihood readout is the same at every angle, so the data cannot choose a rotation. On mtcars the unrotated first factor loads between 0.51 and 0.96 in absolute value on every measurement; varimax turns the axes by 46.5° and raises $V$ from 0.102 to 0.166, separating a transmission factor (am, gear, drat, wt) from an engine factor (hp, qsec, vs, carb). The block data are 400 draws from two factors with four variables each.`}
      controls={
        <>
          <Select label="data" width="auto" value={fig.data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="axis angle $\theta$ (degrees)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={0}
            max={360}
            step={0.5}
            ladder={[0, Math.round(study.starDeg * 10) / 10, 90]}
          />
        </>
      }
      readouts={[
        { label: '$\\theta$', value: `${theta.toFixed(1)}°` },
        { label: '$V(\\theta)$', value: criterion.toFixed(3) },
        { label: '$V$ at $\\theta = 0$', value: study.unrotated.toFixed(3) },
        { label: `varimax: $\\theta^*$ = ${study.starDeg.toFixed(1)}°`, value: `V = ${study.best.toFixed(3)}` },
        { label: 'log-likelihood per row at $\\theta$', value: likelihood.toFixed(4) },
        { label: 'at $\\theta = 0$', value: study.likelihoodAtZero.toFixed(4) },
      ]}
    >
      <div className="grid gap-3 sm:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[tip]}
              labels={['factor 1 axis']}
              colour={t.tab0}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ theta: Math.round(wrap(Math.atan2(p[1], p[0]) / RAD, 360) * 2) / 2 })
              }}
            />
          }
        />
        <ResponsiveChart square build={buildCriterion} />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildBars} />
    </FigureFrame>
  )
}
