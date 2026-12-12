import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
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
/** Angles of the criterion curve, in degrees: V(θ) repeats every 90°, so half a turn shows both orders of the factors. */
const GRID = Array.from({ length: 181 }, (_, i) => i)
const UNIT = {
  x: Array.from({ length: 121 }, (_, i) => Math.cos((2 * Math.PI * i) / 120)),
  y: Array.from({ length: 121 }, (_, i) => Math.sin((2 * Math.PI * i) / 120)),
}
const wrap = (deg: number, period: number) => ((deg % period) + period) % period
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
              labels: study.names,
              labelOffset: [6, -8],
              labelColour: t.fg,
              colour: t.fg,
              size: 7,
            },
          ]),
          points([
            {
              x: [a1.x[1], a2.x[1]],
              y: [a1.y[1], a2.y[1]],
              labels: ['factor 1', 'factor 2'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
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
            { name: 'varimax criterion V(θ)', x: GRID, y: study.curve, colour: t.tab0, width: 2 },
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
          x: { label: 'angle of the factor axes θ (degrees, mod 180)', limits: [0, 180], ticks: { interval: 45 } },
          y: { label: 'V(θ)', limits: [0, top] },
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
      caption={`Each dot is a variable at its two loadings as the fit returns them (axes at θ = 0), on standardised data, so every dot lies inside the unit circle. Drag the blue handle on the circle, or type θ, to turn the factor axes; the bars are the loadings on the turned axes. The right panel is the raw varimax criterion against the angle: its maxima, 90° apart, are the axes of omai's varimax rotation (dashed). The log-likelihood readout is the same at every angle, so the data cannot choose a rotation. On mtcars the unrotated first factor loads between 0.51 and 0.96 in absolute value on every measurement; varimax turns the axes by 46.5° and raises V from 0.102 to 0.166, separating a transmission factor (am, gear, drat, wt) from an engine factor (hp, qsec, vs, carb). The block data are 400 draws from two factors with four variables each.`}
      controls={
        <>
          <Select label="data" value={fig.data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="axis angle θ (degrees)"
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
        { label: 'θ', value: `${theta.toFixed(1)}°` },
        { label: 'V(θ)', value: criterion.toFixed(3) },
        { label: 'V at θ = 0', value: study.unrotated.toFixed(3) },
        { label: `varimax: θ* = ${study.starDeg.toFixed(1)}°`, value: `V = ${study.best.toFixed(3)}` },
        { label: 'log-likelihood per row at θ', value: likelihood.toFixed(4) },
        { label: 'at θ = 0', value: study.likelihoodAtZero.toFixed(4) },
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
