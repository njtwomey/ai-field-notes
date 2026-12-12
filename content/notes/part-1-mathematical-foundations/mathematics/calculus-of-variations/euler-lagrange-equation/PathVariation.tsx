import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { simpson } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Functional = 'length' | 'energy'
type Direction = 'sine' | 'double' | 'bump' | 'endpoint'

/** Perturbations η and their derivatives. All but the last vanish at both ends, as the fixed end points require. */
const DIRECTIONS: Record<Direction, { label: string; eta: (x: number) => number; deta: (x: number) => number }> = {
  sine: { label: 'sin πx', eta: (x) => Math.sin(Math.PI * x), deta: (x) => Math.PI * Math.cos(Math.PI * x) },
  double: {
    label: 'sin 2πx',
    eta: (x) => Math.sin(2 * Math.PI * x),
    deta: (x) => 2 * Math.PI * Math.cos(2 * Math.PI * x),
  },
  bump: { label: '4x(1 − x)', eta: (x) => 4 * x * (1 - x), deta: (x) => 4 - 8 * x },
  endpoint: { label: 'x (moves the end)', eta: (x) => x, deta: () => 1 },
}

const INTEGRANDS: Record<Functional, (slope: number) => number> = {
  length: (s) => Math.sqrt(1 + s * s),
  energy: (s) => s * s,
}

const EPS = { min: -0.6, max: 0.6, step: 0.01 }
const GRID = toFlat(linspace(0, 1, 201))
const EPS_GRID = toFlat(linspace(EPS.min, EPS.max, 121))

/** J[x + εη] for the straight line y = x from (0, 0) to (1, 1), whose slope is 1. */
function value(functional: Functional, direction: Direction, eps: number): number {
  const { deta } = DIRECTIONS[direction]
  // Simpson's rule (omai-engine) on the fixed grid of 201 points.
  return item(
    simpson(
      GRID.map((x) => INTEGRANDS[functional](1 + eps * deta(x))),
      { dx: 1 / (GRID.length - 1) },
    ),
  )
}

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * The straight line from (0, 0) to (1, 1) and a perturbed path y = x + εη. Along any perturbation that keeps the end
 * points fixed, the functional has zero slope at ε = 0: the straight line is stationary.
 */
export function PathVariation() {
  const tokens = useTokens()
  const { values, set } = useParams({
    functional: 'length' as Functional,
    direction: 'sine' as Direction,
    eps: 0.3,
  })
  const { eps, functional, direction } = values
  const { eta } = DIRECTIONS[direction]

  const curve = useMemo(() => EPS_GRID.map((e) => value(functional, direction, e)), [functional, direction])
  const current = value(functional, direction, eps)
  const h = 1e-4
  const slopeAtZero = (value(functional, direction, h) - value(functional, direction, -h)) / (2 * h)

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'straight line', x: GRID, y: GRID, colour: tokens.tab0, dash: 'dashed' },
            { name: 'x + εη', x: GRID, y: GRID.map((x) => x + eps * eta(x)), colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [-0.6, 1.6] } },
      ),
    [eps, eta, tokens],
  )
  const epsRange = useHeldRange(niceRange(padRange(extentOf(EPS_GRID) ?? [EPS.min, EPS.max], 0.04)))
  const jRange = useHeldRange(niceRange(padRange(extentOf(curve) ?? [0, 1], 0.04)))
  const buildFunctional = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'J(ε)', x: EPS_GRID, y: curve, colour: tokens.tab0 }]),
          points([{ name: 'current ε', x: [eps], y: [current], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'ε', limits: epsRange }, y: { label: 'J(ε)', limits: jRange } },
      ),
    [curve, eps, current, epsRange, jRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Perturbing the shortest path"
      caption="Left: the straight line between the fixed end points and a perturbed path x + εη. Right: the functional along that family of paths. For every η that vanishes at both ends, J(ε) has zero slope at ε = 0, so the straight line is stationary, and here it is the minimum. Choose 'x (moves the end)' to see the slope at ε = 0 become nonzero: that perturbation leaves the admissible class, which is why the end-point terms matter. Drag the ε line or use the slider."
      controls={
        <>
          <Choice
            label="functional J"
            value={functional}
            onChange={(v) => set({ functional: v })}
            options={[
              { value: 'length', label: 'length ∫√(1 + y′²)' },
              { value: 'energy', label: 'energy ∫y′²' },
            ]}
            width="auto"
          />
          <Select
            label="perturbation η"
            value={direction}
            onChange={(v) => set({ direction: v })}
            options={(Object.keys(DIRECTIONS) as Direction[]).map((d) => ({ value: d, label: DIRECTIONS[d].label }))}
          />
          <NumberField
            label="ε"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={EPS.min}
            max={EPS.max}
            step={EPS.step}
          />
        </>
      }
      readouts={[
        { label: 'J(ε)', value: formatNumber(current) },
        { label: 'J(0), the straight line', value: formatNumber(value(functional, direction, 0)) },
        { label: 'dJ/dε at ε = 0', value: formatNumber(Math.abs(slopeAtZero) < 1e-9 ? 0 : slopeAtZero) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildPaths} />
        <ResponsiveChart
          aspect={1.2}
          build={buildFunctional}
          overlay={
            <DraggableLine
              axis="x"
              value={eps}
              onChange={(v) => set({ eps: v })}
              min={EPS.min}
              max={EPS.max}
              step={EPS.step}
              label="ε"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
