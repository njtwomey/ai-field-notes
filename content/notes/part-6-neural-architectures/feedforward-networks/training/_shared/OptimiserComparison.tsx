import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import palette from '@design/palette.json'
import { linspace, toFlat } from 'omai-engine/tensor'
import { decades } from './heldAxes'
import {
  BETA,
  CORE_OPTIMISERS,
  KAPPA,
  OPTIMISERS,
  SURFACES,
  optimise,
  stepsTo,
  type OptimiserId,
  type SurfaceId,
  type Vec,
} from './optimisers'

const GRID = 81
const TOL = 1e-3
/**
 * Losses below this are round-off at a minimum: they are left out (a gap in the curve) rather than drawn along the
 * bottom of the log axis, where they read as a loss that stopped falling.
 */
const FLOOR = 1e-12

type Props = {
  /** Optimisers switched on at first render; the others can be switched on by the reader. */
  initial?: OptimiserId[]
  /** The optimisers the reader can switch on (default the six core ones: SGD to Adam). */
  offered?: OptimiserId[]
  initialSurface?: SurfaceId
}

/** One surface's own settings: each surface opens at its own step sizes and start, and keeps them when revisited. */
type Settings = { eta: number; alpha: number; x0: number; y0: number }

const SURFACE_OPTIONS: { value: SurfaceId; label: string }[] = SURFACES.map((s) => ({ value: s.id, label: s.label }))

const clamp = (v: number, [lo, hi]: Vec) => Math.round(Math.min(Math.max(v, lo), hi) * 100) / 100

const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

export function OptimiserComparison({
  initial = ['sgd', 'nesterov', 'adam'],
  offered = CORE_OPTIMISERS,
  initialSurface = 'valley',
}: Props) {
  const tokens = useTokens()
  const { values, set } = useParams({ surface: initialSurface as SurfaceId, steps: 150, beta: BETA })
  const [settings, setSettings] = useState<Record<SurfaceId, Settings>>(() => {
    const out = {} as Record<SurfaceId, Settings>
    for (const s of SURFACES) out[s.id] = { eta: s.eta, alpha: s.alpha, x0: s.start[0], y0: s.start[1] }
    return out
  })
  const [shownIds, setShownIds] = useState<Record<OptimiserId, boolean>>(() => {
    const out = {} as Record<OptimiserId, boolean>
    for (const o of OPTIMISERS) out[o.id] = initial.includes(o.id)
    return out
  })
  const offeredKey = offered.join(',')
  const isOffered = useMemo(() => new Set(offeredKey.split(',')), [offeredKey])
  const surface = SURFACES.find((s) => s.id === values.surface) ?? SURFACES[0]
  const { eta, alpha, x0, y0 } = settings[surface.id]
  const steps = values.steps
  const update = (patch: Partial<Settings>) =>
    setSettings((prev) => ({ ...prev, [surface.id]: { ...prev[surface.id], ...patch } }))
  const start = useMemo<Vec>(() => [x0, y0], [x0, y0])

  const field = useMemo(() => {
    const x = toFlat(linspace(surface.xRange[0], surface.xRange[1], GRID))
    const y = toFlat(linspace(surface.yRange[0], surface.yRange[1], GRID))
    const z = y.map((yv) => x.map((xv) => Math.log10(surface.f([xv, yv]).loss + 0.01)))
    return heatmap(z, { x, y, ramp: palette.sequential, label: '$\\log_{10}(L + 0.01)$' })
  }, [surface])

  const runs = useMemo(
    () =>
      OPTIMISERS.map((o) =>
        shownIds[o.id] && isOffered.has(o.id)
          ? optimise(surface.f, start, o.id, o.adaptive ? alpha : eta, steps, values.beta)
          : undefined,
      ),
    [surface, start, eta, alpha, steps, values.beta, shownIds, isOffered],
  )

  const curves = useMemo(
    () =>
      OPTIMISERS.flatMap((o, i) => {
        const run = runs[i]
        if (!run) return []
        return [{ name: o.label, slot: (i + 1) % 8, run, y: run.losses.map((l) => (l >= FLOOR ? l : Number.NaN)) }]
      }),
    [runs],
  )
  const stepRange = useHeldRange([0, Math.max(1, ...curves.map((c) => c.y.length - 1))])
  const lossRange = useHeldRange(decades(curves.flatMap((c) => c.y)))

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          field,
          lines(
            curves.map((c) => ({
              name: c.name,
              x: c.run.path.map((p) => p[0]),
              y: c.run.path.map((p) => p[1]),
              colour: slotColour(tokens, c.slot),
            })),
          ),
          points([{ name: 'minimum', x: [surface.minimum[0]], y: [surface.minimum[1]], colour: tokens.fg }]),
          points([
            { x: [x0], y: [y0], symbol: 'none', labels: ['start'], labelOffset: [6, -10], labelColour: tokens.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: surface.xRange },
          y: { label: '$y$', limits: surface.yRange },
        },
      ),
    [field, curves, surface, x0, y0, tokens],
  )

  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            curves.map((c) => ({ name: c.name, x: c.y.map((_, t) => t), y: c.y, colour: slotColour(tokens, c.slot) })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: stepRange },
          // A label every two decades (a log axis's interval is in decades), so the 10⁻³ threshold can be read.
          y: { label: 'loss $L$', scale: 'log', limits: lossRange, ticks: { interval: 2 } },
        },
      ),
    [curves, stepRange, lossRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Optimisers on three surfaces"
      caption={`Left: $\\log_{10}(L + 0.01)$ over the parameters, with each optimiser's path from the same start; drag the blue start point to move it. Right: the loss per step on a log scale; losses below $10^{-12}$, round-off at the minimum, leave a gap. The valley is $L = \\tfrac{1}{2}(x^2 + ${KAPPA} y^2)$, with condition number ${KAPPA}; the rotated valley is the same function turned by 45°, so its axes of curvature are no longer the coordinate axes. Every optimiser is the engine's update rule. SGD, momentum and Nesterov share the step size $\\eta$, and momentum and Nesterov the coefficient $\\beta$ (Nesterov in the form PyTorch uses, which tracks the look-ahead point); AdaGrad, RMSProp ($\\rho = 0.9$) and Adam ($\\beta_1 = 0.9$, $\\beta_2 = 0.999$)${isOffered.has('amsgrad') || isOffered.has('nadam') ? ', with its variants AMSGrad and NAdam,' : ''} share the step size $\\alpha$. Rotation leaves the SGD family unchanged and slows the per-coordinate methods.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select
              label="surface"
              value={values.surface}
              options={SURFACE_OPTIONS}
              onChange={(v) => set({ surface: v })}
            />
            <NumberField
              label="SGD-family step size $\eta$"
              value={eta}
              onChange={(v) => update({ eta: v })}
              min={1e-3}
              max={0.3}
              log
              ladder={[0.001, 0.003, 0.01, 0.03, 0.1, 0.3]}
            />
            <NumberField
              label="momentum $\beta$"
              value={values.beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={0.99}
              step={0.01}
              ladder={[0, 0.5, 0.9, 0.95, 0.99]}
            />
            <NumberField
              label="adaptive step size $\alpha$"
              value={alpha}
              onChange={(v) => update({ alpha: v })}
              min={3e-3}
              max={1}
              log
              ladder={[0.003, 0.01, 0.03, 0.1, 0.3, 1]}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={20}
              max={400}
              integer
              ladder={[50, 150, 400]}
            />
          </div>
          <ControlPanel title="optimisers" columns={6} collapsible={false}>
            {OPTIMISERS.filter((o) => isOffered.has(o.id)).map((o) => (
              <Toggle
                key={o.id}
                label={o.label}
                value={shownIds[o.id]}
                onChange={(on) => setShownIds((prev) => ({ ...prev, [o.id]: on }))}
              />
            ))}
          </ControlPanel>
        </div>
      }
      readouts={OPTIMISERS.flatMap((o, i) => {
        const run = runs[i]
        if (!run) return []
        const hit = stepsTo(run.losses, TOL)
        const value = run.diverged ? 'diverged' : hit === undefined ? `> ${steps}` : String(hit)
        return [{ label: `${o.label}: steps to L < 10⁻³`, value }]
      })}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={350 / 340}
          build={buildPaths}
          overlay={
            <DraggablePoints
              points={[start]}
              labels={['start']}
              colour={tokens.tab0}
              constrain={inBox(surface.xRange, surface.yRange)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) update({ x0: clamp(p[0], surface.xRange), y0: clamp(p[1], surface.yRange) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildLosses} />
      </div>
    </FigureFrame>
  )
}
