import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { linspace, toFlat } from 'omai-engine/tensor'
import { pathTo, useTracePlayback } from '@/components/widgets/trace-playback'
import { decades } from '../_shared/heldAxes'
import { SURFACES, type SurfaceId, type Vec } from '../_shared/optimisers'
import { runSignFamily, SIGN_FAMILY } from '../_shared/sign-optimisers'

const GRID = 81
const FLOOR = 1e-12
const SURFACE_OPTIONS = SURFACES.map((s) => ({ value: s.id, label: s.label }))
const COLOURS = ['tab0', 'tab1', 'tab2', 'tab3'] as const
const clamp = (v: number, [lo, hi]: Vec) => Math.round(Math.min(Math.max(v, lo), hi) * 100) / 100

/** SGD with momentum and Adam against signum and Lion on the two-parameter test surfaces. */
export function SignDescent() {
  const t = useTokens()
  const { values, set } = useParams({
    surface: 'valley' as SurfaceId,
    signRate: 0.1,
    steps: 150,
    decay: true as boolean,
    start: SURFACES[0].start as Vec,
  })
  const { signRate, steps, decay, start } = values
  const surface = SURFACES.find((s) => s.id === values.surface) ?? SURFACES[0]

  const field = useMemo(() => {
    const x = toFlat(linspace(surface.xRange[0], surface.xRange[1], GRID))
    const y = toFlat(linspace(surface.yRange[0], surface.yRange[1], GRID))
    const z = y.map((yv) => x.map((xv) => Math.log10(surface.f([xv, yv]).loss + 0.01)))
    return heatmap(z, { x, y, ramp: palette.sequential, label: '$\\log_{10}(L + 0.01)$' })
  }, [surface])

  // SGD with momentum and Adam keep the step sizes the optimiser comparison uses on each surface.
  const runs = useMemo(
    () =>
      SIGN_FAMILY.map((o) => {
        const lr = o.sign ? signRate : o.id === 'momentum' ? surface.eta : surface.alpha
        return { ...o, lr, run: runSignFamily(surface.f, start, o.id, lr, steps, decay) }
      }),
    [surface, start, signRate, steps, decay],
  )
  const curves = useMemo(() => runs.map((r) => r.run.losses.map((l) => Math.max(l, FLOOR))), [runs])
  const stepRange = useHeldRange([0, Math.max(1, steps)])
  const lossRange = useHeldRange(decades(curves.flat()))
  // Play the four runs step by step; a new surface, start, step size, length or schedule returns to step 0.
  const { playback, index: k, frac, sampleAt } = useTracePlayback(steps + 1, runs)
  const coords = useMemo(
    () => runs.map((r) => ({ x: r.run.path.map((p) => p[0]), y: r.run.path.map((p) => p[1]) })),
    [runs],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          field,
          lines([
            ...coords.map((c, i) => ({ x: c.x, y: c.y, colour: t[COLOURS[i]], width: 1, opacity: 0.25 })),
            ...runs.map((r, i) => ({
              name: r.label,
              x: pathTo(coords[i].x, k, frac),
              y: pathTo(coords[i].y, k, frac),
              colour: t[COLOURS[i]],
              width: r.sign ? 1.5 : 2,
            })),
          ]),
          points(
            coords.map((c, i) => ({
              x: pathTo(c.x, k, frac).slice(-1),
              y: pathTo(c.y, k, frac).slice(-1),
              colour: t[COLOURS[i]],
              size: 7,
            })),
          ),
          points([
            {
              name: 'minimum',
              x: [surface.minimum[0]],
              y: [surface.minimum[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: surface.xRange },
          y: { label: '$y$', limits: surface.yRange },
        },
      ),
    [field, runs, coords, k, frac, surface, t],
  )

  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...curves.map((c, i) => ({
              x: c.map((_, j) => j),
              y: c,
              colour: t[COLOURS[i]],
              width: 1,
              opacity: 0.25,
            })),
            ...runs.map((r, i) => ({
              name: r.label,
              x: curves[i].slice(0, k + 1).map((_, j) => j),
              y: curves[i].slice(0, k + 1),
              colour: t[COLOURS[i]],
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: stepRange },
          y: { label: 'loss $L$', scale: 'log', limits: lossRange },
        },
      ),
    [runs, curves, k, stepRange, lossRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sign-based optimisers on three surfaces"
      caption="Left: $\log_{10}(L + 0.01)$ over the two parameters, with each optimiser's path from the same start; drag the pink start point to move it. Right: the loss per step on a log scale. Signum (sign of a momentum with $\beta = 0.9$) and Lion ($\beta_1 = 0.9$, $\beta_2 = 0.99$) move every coordinate by exactly the step size $\eta$ each step, so their paths run at 45° to the axes and, with a constant $\eta$, end in an oscillation of size $\eta$ around the minimum. A cosine decay of $\eta$ to zero over the run shrinks that oscillation. SGD with momentum ($\beta = 0.9$) and Adam keep the step sizes of the optimiser comparison for each surface. Sign updates depend on the coordinate axes: on the rotated valley the axes of curvature lie along the diagonals, the directions every sign step takes. Play to watch the four runs step by step (dots mark the current parameters, over the full paths drawn faint)."
      controls={
        <>
          <Select
            label="surface"
            value={values.surface}
            options={SURFACE_OPTIONS}
            onChange={(v) => {
              const s = SURFACES.find((q) => q.id === v) ?? SURFACES[0]
              set({ surface: v, start: s.start })
            }}
          />
          <NumberField
            label="sign step size $\eta$"
            value={signRate}
            onChange={(v) => set({ signRate: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.01, 0.03, 0.1, 0.3]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 150, 300, 600]}
          />
          <Toggle label="cosine decay of every step size" value={decay} onChange={(v) => set({ decay: v })} />
          <Player controller={playback} stamp={(f) => `step ${Math.floor(sampleAt(f))}`} />
        </>
      }
      playback={playback}
      readouts={runs.map((r) => ({
        label: `${r.label} final loss`,
        value: r.run.diverged ? 'diverged' : formatNumber(r.run.losses[r.run.losses.length - 1]),
      }))}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={4 / 3}
          build={buildPaths}
          overlay={
            <DraggablePoints
              points={[start]}
              labels={['start']}
              colour={t.tab4}
              constrain={inBox(surface.xRange, surface.yRange)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ start: [clamp(p[0], surface.xRange), clamp(p[1], surface.yRange)] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={4 / 3} build={buildLosses} />
      </div>
    </FigureFrame>
  )
}
