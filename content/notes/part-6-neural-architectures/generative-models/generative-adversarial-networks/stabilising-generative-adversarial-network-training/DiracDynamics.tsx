import { useCallback, useMemo } from 'react'
import { cartesian, fieldArrows, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type DiracGame, diracGan, diracGradients, type DiracOrder } from 'omai-engine/nn'
import { toFlat } from 'omai-engine/tensor'
import { pathTo, useTracePlayback } from '@/components/widgets/trace-playback'

/** The generator's objective. */
type DiracObjective = 'non-saturating' | 'minimax'

const BOX = 2
const snap = (v: number) => Number((Math.round(Math.min(BOX - 0.1, Math.max(-BOX + 0.1, v)) / 0.05) * 0.05).toFixed(2))

const ORDERS: { value: DiracOrder; label: string }[] = [
  { value: 'simultaneous', label: 'simultaneous' },
  { value: 'alternating', label: 'alternating (D first)' },
]
const OBJECTIVES: { value: DiracObjective; label: string }[] = [
  { value: 'non-saturating', label: 'non-saturating' },
  { value: 'minimax', label: 'minimax' },
]

/**
 * Spectral radius of the linearised step at the equilibrium. Near (0, 0) the field is v = J (theta, psi) with
 * J = [[0, 1/2], [-1/2, -gamma]]; a simultaneous step is I + eta J, an alternating step updates psi first and then
 * theta with the new psi.
 */
function stepRadius(rate: number, gamma: number, order: DiracOrder): number {
  const a = 0.5 * rate
  // Simultaneous: [[1, a], [-a, 1 - rate gamma]]. Alternating: psi' = -a theta + (1 - rate gamma) psi, theta' = theta + a psi'.
  const m =
    order === 'simultaneous' ? [1, a, -a, 1 - rate * gamma] : [1 - a * a, a * (1 - rate * gamma), -a, 1 - rate * gamma]
  const tr = m[0]! + m[3]!
  const det = m[0]! * m[3]! - m[1]! * m[2]!
  const disc = (tr * tr) / 4 - det
  if (disc >= 0) return Math.max(Math.abs(tr / 2 + Math.sqrt(disc)), Math.abs(tr / 2 - Math.sqrt(disc)))
  return Math.sqrt(det)
}

/** Gradient dynamics of the Dirac GAN with a draggable start, the update order, the objective and an R1 penalty. */
export function DiracDynamics() {
  const t = useTokens()
  const { values, set } = useParams({
    theta0: 1,
    psi0: 0,
    objective: 'non-saturating' as DiracObjective,
    order: 'simultaneous' as DiracOrder,
    gamma: 0,
    rate: 0.2,
    steps: 300,
  })
  const game: DiracGame = useMemo(
    () => ({ objective: values.objective, r1: values.gamma }),
    [values.objective, values.gamma],
  )
  // Gradient steps from the dragged start; a diverging run stops once it has left the plotted box far behind.
  const path = useMemo(() => {
    const run = diracGan({
      ...game,
      rate: values.rate,
      order: values.order,
      start: [values.theta0, values.psi0],
      steps: values.steps,
    })
    return { theta: Array.from(toFlat(run.theta), Number), psi: Array.from(toFlat(run.psi), Number) }
  }, [game, values.rate, values.order, values.theta0, values.psi0, values.steps])
  const arrows = useMemo(
    () =>
      fieldArrows(
        (theta, psi) => {
          const [gt, gp] = diracGradients(theta, psi, game)
          return [-gt, -gp] as const
        },
        { x: [-BOX, BOX], y: [-BOX, BOX], n: 15 },
      ),
    [game],
  )
  const last = path.theta.length - 1
  // Play the steps from the start; a new start, game, order, rate or length returns to step 0.
  const { playback, index: k, frac, sampleAt } = useTracePlayback(path.theta.length, path)
  const shown = useMemo(() => ({ theta: pathTo(path.theta, k, frac), psi: pathTo(path.psi, k, frac) }), [path, k, frac])
  const distance = Math.hypot(path.theta[last] ?? 0, path.psi[last] ?? 0)
  const radius = stepRadius(values.rate, values.gamma, values.order)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          vectorField(arrows, { colour: t.muted, width: 1, head: 5 }),
          lines([
            { x: path.theta, y: path.psi, colour: t.tab0, width: 1, opacity: 0.3 },
            { name: 'trajectory', x: shown.theta, y: shown.psi, colour: t.tab0, width: 1.5 },
          ]),
          points([
            { name: 'equilibrium (0, 0)', x: [0], y: [0], colour: t.fg, symbol: 'diamond', size: 10 },
            { name: 'current step', x: shown.theta.slice(-1), y: shown.psi.slice(-1), colour: t.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'generator $\\theta$', limits: [-BOX, BOX] },
          y: { label: 'discriminator $\\psi$', limits: [-BOX, BOX] },
        },
      ),
    [arrows, path, shown, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Dirac GAN: gradient dynamics around the equilibrium"
      controls={
        <>
          <Choice
            label="update order"
            value={values.order}
            options={ORDERS}
            onChange={(v) => set({ order: v })}
            width="auto"
          />
          <Choice
            label="generator loss"
            value={values.objective}
            options={OBJECTIVES}
            onChange={(v) => set({ objective: v })}
            width="auto"
          />
          <NumberField
            label="R1 weight $\gamma$"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={5}
            step={0.05}
            ladder={[0, 0.3, 1]}
          />
          <NumberField
            label="learning rate $\eta$"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={1.5}
            step={0.01}
            ladder={[0.05, 0.2, 0.5]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={3000}
            step={1}
            integer
            ladder={[50, 300, 1000]}
          />
          <Player controller={playback} stamp={(f) => `step ${Math.floor(sampleAt(f))}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'start $(\\theta, \\psi)$', value: `(${formatNumber(values.theta0)}, ${formatNumber(values.psi0)})` },
        { label: 'distance to (0, 0) at the end', value: formatNumber(distance) },
        { label: 'growth factor per step near (0, 0)', value: formatNumber(radius) },
      ]}
      caption="Data sit at the single point 0, the generator outputs the point $\theta$ and the discriminator is $D(x) = \psi x$. Grey arrows show the direction both players move (minus each one's own gradient); the blue line is the trajectory of gradient steps from the start, which can be dragged; play to watch the steps unfold, with the orange dot at the current step over the full trajectory drawn faint; the ink diamond is the equilibrium. Without R1, simultaneous steps spiral away from the equilibrium near it (the growth factor exceeds 1), and alternating steps circle it (factor 1). The R1 penalty $\gamma\psi^2/2$ damps the discriminator and the trajectory spirals into (0, 0)."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[values.theta0, values.psi0]]}
              constrain={inBox([-BOX + 0.1, BOX - 0.1], [-BOX + 0.1, BOX - 0.1])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ theta0: snap(p[0]), psi0: snap(p[1]) })
              }}
              colour={t.tab0}
              labels={['start of the trajectory']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
