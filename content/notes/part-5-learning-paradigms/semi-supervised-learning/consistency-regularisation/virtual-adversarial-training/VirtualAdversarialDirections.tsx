import { useMemo } from 'react'
import { lines, vectorField, type FieldArrow, type Layer } from 'omai-render/charts'
import { DraggablePoints, FigureFrame, NumberField, Player, Toggle, useParams, useTokens } from 'omai-render/react'
import { BoundaryMap } from '../_shared/BoundaryMap'
import {
  circle,
  classifier,
  consistencyRun,
  field,
  moonsProblem,
  MOONS_BOX,
  MOONS_GRID,
  percent,
  type RunSetup,
} from '../_shared/consistency-runs'
import { useCheckpointPlayer, useSlicedRun } from '../_shared/figure-helpers'

const EVERY = 10

/**
 * Virtual adversarial training on two moons with eight labels: the adversarial perturbation of every unlabelled point
 * at a checkpoint, and the boundary it trains.
 */
export function VirtualAdversarialDirections() {
  const t = useTokens()
  const { values, set } = useParams({
    epsilon: 0.3,
    iterations: 1,
    entropy: false as boolean,
    weight: 1,
    steps: 400,
    rate: 0.01,
    seed: 2,
  })
  const { epsilon, iterations, entropy, weight, steps, rate, seed } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'vat', radius: epsilon, iterations, entropy },
      steps,
      rate,
      weight,
      weak: 0,
      strong: 0,
      seed,
      every: EVERY,
    }),
    [problem, epsilon, iterations, entropy, steps, rate, weight, seed],
  )
  const baselineSetup = useMemo<RunSetup>(
    () => ({ ...setup, method: { kind: 'supervised' }, every: steps }),
    [setup, steps],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const baseline = useSlicedRun(baselineSetup, consistencyRun)
  const base = baseline.done ? baseline.checkpoints[baseline.checkpoints.length - 1] : undefined
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])
  const values2 = useMemo(() => (cp ? field(net, cp.state.params, MOONS_GRID, 2) : null), [cp, net])

  const centre = problem.labelled[0]
  const layers = useMemo(() => {
    const out: Layer[] = []
    if (cp && cp.step > 0) {
      const r = cp.state.perturbation
      const arrows: FieldArrow[] = problem.unlabelled.map(([x, y], i) => ({
        from: [x, y],
        to: [x + r[2 * i], y + r[2 * i + 1]],
        magnitude: 1,
      }))
      out.push(vectorField(arrows, { colour: t.muted, head: 5, width: 1 }))
    }
    const rim = circle(centre, epsilon)
    out.push(lines([{ x: rim.x, y: rim.y, colour: t.fg, dash: 'dashed' }]))
    return out
  }, [cp, problem, centre, epsilon, t])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Virtual adversarial directions on two moons"
      caption={`Two moons with 8 labelled points (large marks) and 192 unlabelled ones; two hidden layers of 32 tanh units, trained full batch with Adam. At every step each unlabelled point x gets the perturbation r of length ε that most changes the network's predictive distribution, found by power iteration from a random direction with finite-difference length ξ = 10⁻⁶. The loss adds the mean KL divergence between the prediction at x (held fixed) and at x + r. The arrows show r at the player's checkpoint: they point across the boundary, where the prediction changes fastest. Drag the handle on the dashed circle around a labelled point to set ε. With 0 power iterations the direction stays random (random perturbation training); in two dimensions a random direction is rarely far from the adversarial one, so it trains almost as well here, and the difference grows with the input dimension.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="power iterations (0: random direction)"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={0}
            max={5}
            integer
            ladder={[0, 1, 2]}
            slider={false}
          />
          <Toggle label="add entropy minimisation" value={entropy} onChange={(v) => set({ entropy: v })} />
          <NumberField
            label="VAT weight"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={30}
            ladder={[0.3, 1, 3]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 400, 800]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'accuracy on unlabelled points', value: percent(cp?.accuracy) },
        { label: 'labelled points only, at the end', value: percent(base?.accuracy) },
        {
          label: 'mean KL at x + r',
          value: cp && Number.isFinite(cp.state.unsupervisedLoss) ? cp.state.unsupervisedLoss.toExponential(2) : '…',
        },
      ]}
    >
      <BoundaryMap
        problem={problem}
        grid={MOONS_GRID}
        box={MOONS_BOX}
        values={values2}
        stale={!cp}
        layers={layers}
        overlay={
          <DraggablePoints
            points={[[centre[0] + epsilon, centre[1]]]}
            labels={['ε']}
            colour={t.fg}
            onChange={(p) => {
              const q = p[0]
              if (!q) return
              const r = Math.hypot(q[0] - centre[0], q[1] - centre[1])
              set({ epsilon: Math.round(Math.min(0.8, Math.max(0.01, r)) * 100) / 100 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
