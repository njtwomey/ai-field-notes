import { useMemo } from 'react'
import { lines } from 'omai-render/charts'
import { DraggablePoints, FigureFrame, NumberField, Player, useParams, useTokens, Select } from 'omai-render/react'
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

type Method = 'pi-model' | 'temporal-ensembling' | 'supervised'
const METHODS: { value: Method; label: string }[] = [
  { value: 'pi-model', label: '$\\Pi$-model' },
  { value: 'temporal-ensembling', label: 'temporal ensembling' },
  { value: 'supervised', label: 'labelled points only' },
]

const EVERY = 10

/**
 * Two moons with four labels per class: a network trained with the Π-model or temporal ensembling against the same
 * network trained on the labelled points alone, with the perturbation radius set by dragging a circle.
 */
export function ConsistencyBoundary() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'pi-model' as Method,
    sigma: 0.1,
    weight: 10,
    steps: 600,
    rate: 0.01,
    seed: 2,
  })
  const { method, sigma, weight, steps, rate, seed } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: method },
      steps,
      rate,
      weight,
      rampUp: Math.round(steps / 3),
      weak: sigma,
      strong: sigma,
      seed,
      every: EVERY,
    }),
    [problem, method, steps, rate, weight, sigma, seed],
  )
  const baselineSetup = useMemo<RunSetup>(
    () => ({ ...setup, method: { kind: 'supervised' }, weak: 0, strong: 0, every: steps }),
    [setup, steps],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const baseline = useSlicedRun(baselineSetup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])
  const field2 = useMemo(() => (cp ? field(net, cp.state.params, MOONS_GRID, 2) : null), [cp, net])
  const base = baseline.done ? baseline.checkpoints[baseline.checkpoints.length - 1] : undefined

  // The perturbation disc is drawn around the first labelled point; its handle sits on the rim.
  const centre = problem.labelled[0]
  const layers = useMemo(() => {
    const rim = circle(centre, sigma)
    return [lines([{ x: rim.x, y: rim.y, colour: t.fg, dash: 'dashed' }])]
  }, [centre, sigma, t])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Consistency regularisation on two moons"
      caption={`Two moons, 200 points with Gaussian noise of sd 0.1, of which 8 are labelled (large marks, 4 per class) and 192 are not (small grey marks). The network has two hidden layers of 32 tanh units and is trained full batch with Adam. The background is the network's probability of the inner moon minus $\\tfrac{1}{2}$; the ink curve is its decision boundary. The $\\Pi$-model adds $\\lambda$ times the mean squared difference between the softmax outputs on two copies of each unlabelled point, each jittered by Gaussian noise of sd $\\sigma$; temporal ensembling compares one jittered copy with the running average of the point's past outputs. $\\lambda$ ramps up over the first third of training. Drag the handle on the dashed circle to set $\\sigma$ (the circle has radius $\\sigma$). With $\\sigma = 0$ the $\\Pi$-model's two passes coincide, its consistency term is zero and the run matches the labelled-only network; at $\\sigma = 0.4$ the jittered copies of one moon reach the other and the gain shrinks or reverses.`}
      playback={playback}
      controls={
        <>
          <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="consistency weight $\lambda$"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={100}
            ladder={[1, 10, 30]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[200, 600, 1200]}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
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
          label: 'consistency loss',
          value: cp && Number.isFinite(cp.state.unsupervisedLoss) ? cp.state.unsupervisedLoss.toExponential(2) : '…',
        },
      ]}
    >
      <BoundaryMap
        problem={problem}
        grid={MOONS_GRID}
        box={MOONS_BOX}
        values={field2}
        stale={!cp}
        layers={layers}
        overlay={
          <DraggablePoints
            points={[[centre[0] + sigma, centre[1]]]}
            labels={['σ']}
            colour={t.tab0}
            onChange={(p) => {
              const q = p[0]
              if (!q) return
              const r = Math.hypot(q[0] - centre[0], q[1] - centre[1])
              set({ sigma: Math.round(Math.min(0.5, r) * 100) / 100 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
