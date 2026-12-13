import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const ROUNDS = 30
const ETA = 0.1
const C1 = 0
const C2 = 1
const A1 = 1

/**
 * FedAvg on two equally weighted clients with quadratic losses a_k/2 (w − c_k)². Each round, each client runs s steps of
 * gradient descent from the server model and the server averages the results. With s = 1 this is gradient descent on
 * the global loss; with more local steps the fixed point drifts from the global optimum towards the mean of the
 * clients' own optima.
 */
export function ClientDrift() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 10, a2: 3 })
  const { steps, a2 } = values

  const { path, fixed } = useMemo(() => {
    const r1 = (1 - ETA * A1) ** steps
    const r2 = (1 - ETA * a2) ** steps
    const local = (w: number, c: number, r: number) => c + r * (w - c)
    const ws = [-1]
    for (let round = 0; round < ROUNDS; round++) {
      const w = ws[ws.length - 1]
      ws.push(0.5 * local(w, C1, r1) + 0.5 * local(w, C2, r2))
    }
    return { path: ws, fixed: ((1 - r1) * C1 + (1 - r2) * C2) / (1 - r1 + (1 - r2)) }
  }, [steps, a2])
  const optimum = (A1 * C1 + a2 * C2) / (A1 + a2)
  const rounds = path.map((_, i) => i)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'global optimum', x: [0, ROUNDS], y: [optimum, optimum], dash: 'dashed', colour: t.fg },
            { name: 'server model', x: rounds, y: path, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'communication round', limits: [0, ROUNDS] },
          y: { label: 'server parameter $w$', limits: [-1, 1] },
        },
      ),
    [optimum, rounds, path, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Client drift in federated averaging"
      purpose="Change the number of local steps and the second client's curvature to see federated averaging settle away from the global optimum."
      caption="Two clients with equal weight hold quadratic losses with optima at 0 and 1 and curvatures 1 and $a_2$. Each round, both run $s$ local gradient steps with step size 0.1 from the server model, and the server averages. With one local step FedAvg is gradient descent on the global loss and converges to the dashed global optimum. With more local steps it converges faster but to the wrong point, pulled towards 0.5, the plain average of the clients' optima."
      controls={
        <>
          <NumberField
            label="local steps $s$"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="curvature of client 2, $a_2$"
            value={a2}
            onChange={(v) => set({ a2: v })}
            min={0.5}
            max={5}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'global optimum', value: formatNumber(optimum) },
        { label: 'FedAvg fixed point', value: formatNumber(fixed) },
        { label: 'gap', value: formatNumber(fixed - optimum) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
