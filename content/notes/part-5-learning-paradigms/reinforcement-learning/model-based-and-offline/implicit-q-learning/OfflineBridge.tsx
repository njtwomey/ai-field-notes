import { useCallback, useMemo } from 'react'
import { fromAscii } from 'omai-engine/worlds'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SceneView,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { BRIDGE, DETOUR_RETURN, N_STATES, OPTIMAL_RETURN, offlineStudy } from '../_shared/offline-grid'

const WORLD = fromAscii(BRIDGE)
const TAUS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99]
const nearest = (x: number) =>
  TAUS.reduce((best, tau, i) => (Math.abs(tau - x) < Math.abs((TAUS[best] ?? 0) - x) ? i : best), 0)

/**
 * Tabular implicit Q-learning against behavioural cloning and naive offline value iteration on the same datasets from
 * a noisy behaviour policy: the return each learned policy gets, against the expectile τ, and the IQL policy at a
 * draggable τ.
 */
export function OfflineBridge() {
  const t = useTokens()
  const { values, set } = useParams({ q: 0.3, episodes: 100, datasets: 10, seed: 1, tauIndex: 7 })
  const { q, episodes, datasets, seed, tauIndex } = values
  const study = useMemo(() => offlineStudy(q, episodes, datasets, seed, TAUS), [q, episodes, datasets, seed])
  const tau = TAUS[tauIndex] ?? 0.95
  const scene = useMemo(() => {
    const policy = study.policies[tauIndex] ?? []
    const rows = Array.from({ length: N_STATES }, (_, s) =>
      (study.visits[s] ?? 0) > 0 ? [0, 1, 2, 3].map((a) => (policy[s] === a ? 1 : 0)) : [0, 0, 0, 0],
    )
    return worldView(WORLD, { policy: rows, path: study.paths[tauIndex] ?? [] })
  }, [study, tauIndex])

  const build = useCallback(
    (fig: Figure) => {
      const flat = (name: string, y: number, colour: string, dash?: 'dashed' | 'dotted') => ({
        name,
        x: [0.5, 1],
        y: [y, y],
        colour,
        width: 1.5,
        ...(dash ? { dash } : {}),
      })
      return cartesian(
        [
          lines([
            flat(`optimal (bridge, ${OPTIMAL_RETURN})`, OPTIMAL_RETURN, t.fg, 'dotted'),
            flat(`safe detour (${DETOUR_RETURN})`, DETOUR_RETURN, t.muted, 'dotted'),
            flat('behaviour policy (data)', study.behaviour, t.muted, 'dashed'),
            flat('behavioural cloning', study.bc, t.tab2),
            flat('naive offline value iteration', study.naive, t.tab3),
            { name: 'implicit Q-learning', x: TAUS, y: study.iql, colour: t.tab1, width: 2.5 },
          ]),
          points([{ x: [tau], y: [study.iql[tauIndex] ?? 0], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          title: `return of the learned policy, mean over ${datasets} datasets`,
          x: { label: 'expectile $\\tau$', limits: [0.5, 1] },
          y: { label: 'return from the start', limits: [-60, 0] },
        },
      )
    },
    [study, tau, tauIndex, datasets, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Offline learning on a bridge between traps"
      caption="Every step costs 1 and a trap (X) costs 50 and ends the episode, with at most 40 steps. From the start S, the bridge reaches the goal G in 8 steps; the detour round the top takes 14. The dataset is $N$ episodes of a behaviour policy that takes the optimal action with probability $q$ and a uniformly random action otherwise, so most of its episodes fall off the bridge. Three learners read the same data. Behavioural cloning copies the most frequent action in each cell. Naive offline value iteration solves the empirical model, in which an action the data never tried in a cell ends the episode with reward 0, an optimistic guess the planner then prefers. Tabular implicit Q-learning evaluates only actions in the data, fits $V(s)$ as the $\tau$-expectile of their Q-values, and acts by advantage-weighted regression with $\beta = 10$. Each learned policy is run once from the start. Left: its return against $\tau$, averaged over datasets. Right: the IQL policy and its path from the first dataset at the chosen $\tau$, with arrows only in cells the data visits. Drag the blue vertical line to choose $\tau$."
      controls={
        <>
          <NumberField
            label="behaviour quality $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.2, 0.3, 0.5]}
          />
          <NumberField
            label="episodes per dataset $N$"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={10}
            max={500}
            step={1}
            integer
            ladder={[50, 100, 300]}
          />
          <NumberField
            label="datasets averaged"
            value={datasets}
            onChange={(v) => set({ datasets: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 10, 20]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: '$\\tau$', value: String(tau) },
        { label: 'IQL return at $\\tau$', value: formatNumber(study.iql[tauIndex] ?? 0) },
        { label: 'behavioural cloning', value: formatNumber(study.bc) },
        { label: 'naive offline value iteration', value: formatNumber(study.naive) },
        { label: 'behaviour policy in the data', value: formatNumber(study.behaviour) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.3}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={tau}
              onChange={(x) => set({ tauIndex: nearest(x) })}
              min={0.5}
              max={0.99}
              label="expectile $\tau$"
            />
          }
        />
        <div role="img" aria-label={`The bridge gridworld with the implicit Q-learning policy at τ = ${tau}`}>
          <SceneView
            scene={scene}
            tones={{ path: 'tab1', policy: 'tab1' }}
            className="mx-auto h-auto w-full max-w-md"
          />
        </div>
      </div>
    </FigureFrame>
  )
}
