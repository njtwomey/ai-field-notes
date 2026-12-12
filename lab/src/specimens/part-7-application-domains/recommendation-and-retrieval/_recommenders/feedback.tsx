/**
 * Showcase: the feedback loop. Four policies are retrained on the clicks their own slates produced, round by round, in
 * the worker (./recsys.ts `feedbackLoop`, composed from omai-engine calls); users click with the true probabilities of
 * the implicit-feedback taste model. The page draws the exposure Gini coefficient and the expected click-through per
 * round, and the cumulative exposure share of the most-exposed items at the end of the run.
 */
import { useCallback, useEffect } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import type { FeedbackInput, FeedbackPolicy, FeedbackRun } from './recsys'
import { TrainBar, useTrainedRun } from './train'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const POLICIES: { policy: FeedbackPolicy; name: string }[] = [
  { policy: 'popularity', name: 'popularity' },
  { policy: 'matrix-factorisation', name: 'implicit ALS' },
  { policy: 'random', name: 'random slates' },
  { policy: 'oracle', name: 'oracle (true probabilities)' },
]

export function FeedbackLoopShowcase() {
  const t = useTokens()
  const { values, set } = useParams({ users: 60, items: 80, seed: 1, rounds: 30, slate: 5, exploration: 0 })
  const settings: FeedbackInput = values
  const trained = useTrainedRun<FeedbackInput, FeedbackRun>(
    settings,
    (s) => ({ task: 'feedback', input: s }),
    'simulating',
  )
  const snap = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  const rounds = snap ? snap.rounds + 1 : 1
  const playback = usePlayback(rounds, { fps: 6 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [snap, pause, seek])
  const round = Math.min(playback.frame, rounds - 1)

  // Each policy's exposure at the end of the run: cumulative shares of items sorted by exposure (a Lorenz curve).
  const empty = !snap ? (trained.running ? 'simulating…' : 'press Simulate to start') : undefined
  const at = (p: FeedbackPolicy, key: 'gini' | 'ctr') => snap?.policies[p][key][round]
  const buildRounds = useCallback(
    (key: 'gini' | 'ctr', title: string, label: string) => (fig: Figure) =>
      cartesian(
        snap
          ? [
              lines(
                POLICIES.map(({ policy, name }, k) => ({
                  name,
                  x: snap.policies[policy][key].map((_, i) => i),
                  y: snap.policies[policy][key],
                  colour: slot(t, k),
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: empty ?? title,
          x: { label: 'round', limits: [0, Math.max(1, shown.rounds)] },
          y: { label, limits: [0, 1] },
        },
      ),
    [snap, t, empty, shown.rounds],
  )
  const buildLorenz = useCallback(
    (fig: Figure) =>
      cartesian(
        snap
          ? [
              lines(
                POLICIES.map(({ policy, name }, k) => {
                  const e = [...snap.policies[policy].exposure].sort((a, b) => b - a)
                  const total = e.reduce((a, b) => a + b, 0) || 1
                  let run = 0
                  return { name, x: e.map((_, i) => i), y: e.map((v) => (run += v / total)), colour: slot(t, k) }
                }),
              ),
            ]
          : [],
        {
          figure: fig,
          title: empty ?? 'who gets the exposure (end of run)',
          x: { label: 'items, most exposed first', limits: [0, Math.max(1, shown.items - 1)] },
          y: { label: 'share of exposure (cumulative)', limits: [0, 1.02] },
        },
      ),
    [snap, t, empty, shown.items],
  )
  const marker = snap ? (
    <DraggableLine
      axis="x"
      value={round}
      onChange={(r) => {
        pause()
        seek(Math.max(0, Math.min(rounds - 1, Math.round(r))))
      }}
      min={0}
      max={rounds - 1}
      step={1}
      label={`round ${round}`}
    />
  ) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The feedback loop: popularity concentration over rounds"
      purpose="A recommender retrained on the clicks its own slates produced shows more of what it showed before: under popularity ranking a few items take most of the exposure within a few rounds, while the taste of the users has not changed."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs text-muted-foreground">1 · world</span>
            <NumberField
              label="users"
              value={values.users}
              onChange={(x) => set({ users: x })}
              min={5}
              max={200}
              step={1}
              integer
              ladder={[30, 60, 120]}
            />
            <NumberField
              label="items"
              value={values.items}
              onChange={(x) => set({ items: x })}
              min={10}
              max={300}
              step={1}
              integer
              ladder={[40, 80, 160]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs text-muted-foreground">2 · loop</span>
            <NumberField
              label="rounds"
              value={values.rounds}
              onChange={(x) => set({ rounds: x })}
              min={1}
              max={200}
              step={1}
              integer
              ladder={[10, 30, 60]}
            />
            <NumberField
              label="slate size K"
              value={values.slate}
              onChange={(x) => set({ slate: x })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[3, 5, 10]}
            />
            <NumberField
              label="exploration ε (share of each slate)"
              value={values.exploration}
              onChange={(x) => set({ exploration: x })}
              min={0}
              max={1}
              step={0.05}
              ladder={[0, 0.2, 0.4]}
            />
          </div>
          <TrainBar
            run={trained}
            label="Simulate"
            status={snap ? `${snap.rounds} rounds simulated` : trained.running ? 'simulating' : 'not simulated'}
          />
          {snap && <Player controller={playback} stamp={(i) => `round ${i}`} />}
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'round', value: round },
        ...POLICIES.map(({ policy, name }) => ({ label: `Gini, ${name}`, value: f3(at(policy, 'gini')) })),
        ...POLICIES.map(({ policy, name }) => ({ label: `CTR, ${name}`, value: f3(at(policy, 'ctr')) })),
      ]}
      caption={`The loop (composed from omai-engine calls: exposureGini, an implicit ALS of eight factors solved with omai solve) runs ${shown.users} users and ${shown.items} items whose true click probabilities are σ(2 wᵤᵀvᵢ/√3 − 2) from the implicit-feedback taste model. Round 0 shows every user the same random slate under each policy; from then on each policy ranks the items a user has not clicked and shows the top ${shown.slate}${shown.exploration > 0 ? `, ${Math.round(shown.exploration * shown.slate)} of them replaced by random items` : ''}, and every click joins that policy's log. Left: the Gini coefficient of cumulative exposure across items (0: equal, 1: one item). Middle: the slates' expected click-through (the mean true probability of the items shown). Right: the cumulative share of exposure held by the most-exposed items at the end of the run. Drag the round line or play the rounds from round 0.`}
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <ResponsiveChart
          aspect={1.1}
          build={buildRounds('gini', 'exposure concentration', 'exposure Gini')}
          overlay={marker}
        />
        <ResponsiveChart
          aspect={1.1}
          build={buildRounds('ctr', 'expected click-through', 'expected click-through of the slates')}
          overlay={marker}
        />
        <ResponsiveChart aspect={1.1} build={buildLorenz} />
      </div>
    </FigureFrame>
  )
}
