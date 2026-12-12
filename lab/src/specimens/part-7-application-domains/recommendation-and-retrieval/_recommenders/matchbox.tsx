/**
 * Matchbox: Bayesian ordinal ratings from user and item features, learned online by assumed-density filtering, in the
 * worker (`matchbox-model.ts`, composed from omai-engine's truncatedNormalMoments and ndtr; omai has no Matchbox):
 * held-out error for known and cold-start users, the item trait map and one pair's predicted rating distribution.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import type { MatchboxRun } from './matchbox-model'
import type { MatchboxJob } from './matchbox.worker'
import { TrainBar } from './train'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const QUADRANTS = ['true traits (+, +)', 'true traits (−, +)', 'true traits (−, −)', 'true traits (+, −)']
const quadrant = (a: number, b: number) => (a >= 0 ? (b >= 0 ? 0 : 3) : b >= 0 ? 1 : 2)

const createWorker = () => new Worker(new URL('./matchbox.worker.ts', import.meta.url), { type: 'module' })

export function MatchboxSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    users: 300,
    items: 100,
    perUser: 20,
    featureShare: 0.8,
    noise: 0.5,
    traits: 2,
    useFeatures: true as boolean,
    beta: 1,
    passes: 1,
    seed: 2,
    pair: 0,
  })
  const { users, items, perUser, featureShare, noise, traits, useFeatures, beta, passes, seed } = values
  const settings: MatchboxJob = {
    data: { users, items, perUser, featureShare, noise, traits: Math.max(1, traits) },
    seed,
    options: { traits, useFeatures, beta, passes, seed },
  }

  // A run starts when Train is pressed, with the settings of that moment; the last finished run stays on show.
  const [trained, setTrained] = useState<MatchboxJob | null>(null)
  const job = useJob<MatchboxRun>({
    inputs: [trained],
    active: trained !== null,
    stages: [workerStage<undefined, MatchboxRun>({ name: 'Matchbox', createWorker, input: () => trained })],
  })
  const [shown, setShown] = useState<{ settings: MatchboxJob; run: MatchboxRun } | null>(null)
  if (trained !== null && job.result !== undefined && shown?.run !== job.result)
    setShown({ settings: trained, run: job.result })
  const running = job.phase === 'running'
  const stale = shown !== null && JSON.stringify(shown.settings) !== JSON.stringify(settings)
  const run = shown?.run ?? null

  // The checkpoints, played from the first (no ratings seen).
  const shots = useMemo(() => run?.checkpoints ?? [], [run])
  const player = usePlayback(Math.max(1, shots.length), { fps: 10 })
  const { pause, seek } = player
  useEffect(() => {
    pause()
    seek(0)
  }, [shots, pause, seek])
  const index = Math.min(player.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickSeen = (v: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.seen - v) < Math.abs(shots[best].seen - v)) best = i
    })
    pause()
    seek(best)
  }

  const nTest = run?.test.user.length ?? 0
  const q = nTest ? values.pair % nTest : 0
  const K = run?.traits ?? traits
  const groups = useMemo(
    () =>
      run
        ? Array.from({ length: run.trueItemTraits.length / Math.max(1, K) }, (_, i) =>
            quadrant(run.trueItemTraits[i * K], K > 1 ? run.trueItemTraits[i * K + 1] : 0),
          )
        : [],
    [run, K],
  )
  const L = run?.levels ?? 5
  const probs = run && nTest ? run.predictions[q] : []

  const buildError = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = run
        ? [
            lines([
              {
                x: [0, run.total],
                y: [run.itemMeanRmse, run.itemMeanRmse],
                colour: t.fg,
                dash: 'dashed',
                name: 'item mean',
              },
              {
                x: [0, run.total],
                y: [run.coldGlobalRmse, run.coldGlobalRmse],
                colour: t.muted,
                dash: 'dashed',
                name: 'global mean (cold)',
              },
              {
                x: shots.map((c) => c.seen),
                y: shots.map((c) => c.rmse),
                colour: slot(t, 0),
                markers: true,
                name: 'known users',
              },
              {
                x: shots.map((c) => c.seen),
                y: shots.map((c) => c.coldRmse),
                colour: slot(t, 1),
                markers: true,
                name: 'cold-start users',
              },
            ]),
          ]
        : []
      return cartesian(layers, {
        figure: fig,
        title: trained === null && !run ? 'press Train to start' : 'held-out error',
        x: { label: 'ratings seen', limits: [0, run?.total ?? 1] },
        y: { label: 'held-out RMSE (levels)' },
      })
    },
    [run, shots, t, trained],
  )
  const buildTraits = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] =
        shot && K >= 2
          ? QUADRANTS.flatMap((name, g) => {
              const idx = groups.flatMap((v, i) => (v === g ? [i] : []))
              return idx.length
                ? [
                    {
                      name,
                      x: idx.map((i) => shot.itemTraits[i * K]),
                      y: idx.map((i) => shot.itemTraits[i * K + 1]),
                      colour: slot(t, g),
                      size: 6,
                    },
                  ]
                : []
            })
          : []
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        title: K >= 2 ? 'item traits' : 'item traits (needs K ≥ 2)',
        x: { label: 'item trait 1 (posterior mean)' },
        y: { label: 'item trait 2' },
        aspect: 'equal',
      })
    },
    [shot, K, groups, t],
  )
  const buildPair = useCallback(
    (fig: Figure) => {
      const levels = probs.map((_, l) => l)
      const truth = run && nTest ? run.test.level[q] : -1
      const bar = (xs: number[], ws: number[], colour: string, name: string) =>
        histogram(xs, { bins: xs.flatMap((k) => [k - 0.3, k + 0.3]), weights: ws, colour, opacity: 1, name })
      return cartesian(
        probs.length
          ? [
              bar(levels, probs, slot(t, 0), 'P(rating)'),
              ...(truth >= 0 ? [bar([truth], [probs[truth] ?? 0], t.fg, 'true rating')] : []),
            ]
          : [],
        {
          figure: fig,
          title: 'one held-out pair',
          x: { label: 'rating level', limits: [-0.5, L - 0.5], ticks: { interval: 1 } },
          y: { label: 'predicted probability', limits: [0, 1] },
        },
      )
    },
    [probs, run, nTest, q, L, t],
  )

  const status = running
    ? `training: ${Math.round(100 * job.progress)}% of the ratings…`
    : run
      ? `${run.total} ratings seen in ${shots.length - 1} checkpoints`
      : trained === null
        ? 'Not trained yet: press Train.'
        : 'stopped before the end: press Train.'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Matchbox: Bayesian recommendation with feature traits"
      purpose="Matchbox learns user and item traits as linear functions of their features and scores a pair by the inner product of its traits, through an ordinal likelihood with learned thresholds; every weight has a Gaussian posterior updated once per rating, and features carry what is learned to users it has never seen."
      playback={player}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · ratings" columns={5}>
            <NumberField
              label="users"
              value={users}
              onChange={(v) => set({ users: v })}
              min={10}
              max={3000}
              step={10}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="items"
              value={items}
              onChange={(v) => set({ items: v })}
              min={5}
              max={1000}
              step={5}
              integer
              ladder={[50, 100, 300]}
            />
            <NumberField
              label="ratings per user"
              value={perUser}
              onChange={(v) => set({ perUser: v })}
              min={1}
              max={200}
              step={1}
              integer
              ladder={[5, 20, 50]}
            />
            <NumberField
              label="trait share explained by features"
              value={featureShare}
              onChange={(v) => set({ featureShare: v })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField
              label="rating noise sd"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              step={0.05}
              ladder={[0.2, 0.5, 1]}
            />
          </ControlPanel>
          <ControlPanel title="2 · model" columns={5}>
            <NumberField
              label="traits K"
              value={traits}
              onChange={(v) => set({ traits: v })}
              min={0}
              max={10}
              step={1}
              integer
              ladder={[0, 1, 2, 5]}
            />
            <Toggle label="user and item features" value={useFeatures} onChange={(v) => set({ useFeatures: v })} />
            <NumberField
              label="latent noise β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.05}
              step={0.05}
              ladder={[0.5, 1, 2]}
            />
            <NumberField
              label="passes (1 = online)"
              value={passes}
              onChange={(v) => set({ passes: v })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[1, 3]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <TrainBar
            run={{
              running,
              progress: job.progress,
              stale,
              train: () => setTrained({ ...settings }),
              stop: () => setTrained(null),
              error: job.error,
            }}
            status={status}
          />
          {shots.length > 0 && (
            <div className="w-full">
              <Player controller={player} stamp={(i) => `checkpoint: ${shots[i]?.seen ?? 0} ratings`} />
            </div>
          )}
          <ControlPanel title="4 · held-out pair" columns={2}>
            <NumberField
              label="held-out rating #"
              value={values.pair}
              onChange={(v) => set({ pair: v })}
              min={0}
              max={99999}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'ratings seen', value: shot ? String(shot.seen) : '—' },
        { label: 'RMSE known · cold users', value: shot ? `${fmt(shot.rmse)} · ${fmt(shot.coldRmse)}` : '—' },
        { label: 'accuracy (most probable level)', value: shot ? fmt(shot.accuracy) : '—' },
        { label: 'mean trait variance', value: shot ? fmt(shot.traitVariance) : '—' },
        {
          label: 'held-out pair (user, item, rating)',
          value: run && nTest ? `${run.test.user[q]}, ${run.test.item[q]}, ${run.test.level[q]}` : '—',
        },
      ]}
      caption="Ratings from a planted bilinear model (user traits Aₖ·f + noise, item traits Bₖ·g + noise from 3 standard-normal side features each, affinity Σₖ uₖvₖ plus noise, cut into 5 equal-share levels), learned by Matchbox composed from omai-engine calls (truncatedNormalMoments for the ordinal-probit step, ndtr for the predictive probabilities): each user and item is a one-hot id plus, when switched on, its side features, and every rating is one assumed-density-filtering update; 10% of users are held out entirely (cold start) and 20% of the other ratings are held out. Left: RMSE of the expected level for known users (slot 0) and cold-start users (slot 1), against each item's mean training rating (dashed) and the global mean for cold users (faint dashed). Middle: posterior mean item traits at the checkpoint, coloured by the quadrant of the true traits (recovered up to a rotation and scale). Right: the predicted rating distribution of one held-out pair at the end, its true rating in ink. Some seeds draw feature maps whose two traits are nearly collinear, and the item traits then lie near a line. Press Train; play the checkpoints or drag the line on the error chart."
    >
      <div className="grid w-full gap-3 md:grid-cols-3">
        <ResponsiveChart
          aspect={1.15}
          build={buildError}
          overlay={
            shot && !running ? (
              <DraggableLine
                axis="x"
                value={shot.seen}
                onChange={pickSeen}
                min={0}
                max={run?.total ?? 1}
                step={1}
                label={String(shot.seen)}
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={1.15} build={buildTraits} />
        <ResponsiveChart aspect={1.15} build={buildPair} />
      </div>
    </FigureFrame>
  )
}
