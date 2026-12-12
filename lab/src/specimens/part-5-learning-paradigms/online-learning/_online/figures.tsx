/**
 * Learning with expert advice: Hedge, fixed share and follow-the-leader played round by round on a loss sequence
 * composed from omai-engine random draws, with the regret against the best expert so far drawn against Hedge's bound;
 * and a sweep of the learning rate that shows the two failure modes the tuned rate balances. The learners are
 * omai-engine's experts rules (`hedgeRule`, `fixedShare`, `followTheLeader`, the anytime `hedge` learner) run by
 * `expertsAlgorithm`; the page draws.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { hedgeRegretBound } from 'omai-engine/learn'
import {
  expertsAlgorithm,
  fixedShare,
  followTheLeader,
  hedge,
  hedgeRule,
  runExperts,
  type ExpertsRule,
  type ExpertsRunState,
} from 'omai-engine/optim'
import { bernoulli, foldIn, keyFromPath, permutation, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const KINDS = [
  { value: 'stochastic', label: 'stochastic: one expert slightly better' },
  { value: 'switching', label: 'switching: the best expert changes' },
  { value: 'follow-the-leader trap', label: 'the follow-the-leader trap' },
  { value: 'random', label: 'uniform random losses' },
] as const
type Kind = (typeof KINDS)[number]['value']

const LEARNERS = [
  { value: 'hedge', label: 'Hedge' },
  { value: 'fixed-share', label: 'fixed share' },
  { value: 'ftl', label: 'follow the leader' },
] as const
type Learner = (typeof LEARNERS)[number]['value']
const RATES = [
  { value: 'tuned', label: 'tuned √(8 ln N / T)' },
  { value: 'anytime', label: 'anytime √(8 ln N / t)' },
  { value: 'constant', label: 'constant η' },
] as const
type Rate = (typeof RATES)[number]['value']

const tunedRate = (T: number, N: number) => Math.sqrt((8 * Math.log(N)) / T)
/** Hedge's bound with the anytime rate: 2 √(t ln N / 2) + √(ln N / 8) (Cesa-Bianchi and Lugosi 2006). */
const anytimeBound = (t: number, N: number) => 2 * Math.sqrt((t * Math.log(N)) / 2) + Math.sqrt(Math.log(N) / 8)

/**
 * The loss matrix of a game, as rows, and the truly best expert per round (−1 where none is planted). Stochastic and
 * switching: Bernoulli losses of mean ½, ½ − gap for the leader (a fixed random order of leaders, switching every
 * ⌈T / 4⌉ rounds); the trap: experts alternate between 0 and 1, the leader always wrong; random: uniform losses.
 */
function game(kind: Kind, rounds: number, experts: number, gap: number, seed: number) {
  const key = keyFromPath(0, 'online/game', seed)
  const best = new Array<number>(rounds).fill(-1)
  if (kind === 'follow-the-leader trap') {
    const losses = Array.from({ length: rounds }, (_, t) =>
      Array.from({ length: experts }, (_, i) => {
        const even = i % 2 === 0
        return t === 0 ? (even ? 0.5 : 0) : (t % 2 === 1) === even ? 0 : 1
      }),
    )
    return { losses, best }
  }
  if (kind === 'random') return { losses: toArray(uniform(foldIn(key, 0), [rounds, experts])) as number[][], best }
  const order = toFlat(permutation(foldIn(key, 1), experts))
  const span = kind === 'switching' ? Math.ceil(rounds / 4) : rounds
  const good = toFlat(bernoulli(foldIn(key, 2), 0.5 - gap, [rounds, experts]))
  const plain = toFlat(bernoulli(foldIn(key, 3), 0.5, [rounds, experts]))
  const losses = Array.from({ length: rounds }, (_, t) => {
    const leader = order[Math.floor(t / span) % experts] ?? 0
    best[t] = leader
    return Array.from({ length: experts }, (_, i) => Number((i === leader ? good : plain)[t * experts + i]))
  })
  return { losses, best }
}

type HedgeState = { readonly losses: Float64Array; readonly p: Float64Array }

/** omai's `hedge` learner (anytime rate √(8 ln N / t)) as an experts rule. */
function anytimeHedge(): ExpertsRule<HedgeState> {
  const learner = hedge()
  return {
    name: 'hedge-anytime',
    config: { rate: 'anytime' },
    init: (n) => learner.init(n),
    play: (s, round) => {
      const p = Float64Array.from(learner.play(s))
      return { probabilities: p, loss: p.reduce((a, v, i) => a + v * (round.losses[i] ?? 0), 0) }
    },
    update: (s, round) => learner.update(s, Float64Array.from(round.losses), round.t),
  }
}

type Step = { t: number; probabilities: readonly number[]; learnerLoss: number; cumulative: readonly number[] }

/** Every round's state of a rule on the losses, the start (t = 0) first. */
function play<S>(rule: ExpertsRule<S>, losses: number[][]): Step[] {
  const keep = (s: ExpertsRunState<S>): Step => ({
    t: s.t,
    probabilities: s.probabilities,
    learnerLoss: s.cumulativeLoss,
    cumulative: s.expertLosses,
  })
  return Array.from(iterate(expertsAlgorithm(rule, { losses }), { maxSteps: losses.length, seed: 0 }), ({ state }) =>
    keep(state),
  )
}

// ── 1 · Hedge, round by round ────────────────────────────────────────────────────────────────────────────────────────

export function HedgeRegretSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    kind: 'switching' as Kind,
    experts: 8,
    rounds: 600,
    gap: 0.15,
    seed: 1,
    learner: 'hedge' as Learner,
    rate: 'tuned' as Rate,
    eta: 0.1,
    alpha: 0.005,
  })
  const { kind, experts: N, rounds: T, gap, seed, learner, eta, alpha } = values
  // omai's fixed share takes a constant rate, so the anytime schedule is offered to Hedge only.
  const rate: Rate = learner === 'fixed-share' && values.rate === 'anytime' ? 'tuned' : values.rate

  const g = useMemo(() => game(kind, T, N, gap, seed), [kind, T, N, gap, seed])
  const etaConst = rate === 'constant' ? eta : tunedRate(T, N)
  const steps = useMemo(() => {
    if (learner === 'ftl') return play(followTheLeader(), g.losses)
    if (learner === 'fixed-share') return play(fixedShare({ eta: etaConst, alpha }), g.losses)
    return rate === 'anytime' ? play(anytimeHedge(), g.losses) : play(hedgeRule(etaConst), g.losses)
  }, [g, learner, rate, etaConst, alpha])
  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(steps.length - 1)
  }, [steps, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at] ?? steps[0]!

  // Hedge's bound at each t for the rate in use (the tuned rate's bound is for the horizon T; the anytime rate has its
  // own bound; a constant rate gives ln N/η + ηt/8). Follow-the-leader has none.
  const series = useMemo(() => {
    const ts = steps.map((st) => st.t)
    const best = steps.map((st) => Math.min(...st.cumulative))
    const regret = steps.map((st, i) => st.learnerLoss - (best[i] ?? 0))
    const bound =
      learner === 'ftl'
        ? null
        : ts.map((tt) =>
            rate === 'anytime' ? anytimeBound(Math.max(tt, 1), N) : hedgeRegretBound(Math.max(tt, 1), N, etaConst),
          )
    return { ts, best, regret, learnerLoss: steps.map((st) => st.learnerLoss), bound }
  }, [steps, learner, rate, N, etaConst])
  const upto = at + 1
  const cut = (a: readonly number[]) => a.slice(0, upto)
  const weights = [...s.probabilities]
  const expertsIdx = weights.map((_, i) => i)
  const leaderNow = g.best[Math.max(0, s.t - 1)] ?? -1
  const regretNow = series.regret[at] ?? 0

  // Axes are held to the whole run, so playing does not rescale them.
  const last = steps[steps.length - 1]!
  const regretTop = Math.max(1, ...series.regret, ...(series.bound ?? []))
  const regretLow = Math.min(0, ...series.regret)
  const lossTop = Math.max(1, last.learnerLoss, ...last.cumulative)
  const bars = (x: number[], y: number[]) => ({ bins: x.flatMap((k) => [k - 0.4, k + 0.4]), weights: y })
  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(series.bound
              ? [{ name: 'Hedge bound', x: series.ts, y: series.bound, colour: t.muted, dash: 'dashed' as const }]
              : []),
            { x: [0, T], y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
            { name: 'regret Rₜ', x: cut(series.ts), y: cut(series.regret), colour: t.tab0 },
          ]),
          points([{ name: 'now', x: [s.t], y: [regretNow], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [0, T] },
          y: { label: 'regret Rₜ', limits: [regretLow, regretTop] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- cut reads upto
    [series, upto, s.t, regretNow, T, regretLow, regretTop, t],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(expertsIdx, { ...bars(expertsIdx, weights), name: 'weight pₜ', colour: t.tab1 }),
          ...(leaderNow >= 0
            ? [
                histogram([leaderNow], {
                  ...bars([leaderNow], [weights[leaderNow] ?? 0]),
                  name: 'truly best now',
                  colour: t.fg,
                }),
              ]
            : []),
        ],
        { figure: fig, x: { label: 'expert i', limits: [-0.6, N - 0.4] }, y: { label: 'weight pₜ,ᵢ', limits: [0, 1] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- bars is pure
    [expertsIdx, weights, leaderNow, N, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'learner L̂ₜ', x: cut(series.ts), y: cut(series.learnerLoss), colour: t.tab0 },
            { name: 'best expert minᵢ Lₜ,ᵢ', x: cut(series.ts), y: cut(series.best), colour: t.fg },
          ]),
        ],
        { figure: fig, x: { label: 'round t', limits: [0, T] }, y: { label: 'cumulative loss', limits: [0, lossTop] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- cut reads upto
    [series, upto, T, lossTop, t],
  )
  const buildCumulative = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(expertsIdx, {
            ...bars(expertsIdx, [...s.cumulative]),
            name: 'cumulative loss Lₜ,ᵢ',
            colour: t.tab2,
          }),
        ],
        {
          figure: fig,
          x: { label: 'expert i', limits: [-0.6, N - 0.4] },
          y: { label: 'cumulative loss', limits: [0, lossTop] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- bars is pure
    [expertsIdx, s, N, lossTop, t],
  )
  const bestSoFar = s.cumulative.indexOf(Math.min(...s.cumulative))
  const etaNow =
    learner === 'ftl' ? Number.POSITIVE_INFINITY : rate === 'anytime' ? tunedRate(Math.max(s.t, 1), N) : etaConst
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hedge plays a softmax of the experts' cumulative losses"
      purpose="Hedge's weights p ∝ exp(−η L) move towards the experts with least loss; its regret against the best expert stays under ln N/η + ηT/8, while follow-the-leader can be made to lose every round."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="1 · sequence" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
            <NumberField
              label="experts N"
              value={N}
              onChange={(v) => set({ experts: v })}
              min={2}
              max={200}
              step={1}
              integer
              ladder={[2, 8, 32, 100]}
            />
            <NumberField
              label="rounds T"
              value={T}
              onChange={(v) => set({ rounds: v })}
              min={10}
              max={20000}
              step={1}
              integer
              ladder={[200, 600, 2000, 10000]}
            />
            <NumberField
              label="gap of the best expert"
              value={gap}
              onChange={(v) => set({ gap: v })}
              min={0}
              max={0.4}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Select label="2 · learner" value={learner} options={LEARNERS} onChange={(v) => set({ learner: v })} />
            {learner !== 'ftl' && (
              <Select
                label="learning rate"
                value={rate}
                options={learner === 'fixed-share' ? RATES.filter((r) => r.value !== 'anytime') : RATES}
                onChange={(v) => set({ rate: v })}
              />
            )}
            {learner !== 'ftl' && rate === 'constant' && (
              <NumberField
                label="η"
                value={eta}
                onChange={(v) => set({ eta: v })}
                min={0.001}
                max={30}
                log
                ladder={[0.01, 0.1, 0.3, 1, 3]}
              />
            )}
            {learner === 'fixed-share' && (
              <NumberField
                label="share α"
                value={alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.0001}
                max={0.5}
                log
                ladder={[0.001, 0.005, 0.02, 0.1]}
              />
            )}
          </div>
          <Player controller={playback} stamp={(k) => `t = ${steps[k]?.t ?? k}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'learner loss L̂ₜ', value: fmt(s.learnerLoss, 4) },
        { label: 'best expert loss', value: fmt(Math.min(...s.cumulative), 4) },
        { label: 'regret Rₜ', value: fmt(regretNow) },
        { label: 'Rₜ / t', value: fmt(s.t > 0 ? regretNow / s.t : 0) },
        { label: 'best so far', value: `expert ${bestSoFar}` },
        { label: 'η', value: learner === 'ftl' ? '∞' : fmt(etaNow) },
        { label: 'bound √(T ln N / 2)', value: fmt(hedgeRegretBound(T, N)) },
        { label: 'final regret', value: fmt(series.regret[series.regret.length - 1] ?? 0) },
      ]}
      caption="Play, or step with the arrows. Top left: the regret Rₜ = L̂ₜ − minᵢ Lₜ,ᵢ against the best expert so far, with Hedge's bound for the rate in use (dashed). Top right: the weights pₜ the learner played in round t; the ink bar is the expert that is truly best in the current regime. On the switching sequence Hedge needs a long time to move to the new best expert, because the old one's lead must be lost first; fixed share mixes a share α of the weight back over the other experts every round, so no weight falls below about α/(N − 1), and it switches quickly. On the follow-the-leader trap, follow-the-leader pays almost every round and its regret grows linearly, while Hedge stays under its bound."
    >
      <div className="grid grid-cols-1 gap-1 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={1.9} build={buildRegret} />
        <ResponsiveChart aspect={1.25} build={buildWeights} />
        <ResponsiveChart aspect={2.3} build={buildLoss} />
        <ResponsiveChart aspect={1.5} build={buildCumulative} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · The learning rate ────────────────────────────────────────────────────────────────────────────────────────────

const ETAS = Array.from({ length: 33 }, (_, i) => 10 ** (-3 + (4.5 * i) / 32))

export function LearningRateSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'follow-the-leader trap' as Kind, experts: 8, rounds: 1000, seed: 1 })
  const { kind, experts: N, rounds: T, seed } = values
  const g = useMemo(() => game(kind, T, N, 0.15, seed), [kind, T, N, seed])
  const sweep = useMemo(() => {
    const regret = ETAS.map((eta) => runExperts(hedgeRule(eta), { losses: g.losses }).regret)
    return { regret, bound: ETAS.map((eta) => hedgeRegretBound(T, N, eta)) }
  }, [g, T, N])
  const tuned = tunedRate(T, N)
  const tunedRegret = useMemo(() => runExperts(hedgeRule(tuned), { losses: g.losses }).regret, [g, tuned])
  // The bound grows without limit at both ends: the axis follows the regret, and the bound runs off the top.
  const yLimits: [number, number] = [Math.min(0, ...sweep.regret), 1.4 * Math.max(1, ...sweep.regret)]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'bound ln N/η + ηT/8', x: ETAS, y: sweep.bound, colour: t.muted, dash: 'dashed' },
            { name: 'regret R_T', x: ETAS, y: sweep.regret, colour: t.tab0, markers: true },
            { x: [tuned, tuned], y: yLimits, colour: t.fg, dash: 'dashed', width: 1 },
          ]),
          points([
            { x: [tuned], y: [yLimits[1]], symbol: 'none', labels: ['tuned η'], labelOffset: [6, 12], colour: t.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'learning rate η', scale: 'log', limits: [1e-3, 10 ** 1.5] },
          y: { label: 'regret R_T', limits: yLimits },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- yLimits follows sweep
    [sweep, tuned, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The learning rate trades slow learning against instability"
      purpose="Hedge's regret bound ln N/η + ηT/8 has two terms: a small η stays near uniform and learns slowly, a large η chases the current leader. The tuned rate √(8 ln N/T) balances them."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select label="1 · sequence" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="experts N"
            value={N}
            onChange={(v) => set({ experts: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[2, 8, 32, 100]}
          />
          <NumberField
            label="rounds T"
            value={T}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={20000}
            step={1}
            integer
            ladder={[200, 1000, 5000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={20} step={1} integer />
        </div>
      }
      readouts={[
        { label: 'tuned η', value: fmt(tuned) },
        { label: 'regret at tuned η', value: fmt(tunedRegret) },
        { label: 'bound √(T ln N / 2)', value: fmt(hedgeRegretBound(T, N)) },
        { label: 'least regret in the sweep', value: fmt(Math.min(...sweep.regret)) },
      ]}
      caption="Each point is one run of Hedge with a constant η over the same T rounds. The dashed curve is the bound ln N/η + ηT/8, which every run stays under; the vertical line marks the tuned rate, where the bound is least. On the follow-the-leader trap a large η copies the leader and pays nearly every round; on stochastic losses a large η costs little, because the leader rarely changes."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
