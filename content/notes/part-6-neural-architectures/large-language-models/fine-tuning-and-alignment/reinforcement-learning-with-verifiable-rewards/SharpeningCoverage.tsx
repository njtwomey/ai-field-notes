import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, interpolateColours } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { barBins } from '../../../_shared/axis-helpers'
import { useLastResult } from '../_shared/hooks'
import type { CoverageInput } from '../_shared/post-training.stage'
import { passAtKExact, type CoverageRun, type Variant } from '../_shared/toy-policy'

const PROMPTS = 40
const STRATEGIES = 8
const K_MAX = 256
const KS = Array.from({ length: K_MAX }, (_, i) => i + 1)
/** A prompt counts as abandoned when its single-sample success rate falls below this. */
const ABANDONED = 0.01
const TOP = 230
const BOTTOM = 170

const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'grpo', label: 'GRPO' },
  { value: 'dr-grpo', label: 'Dr. GRPO (no std scaling)' },
  { value: 'dapo', label: 'DAPO (clip 0.2 / 0.28, dynamic sampling)' },
]

/** pass@k for every k in KS, averaged over prompts, from each prompt's single-sample success rate. */
const passAtCurve = (p: readonly number[]) => KS.map((k) => p.reduce((a, px) => a + passAtKExact(px, k), 0) / p.length)

export function SharpeningCoverage() {
  const t = useTokens()
  const { values: state, set } = useParams({
    variant: 'grpo' as Variant,
    G: 8,
    lr: 0.1,
    steps: 80,
    beta: 0,
    density: 0.25,
    seed: 1,
    k: 64,
  })
  const { variant, G, lr, steps, beta, density, seed } = state
  const k = Math.round(state.k)

  // GRPO runs in the stage worker; the last finished run stays drawn (faded) while a new one trains.
  const stages = useMemo(
    () => [
      contentStage<undefined, CoverageRun>({
        name: 'training',
        module: 'fine-tuning-and-alignment/_shared/post-training',
        fn: 'coverage',
        input: (): CoverageInput => ({
          prompts: PROMPTS,
          strategies: STRATEGIES,
          density,
          variant,
          groupSize: G,
          learningRate: lr,
          beta,
          steps,
          seed,
        }),
      }),
    ],
    [variant, G, lr, steps, beta, density, seed],
  )
  const job = useJob<CoverageRun>({ stages, inputs: [variant, G, lr, steps, beta, density, seed] })
  const r = useLastResult(job.result)
  const stale = job.phase === 'running'
  const fade = stale ? 0.4 : 1

  // The walk-through opens at step 0 (the base policy) for every new run.
  const count = r ? r.p.length : 1
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [r, pause, seek])
  const step = Math.min(playback.frame, count - 1)

  const base = useMemo(() => (r ? passAtCurve(r.p[0]) : []), [r])
  const current = useMemo(() => (r ? passAtCurve(r.p[step]) : []), [r, step])
  const stepsX = useMemo(() => (r ? r.p.map((_, i) => i) : []), [r])

  const strategies = useMemo(() => {
    if (!r) return null
    const most = Math.max(...r.solvedBy, 1)
    return {
      names: r.solvedBy.map((c, s) => `${String.fromCharCode(65 + s)} (${c})`),
      colours: r.solvedBy.map((c) => interpolateColours(palette.sequential, 0.25 + (0.75 * c) / most)),
    }
  }, [r])

  const prompts = useMemo(() => {
    if (!r) return null
    const x = r.order.map((_, i) => i + 1)
    return { x, base: r.order.map((i) => r.p[0][i]), now: r.order.map((i) => r.p[step][i]) }
  }, [r, step])

  const abandoned = r ? r.p[0].filter((v, x) => v > 0 && r.p[step][x] < ABANDONED).length : 0

  const buildPassAt = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                { name: 'base policy', x: KS, y: base, colour: t.muted, width: 2, opacity: fade },
                { name: `step ${step}`, x: KS, y: current, colour: t.tab0, width: 2, opacity: fade },
              ]),
              points([{ name: `pass@${k}`, x: [k, k], y: [base[k - 1], current[k - 1]], colour: t.fg, size: 8 }]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'samples k', scale: 'log', limits: [1, K_MAX] },
          y: { label: 'pass@k (mean over prompts)', limits: [0, 1] },
        },
      ),
    [r, base, current, step, k, fade, t],
  )

  const buildReward = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                { name: 'expected reward (pass@1)', x: stepsX, y: r.reward, colour: t.tab0, width: 2, opacity: fade },
                {
                  name: 'equal-reward groups (expected)',
                  x: stepsX,
                  y: r.expectedZero,
                  colour: t.tab1,
                  width: 1.5,
                  opacity: fade,
                },
              ]),
              points([
                {
                  name: 'equal-reward groups (sampled)',
                  x: stepsX.slice(1),
                  y: r.zero.slice(1),
                  colour: t.tab1,
                  size: 4,
                },
              ]),
              referenceLines({ x: [step] }, { colour: t.fg, dash: 'dashed' }),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'fraction', limits: [0, 1] },
        },
      ),
    [r, stepsX, step, steps, fade, t],
  )

  const buildNats = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                { name: 'entropy', x: stepsX, y: r.entropy, colour: t.tab2, width: 2, opacity: fade },
                { name: 'KL from base', x: stepsX, y: r.kl, colour: t.tab3, width: 2, opacity: fade },
              ]),
              referenceLines({ x: [step] }, { colour: t.fg, dash: 'dashed' }),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'nats', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [r, stepsX, step, steps, fade, t],
  )

  const buildStrategies = useCallback(
    (fig: Figure) =>
      cartesian(
        r && strategies
          ? [
              ...r.pi[step].map((v, s) =>
                histogram([s], {
                  ...barBins([s], [v], 0.4),
                  name: strategies.names[s],
                  colour: strategies.colours[s],
                  opacity: 1,
                }),
              ),
              referenceLines({ y: [{ value: 1 / STRATEGIES, label: 'base' }] }, { colour: t.muted, dash: 'dashed' }),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'strategy (prompts it solves)',
            limits: [-0.5, STRATEGIES - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (strategies?.names[v] ?? '') : ''),
          },
          y: { label: 'π(strategy)', limits: [0, 1] },
        },
      ),
    [r, strategies, step, t],
  )

  const buildPrompts = useCallback(
    (fig: Figure) =>
      cartesian(
        prompts
          ? [
              histogram(prompts.x, {
                ...barBins(prompts.x, prompts.base, 0.4),
                name: 'base policy',
                colour: t.muted,
                opacity: 1,
              }),
              histogram(prompts.x, {
                ...barBins(prompts.x, prompts.now, 0.225),
                name: `step ${step}`,
                colour: t.tab0,
                opacity: fade,
              }),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'prompt, by base success rate', limits: [0.5, PROMPTS + 0.5] },
          y: { label: 'success rate pₓ', limits: [0, 1] },
        },
      ),
    [prompts, step, fade, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sharpening and coverage"
      playback={playback}
      caption={`A toy RLVR problem: ${PROMPTS} prompts and ${STRATEGIES} strategies A–H; each strategy solves each prompt with probability equal to the coverage density, drawn once from the seed. The policy is one softmax over the strategies, shared by every prompt, trained by GRPO with groups of G samples per prompt and every prompt in each step. Top left: pass@k = 1 − (1 − pₓ)ᵏ averaged over prompts, for the base policy (grey) and the policy at the step played (blue); drag the dashed line to choose k. Top right: the expected reward, which is pass@1, the fraction of groups whose rewards were all equal (dots: sampled at each step; line: expected, 1 − (1 − pₓ)ᴳ + pₓᴳ), and below it the policy's entropy and its KL divergence from the base policy. Bottom: the policy over strategies, each bar darker the more prompts its strategy solves, and each prompt's single-sample success rate pₓ under the base policy (grey) and at the step played (blue). Play the steps: the policy collapses onto the strategy that solves the most prompts, pass@1 rises towards the fraction of prompts that strategy solves, and pass@k at large k falls, because prompts that only other strategies solve lose their probability. The curves cross at small k. Prompts that no strategy solves always give equal rewards and never move the policy; as the policy collapses, most of the rest do too, solved by every sample or by none. A KL weight β of 0.05 or more keeps probability on every strategy and holds pass@256 near its base value. At one update per batch every probability ratio is 1, so DAPO's wider clip never acts; the three variants give similar curves here.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="variant" value={variant} options={VARIANTS} onChange={(v) => set({ variant: v })} />
            <NumberField
              label="group size G"
              value={G}
              onChange={(v) => set({ G: v })}
              min={2}
              max={64}
              integer
              ladder={[2, 4, 8, 16, 32, 64]}
              slider={false}
            />
            <NumberField
              label="learning rate"
              value={lr}
              onChange={(v) => set({ lr: v })}
              min={0.001}
              max={1}
              log
              ladder={[0.03, 0.1, 0.3]}
              slider={false}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={300}
              integer
              ladder={[40, 80, 160, 300]}
              slider={false}
            />
            <NumberField
              label="KL weight β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={1}
              ladder={[0, 0.01, 0.1, 0.5]}
              slider={false}
            />
            <NumberField
              label="coverage density"
              value={density}
              onChange={(v) => set({ density: v })}
              min={0.05}
              max={0.9}
              ladder={[0.1, 0.25, 0.5]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
              slider={false}
            />
          </div>
          <Player
            controller={playback}
            stamp={(s) =>
              !r
                ? `training… ${Math.round(job.progress * 100)}%`
                : s === 0
                  ? 'base policy'
                  : `step ${s} of ${count - 1}`
            }
          />
        </div>
      }
      readouts={
        r
          ? [
              { label: `pass@${k}, base`, value: formatNumber(base[k - 1]) },
              { label: `pass@${k}, step ${step}`, value: formatNumber(current[k - 1]) },
              { label: 'pass@1, base → now', value: `${formatNumber(base[0])} → ${formatNumber(current[0])}` },
              { label: 'entropy (nats)', value: formatNumber(r.entropy[step]) },
              { label: 'prompts no strategy solves', value: String(r.unsolvable) },
              { label: 'prompts abandoned (pₓ < 0.01 from > 0)', value: String(abandoned) },
            ]
          : [{ label: 'training', value: `${Math.round(job.progress * 100)}%` }]
      }
    >
      {!r ? (
        <p className="py-12 text-center text-sm text-muted-foreground">Training…</p>
      ) : (
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <ResponsiveChart
              aspect={360 / (TOP + BOTTOM + 12)}
              narrowAspect={1.1}
              build={buildPassAt}
              overlay={
                <DraggableLine
                  axis="x"
                  value={k}
                  onChange={(v) => set({ k: Math.round(v) })}
                  min={1}
                  max={K_MAX}
                  step={1}
                  label="k"
                />
              }
            />
            <div className="flex flex-col gap-3">
              <ResponsiveChart aspect={360 / TOP} narrowAspect={1.4} build={buildReward} />
              <ResponsiveChart aspect={360 / BOTTOM} narrowAspect={1.8} build={buildNats} />
            </div>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-[2fr_3fr]">
            <ResponsiveChart aspect={288 / BOTTOM} narrowAspect={1.6} build={buildStrategies} />
            <ResponsiveChart aspect={432 / BOTTOM} narrowAspect={1.6} build={buildPrompts} />
          </div>
        </div>
      )}
    </FigureFrame>
  )
}
