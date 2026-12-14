import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { real } from 'omai-engine/space'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { tpeAlgorithm, type TpeState } from 'omai-engine/tune'
import { FORRESTER_MIN, forresterAt, forresterCurve } from '../../_shared/forrester'

const SPACE = real(0, 1)
const objective = (lambda: unknown) => forresterAt(Number(lambda))
const XS = toFlat(linspace(0, 1, 201))
const TRUTH = forresterCurve(XS)
/** Random evaluations before the densities take over. */
const INIT = 10

/** A log-axis range held in whole decades (it only grows while the run stays the same). */
function useHeldDecades(values: readonly number[], key: string): [number, number] {
  const positive = values.filter((v) => v > 0 && Number.isFinite(v))
  const held = useHeldRange(
    fitRange(
      positive.length > 0 ? [Math.log10(Math.min(...positive)), Math.log10(Math.max(...positive))] : [-1, 1],
      [0, 1],
      0.05,
    ),
    key,
  )
  return [10 ** Math.floor(held[0]), 10 ** Math.ceil(held[1])]
}

/** TPE on the Forrester function: the split into good and bad, the two Parzen densities, and their ratio. */
export function TpeWalkthrough() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 0.15, candidates: 24, budget: 30, seed: 3 })
  const { gamma, candidates, budget, seed } = values

  const run = useMemo(() => {
    const alg = tpeAlgorithm(objective, SPACE, {
      gamma: (n) => Math.ceil(gamma * n),
      nEiCandidates: candidates,
      nStartupTrials: INIT,
    })
    // The states from the end of the random start (INIT evaluations) to INIT + budget.
    return Array.from(iterate(alg, { maxSteps: INIT + budget, seed }), (s) => s.state).slice(INIT) as TpeState[]
  }, [gamma, candidates, budget, seed])

  const key = `${gamma}|${candidates}|${budget}|${seed}`
  const pb = usePlayback(run.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const at = Math.min(pb.frame, run.length - 1)
  const s = run[at]

  const v = useMemo(() => {
    const lam = s.observations.map((o) => Number(o))
    const pick = (keep: boolean) => {
      const idx = lam.map((_, i) => i).filter((i) => s.good[i] === keep)
      return { x: idx.map((i) => lam[i]), y: idx.map((i) => s.losses[i]) }
    }
    const m = s.marginals[0]
    const cand = s.candidates.map((c) => Number(c))
    const ratioAt = s.scores.map((sc) => Math.exp(sc))
    const chosen = Number(s.next)
    const chosenIndex = cand.findIndex((u) => Math.abs(u - chosen) < 1e-12)
    return {
      good: pick(true),
      bad: pick(false),
      grid: m ? [...m.at] : [],
      ell: m ? [...m.good] : [],
      g: m ? [...m.bad] : [],
      ratio: m ? [...m.ratio] : [],
      cand,
      ratioAt,
      chosen,
      chosenRatio: chosenIndex >= 0 ? ratioAt[chosenIndex] : Math.max(...ratioAt),
    }
  }, [s])

  const dRange = useHeldRange(fitRange([0, ...v.ell, ...v.g], [0, 1], 0.05), key)
  const rRange = useHeldDecades([...v.ratio, ...v.ratioAt], key)
  const lamAxis = { label: 'hyperparameter λ', limits: [0, 1] as const }

  const buildEvaluations = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'objective f', x: XS, y: TRUTH, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'split y*', x: [0, 1], y: [s.threshold, s.threshold], colour: t.tab1, width: 1, dash: 'dashed' },
            { name: 'next λ', x: [v.chosen, v.chosen], y: [-8, 17], colour: t.fg, width: 1, dash: 'dashed' },
          ]),
          points([
            ...(v.bad.x.length > 0 ? [{ name: 'bad group', x: v.bad.x, y: v.bad.y, colour: t.tab0, size: 7 }] : []),
            ...(v.good.x.length > 0 ? [{ name: 'good group', x: v.good.x, y: v.good.y, colour: t.tab1, size: 9 }] : []),
          ]),
        ],
        { figure: fig, title: 'evaluations', x: lamAxis, y: { label: 'loss f(λ)', limits: [-8, 17] } },
      ),
    [s, v, t],
  )
  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ℓ(λ), good', x: v.grid, y: v.ell, colour: t.tab1, width: 2 },
            { name: 'g(λ), bad', x: v.grid, y: v.g, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, title: 'Parzen densities', x: lamAxis, y: { label: 'density', limits: dRange } },
      ),
    [v, dRange, t],
  )
  const buildRatio = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'ℓ(λ)/g(λ)', x: v.grid, y: v.ratio, colour: t.tab3, width: 2 }]),
          points([
            { name: 'candidates from ℓ', x: v.cand, y: v.ratioAt, colour: t.tab3, size: 6 },
            { name: 'chosen', x: [v.chosen], y: [v.chosenRatio], colour: t.fg, size: 10 },
          ]),
        ],
        { figure: fig, title: 'ratio', x: lamAxis, y: { label: 'ratio ℓ/g', scale: 'log', limits: rRange } },
      ),
    [v, rRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="The tree-structured Parzen estimator, step by step"
      caption={`TPE minimising the Forrester function over $\\lambda$ in $[0, 1]$, after ${INIT} random evaluations. Top: the objective (grey dashed), the evaluations split at the $\\gamma$-quantile $y^*$ of their losses (orange dashed line) into a good group (orange, the best $\\lceil \\gamma n \\rceil$) and a bad group (blue), and the next evaluation (ink dashed vertical line). Middle: the Parzen densities $\\ell$ of the good group (orange) and $g$ of the bad group (blue), each a mixture of truncated Gaussian kernels plus a broad prior component. Bottom: the ratio $\\ell/g$ on a log scale (yellow), the candidates drawn from $\\ell$ (yellow dots at their ratio) and the one chosen (ink dot), the candidate with the largest ratio. Step through with the player. A small $\\gamma$ makes $\\ell$ sharp around the best few evaluations and the search exploits; $\\gamma = 0.5$ spreads $\\ell$ and the search explores. With one candidate per step TPE samples from $\\ell$; with hundreds it maximises the ratio almost exactly.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="good fraction γ"
              value={gamma}
              onChange={(x) => set({ gamma: x })}
              min={0.01}
              max={1}
              ladder={[0.1, 0.15, 0.25, 0.5]}
            />
            <NumberField
              label="candidates drawn from ℓ"
              value={candidates}
              onChange={(x) => set({ candidates: x })}
              min={1}
              max={500}
              integer
              ladder={[1, 4, 24, 100]}
            />
            <NumberField
              label="evaluations after the random start"
              value={budget}
              onChange={(x) => set({ budget: x })}
              min={1}
              max={100}
              integer
              ladder={[20, 30, 60]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={99}
              integer
              ladder={[1, 2, 3, 4]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `${INIT + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'evaluations n', value: String(s.observations.length) },
        { label: 'good group ⌈γn⌉', value: String(s.good.filter(Boolean).length) },
        { label: 'split y*', value: formatNumber(s.threshold) },
        { label: 'best loss', value: formatNumber(s.best) },
        { label: 'at λ', value: formatNumber(Number(s.incumbent)) },
        { label: 'next λ', value: formatNumber(v.chosen) },
        { label: 'true minimum', value: `${formatNumber(FORRESTER_MIN)} at 0.757` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 274} narrowAspect={1.6} build={buildEvaluations} />
        <ResponsiveChart aspect={720 / 183} narrowAspect={2.4} build={buildDensities} />
        <ResponsiveChart aspect={720 / 183} narrowAspect={2.4} build={buildRatio} />
      </div>
    </FigureFrame>
  )
}
