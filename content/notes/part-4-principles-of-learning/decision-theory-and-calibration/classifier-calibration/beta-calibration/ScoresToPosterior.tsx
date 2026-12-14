import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import {
  SCORE_GRID,
  SITUATIONS,
  SITUATION_LABELS,
  bestLogisticMap,
  betaMapAt,
  classDensities,
  expectedLogLoss,
  logisticMapAt,
  posteriorAt,
  presetOf,
  trueBetaMap,
  type Situation,
  type SituationName,
} from '../_shared/betaScores'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const PRESETS = [
  ...(Object.keys(SITUATIONS) as SituationName[]).map((value) => ({ value, label: SITUATION_LABELS[value] })),
  { value: 'custom' as const, label: 'your own', disabled: true },
]

const SHAPE_LADDER = [0.3, 0.5, 1, 2, 3, 5, 10]

const INITIAL: Situation & { query: number } = { ...SITUATIONS.overconfident, query: 0.9 }

/**
 * From two class score distributions to the calibration map: each class's scores are beta-distributed, so the true
 * posterior P(y = 1 | s) is a beta calibration map whose a, b and c follow in closed form from the shapes and the
 * prior. The best logistic calibration map under the same scores is drawn against it.
 */
export function ScoresToPosterior() {
  const { values, set } = useParams(INITIAL)
  const { alpha1, beta1, alpha0, beta0, prior, query } = values
  const situation = useMemo(() => ({ alpha1, beta1, alpha0, beta0, prior }), [alpha1, beta1, alpha0, beta0, prior])
  const preset = presetOf(situation) ?? 'custom'

  const r = useMemo(() => {
    const map = trueBetaMap(situation)
    const logistic = bestLogisticMap(situation)
    const dens = classDensities(situation, SCORE_GRID)
    const posterior = posteriorAt(situation, SCORE_GRID)
    const logisticCurve = logisticMapAt(logistic, SCORE_GRID)
    const gap = posterior.reduce((m, p, i) => Math.max(m, Math.abs(p - (logisticCurve[i] ?? 0))), 0)
    return {
      map,
      logistic,
      pos: dens.pos.map((v) => prior * v),
      neg: dens.neg.map((v) => (1 - prior) * v),
      posterior,
      betaCurve: betaMapAt(map, SCORE_GRID),
      logisticCurve,
      gap,
      lossTruth: expectedLogLoss(situation, (s) => posteriorAt(situation, s)),
      lossLogistic: expectedLogLoss(situation, (s) => logisticMapAt(logistic, s)),
    }
  }, [situation, prior])

  // Values at the query score.
  const at = useMemo(() => {
    const d = classDensities(situation, [query])
    return {
      pos: prior * (d.pos[0] ?? 0),
      neg: (1 - prior) * (d.neg[0] ?? 0),
      posterior: posteriorAt(situation, [query])[0] ?? Number.NaN,
      beta: betaMapAt(r.map, [query])[0] ?? Number.NaN,
      logistic: logisticMapAt(r.logistic, [query])[0] ?? Number.NaN,
    }
  }, [situation, prior, query, r])

  // The density axis: the curves' height away from the ends, where a shape below 1 sends a density to infinity.
  const densityTop = useMemo(() => {
    let top = 0
    SCORE_GRID.forEach((s, i) => {
      if (s > 0.02 && s < 0.98) top = Math.max(top, r.pos[i] ?? 0, r.neg[i] ?? 0)
    })
    return Math.max(1.15 * top, 0.5)
  }, [r])

  const t = useTokens()
  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'negatives $\\pi_0 p_0(s)$', x: SCORE_GRID, y: r.neg, colour: t.tab0, width: 2, area: 0.15 },
            { name: 'positives $\\pi_1 p_1(s)$', x: SCORE_GRID, y: r.pos, colour: t.tab1, width: 2, area: 0.15 },
          ]),
          points([
            { x: [query], y: [Math.min(at.neg, densityTop)], colour: t.tab0, size: 8 },
            { x: [query], y: [Math.min(at.pos, densityTop)], colour: t.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score s', limits: [0, 1] },
          y: { label: 'prior × density', limits: [0, densityTop] },
        },
      ),
    [r, t, query, at, densityTop],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'identity', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, dash: 'dashed' },
            { name: 'best logistic map', x: SCORE_GRID, y: r.logisticCurve, colour: t.tab3, width: 2 },
            { name: 'posterior $P(y = 1 \\mid s)$', x: SCORE_GRID, y: r.posterior, colour: t.fg, width: 3 },
            { name: 'beta map from a, b, c', x: SCORE_GRID, y: r.betaCurve, colour: t.tab2, width: 2, dash: 'dashed' },
          ]),
          points([
            { x: [query], y: [at.logistic], colour: t.tab3, size: 8 },
            { x: [query], y: [at.posterior], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'score s', limits: [0, 1] },
          y: { label: 'probability of the positive class', limits: [0, 1] },
        },
      ),
    [r, t, query, at],
  )

  const queryLine = (
    <DraggableLine
      colour={t.tab4}
      axis="x"
      value={query}
      onChange={(v) => set({ query: v })}
      min={0.01}
      max={0.99}
      step={0.01}
      label="score s"
    />
  )
  const shape = (label: string, key: 'alpha1' | 'beta1' | 'alpha0' | 'beta0') => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v } as Partial<Situation>)}
      min={0.1}
      max={20}
      log
      ladder={SHAPE_LADDER}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From two score distributions to the calibration map"
      caption={
        <MathText
          text={`Left: the scores of each class, weighted by its prior: negatives $\\pi_0 p_0(s)$ (blue) and positives $\\pi_1 p_1(s)$ (orange). Right: the true posterior $P(y = 1 \\mid s) = \\pi_1 p_1(s) / (\\pi_1 p_1(s) + \\pi_0 p_0(s))$ (ink), the beta calibration map with $a$, $b$, $c$ computed from the shapes and the prior (green, dashed), and the best logistic calibration map $\\sigma(\\gamma s + \\delta)$ under the same scores (amber). Change the shapes, the prior or the preset; drag the vertical line to move the score $s$ the readouts report. The opening state is an overconfident classifier: positives follow $\\Beta(1, 0.5)$ and pile up near 1, negatives follow $\\Beta(0.5, 1)$ and pile up near 0. Its posterior is the inverse sigmoid with $a = b = 0.5$ and $c = 0$, so a score of 0.9 means a 75% chance of a positive. The best logistic map is a sigmoid and reaches only 0.84 at $s = 1$, where the posterior reaches 1.`}
        />
      }
      controls={
        <>
          <Choice
            label="situation"
            value={preset as SituationName | 'custom'}
            options={PRESETS}
            onChange={(v) => {
              if (v !== 'custom') set(SITUATIONS[v])
            }}
            width="auto"
          />
          {shape('positives $\\alpha_1$', 'alpha1')}
          {shape('positives $\\beta_1$', 'beta1')}
          {shape('negatives $\\alpha_0$', 'alpha0')}
          {shape('negatives $\\beta_0$', 'beta0')}
          <NumberField
            label="prior $\pi_1 = P(y = 1)$"
            value={prior}
            onChange={(v) => set({ prior: v })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="score $s$"
            value={query}
            onChange={(v) => set({ query: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'a = α₁ − α₀', value: fmt(r.map.a), group: 'beta map' },
        { label: 'b = β₀ − β₁', value: fmt(r.map.b), group: 'beta map' },
        { label: 'c', value: fmt(r.map.c), group: 'beta map' },
        { label: 'π₀ p₀(s)', value: fmt(at.neg), colour: t.tab0, group: `at s = ${fmt(query, 2)}` },
        { label: 'π₁ p₁(s)', value: fmt(at.pos), colour: t.tab1, group: `at s = ${fmt(query, 2)}` },
        { label: 'posterior', value: fmt(at.posterior), colour: t.fg, group: `at s = ${fmt(query, 2)}` },
        { label: 'beta map', value: fmt(at.beta), colour: t.tab2, group: `at s = ${fmt(query, 2)}` },
        { label: 'logistic', value: fmt(at.logistic), colour: t.tab3, group: `at s = ${fmt(query, 2)}` },
        { label: 'γ, δ', value: `${fmt(r.logistic.gamma)}, ${fmt(r.logistic.delta)}`, group: 'best logistic map' },
        { label: 'largest gap', value: fmt(r.gap), group: 'best logistic map' },
        { label: 'log loss, posterior', value: fmt(r.lossTruth, 4), group: 'expected log loss (nats)' },
        { label: 'log loss, logistic', value: fmt(r.lossLogistic, 4), group: 'expected log loss (nats)' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildDensities} overlay={queryLine} />
        <ResponsiveChart square build={buildMap} overlay={queryLine} />
      </div>
    </FigureFrame>
  )
}
