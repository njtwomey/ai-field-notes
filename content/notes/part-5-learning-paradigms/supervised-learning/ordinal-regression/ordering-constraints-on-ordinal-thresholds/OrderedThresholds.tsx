import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { useClassColors } from '../_shared/classColor'
import { softplus } from '../_shared/ordinal'
import { expit } from 'omai-engine/numerics/special'
import { brentq } from 'omai-engine/numerics/roots'
import { item } from 'omai-engine/tensor'

/** The worked example: class k (1-based) sits at score k − 1; classes 1, 3 and 4 have three examples each. */
const SCORES = [0, 1, 2, 3]
const K = SCORES.length
const X_RANGE: [number, number] = [-1, 4]
const MAX_N2 = 4

const countsFor = (n2: number) => [3, n2, 3, 3]

/**
 * ∂L/∂θₖ for the logistic immediate-threshold loss: θₖ (0-based k) sees class k below it and class k + 1 above it.
 * It depends on θₖ alone and increases with it.
 */
const grad = (n: number[], k: number, t: number) =>
  -n[k] * item(expit(SCORES[k] - t)) + n[k + 1] * item(expit(t - SCORES[k + 1]))

function lossOf(n: number[], th: number[]) {
  let total = 0
  th.forEach((t, k) => {
    if (n[k] > 0) total += n[k] * softplus(SCORES[k] - t)
    if (n[k + 1] > 0) total += n[k + 1] * softplus(t - SCORES[k + 1])
  })
  return total
}

/** The root of an increasing function, bracketed in [−20, 20]. */
const root = (f: (t: number) => number) => brentq(f, -20, 20, { xtol: 1e-14 }).root

/** A threshold fitted alone. With one of its two classes empty, the loss keeps falling and the fit runs off to ±∞. */
function separate(n: number[], k: number) {
  if (n[k] === 0) return -Infinity
  if (n[k + 1] === 0) return Infinity
  return root((t) => grad(n, k, t))
}

type Fit = { separate: number[]; constrained: number[]; mu: number[]; lossSeparate: number; lossConstrained: number }

/**
 * Both fits, exactly. The loss is a sum of one convex term per threshold, so the ordered optimum is found by pooling
 * adjacent violators: merge neighbouring blocks whose values are out of order and give each block the root of its
 * summed derivative. The multipliers then follow from stationarity, μₖ = −(∂₁L + … + ∂ₖL).
 */
function fit(n2: number): Fit {
  const n = countsFor(n2)
  const sep = Array.from({ length: K - 1 }, (_, k) => separate(n, k))
  const blocks: { ks: number[]; value: number }[] = []
  sep.forEach((value, k) => {
    blocks.push({ ks: [k], value })
    while (blocks.length > 1 && blocks[blocks.length - 2].value > blocks[blocks.length - 1].value) {
      const last = blocks.pop()!
      const prev = blocks.pop()!
      const ks = [...prev.ks, ...last.ks]
      blocks.push({ ks, value: root((t) => ks.reduce((s, j) => s + grad(n, j, t), 0)) })
    }
  })
  const constrained = blocks.flatMap((b) => b.ks.map(() => b.value))
  const mu: number[] = []
  let push = 0
  for (let k = 0; k < K - 2; k++) {
    push -= grad(n, k, constrained[k])
    // Clip the rounding error of an inactive constraint, whose multiplier is exactly zero.
    mu.push(push > 1e-9 ? push : 0)
  }
  return {
    separate: sep,
    constrained,
    mu,
    lossSeparate: lossOf(n, sep),
    lossConstrained: lossOf(n, constrained),
  }
}

const FITS = Array.from({ length: MAX_N2 + 1 }, (_, n2) => fit(n2))

const clampX = (t: number) => Math.min(X_RANGE[1], Math.max(X_RANGE[0], t))
const show = (t: number) => (t === Infinity ? '+∞' : t === -Infinity ? '−∞' : formatNumber(t))
const sub = (k: number) => '₀₁₂₃₄₅₆₇₈₉'[k]

/** A threshold drawn across the rows of the two classes it separates: θₖ spans rows k and k + 1. */
const thresholdLine = (t: number, k: number) => ({ x: [clampX(t), clampX(t)], y: [k + 0.6, k + 2.4] })

/**
 * The worked example with a shrinking class 2. The separate fits (dashed) cross once class 2 is small enough; the
 * constrained fit (solid) merges the two thresholds instead, and the multiplier of that constraint rises from zero.
 */
export function OrderedThresholds() {
  const t = useTokens()
  const { values: state, set } = useParams({ n2: 1 })
  const colors = useClassColors(K)
  const f = FITS[state.n2]
  const crossed = f.separate.slice(0, -1).map((v, k) => v > f.separate[k + 1])
  const active = f.mu.map((m) => m > 0)

  const classPoints = useMemo(
    () =>
      countsFor(state.n2).flatMap((count, c) =>
        count === 0
          ? []
          : [
              {
                name: `class ${c + 1}`,
                x: Array.from({ length: count }, () => SCORES[c]),
                // Examples at the same score are stacked within their class's row, so the count is visible.
                y: Array.from({ length: count }, (_, j) => c + 1 + (j - (count - 1) / 2) * 0.2),
                colour: colors[c],
              },
            ],
      ),
    [state.n2, colors],
  )

  const thresholdCurves = useMemo((): Curve[] => {
    const { separate: sep, constrained } = FITS[state.n2]
    const isCrossed = (k: number) => (k > 0 && sep[k - 1] > sep[k]) || (k < sep.length - 1 && sep[k] > sep[k + 1])
    return [
      ...sep.map((v, k): Curve => ({
        name: isCrossed(k) ? 'separate fit, crossed' : 'separate fit',
        dash: 'dashed',
        // Amber marks a crossed fit: a warning that reads apart from the blue-to-red class colours.
        ...(isCrossed(k) ? { colour: t.tab3 } : { colour: t.muted, width: 1, opacity: 0.7 }),
        ...thresholdLine(v, k),
      })),
      ...constrained.map((v, k): Curve => ({ name: 'constrained fit', colour: t.fg, ...thresholdLine(v, k) })),
    ]
  }, [state.n2, t])

  const crossedText = crossed.flatMap((c, k) =>
    c ? [`θ${sub(k + 1)} = ${show(f.separate[k])} > θ${sub(k + 2)} = ${show(f.separate[k + 1])}`] : [],
  )
  const mergedText = active.flatMap((a, k) =>
    a ? [`θ${sub(k + 1)} = θ${sub(k + 2)} = ${formatNumber(f.constrained[k])}, so class ${k + 2} is merged away`] : [],
  )
  const activeSet = active.flatMap((a, k) => (a ? [`θ${sub(k + 1)} = θ${sub(k + 2)}`] : []))

  const buildRows = useCallback(
    (fig: Figure) =>
      cartesian([points(classPoints), lines(thresholdCurves)], {
        figure: fig,
        x: { label: 'score $s$', limits: X_RANGE },
        y: { label: 'class', limits: [0.4, K + 0.6] },
      }),
    [classPoints, thresholdCurves],
  )
  const buildMu = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            f.mu.map((m, k) => ({
              name: '$\\mu_k$',
              colour: t.tab0,
              opacity: 0.85,
              edges: false,
              points: [
                [k + 1 - 0.4, 0],
                [k + 1 + 0.4, 0],
                [k + 1 + 0.4, m],
                [k + 1 - 0.4, m],
              ] as [number, number][],
            })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'constraint $k$',
            limits: [0.5, K - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: '$\\mu_k$', limits: [0, 1] },
        },
      ),
    [f, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ordering constraint and its multiplier"
      caption={
        <MathText text="The worked example: one row per class, with the examples at their scores; the slider sets how many examples class 2 has. Each dashed line is a threshold fitted on its own to the two classes it separates, drawn across their two rows (grey, or amber where it crosses a neighbour). Each solid ink line is the constrained fit, with $\theta_1 \le \theta_2 \le \theta_3$ imposed. Move the slider left. With two or more class-2 examples the two fits agree and every multiplier is 0. With one, the dashed $\theta_1$ and $\theta_2$ cross, the solid ones merge instead, and the multiplier $\mu_1$ rises above 0. With none, the dashed pair runs off to $\pm\infty$ (drawn at the edges) and $\mu_1$ rises further. The blue bars show $\mu_1$ and $\mu_2$; $\mu_2$ stays 0 because $\theta_2 < \theta_3$ throughout." />
      }
      controls={
        <NumberField
          label="examples in class 2"
          integer
          value={state.n2}
          onChange={(v) => set({ n2: v })}
          min={0}
          max={MAX_N2}
          step={1}
        />
      }
      readouts={[
        { label: 'loss, separate fits', value: formatNumber(f.lossSeparate) },
        { label: 'loss, constrained', value: formatNumber(f.lossConstrained) },
        { label: 'active set', value: activeSet.length ? activeSet.join(', ') : 'none' },
        ...f.mu.map((m, k) => ({ label: `μ${sub(k + 1)}${active[k] ? ' (active)' : ''}`, value: formatNumber(m) })),
        {
          label: 'μₖ(θₖ₊₁ − θₖ)',
          value: f.mu.map((m, k) => formatNumber(m * (f.constrained[k + 1] - f.constrained[k]))).join(', '),
        },
      ]}
    >
      <div className="flex flex-col gap-0.5 text-xs text-muted-foreground">
        <span>
          separate fits:{' '}
          {crossedText.length ? (
            <span className="font-medium text-foreground">{crossedText.join('; ')}, crossed</span>
          ) : (
            'ordered'
          )}
        </span>
        <span>
          constrained fit:{' '}
          {mergedText.length ? (
            <span className="font-medium text-foreground">{mergedText.join('; ')}</span>
          ) : (
            'ordered, no constraint active'
          )}
        </span>
      </div>
      <div className="flex flex-col gap-2">
        <div role="img" aria-label="Examples of four classes on a score axis with separate and constrained thresholds">
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildRows} />
        </div>
        <div role="img" aria-label="Multipliers of the ordering constraints">
          <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildMu} />
        </div>
      </div>
    </FigureFrame>
  )
}
