import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { mcpPenalty, scadPenalty } from 'omai-engine/losses'
import { proxHardThreshold, proxL1, proxMcp, proxScad } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, mean, reshape, square, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'

type ThresholdRule = 'hard' | 'soft' | 'scad' | 'mcp'
const Z = Array.from({ length: 401 }, (_, i) => -5 + i * 0.025)
const THETA = Array.from({ length: 241 }, (_, i) => i * 0.025)
const TRUE = Array.from({ length: 61 }, (_, i) => i * 0.1)
const DRAWS = 4000
const RULES: { rule: ThresholdRule; name: string; slot: number }[] = [
  { rule: 'hard', name: 'hard ($L^0$)', slot: 0 },
  { rule: 'soft', name: 'soft ($L^1$, lasso)', slot: 1 },
  { rule: 'scad', name: 'SCAD', slot: 2 },
  { rule: 'mcp', name: 'MCP', slot: 3 },
]
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const slotOf = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/** The concavity of a rule: SCAD's a, MCP's γ (unused by the others). */
type Concavity = { readonly aScad: number; readonly gammaMcp: number }

/**
 * The estimate of rule `rule` at each z, the proximal map of its penalty at unit step: `proxHardThreshold` (λ²/2 · 1[w ≠
 * 0]), `proxL1` (λ|w|), `proxScad` and `proxMcp`.
 */
function threshold(rule: ThresholdRule, z: Value | readonly number[], lambda: number, c: Concavity): Value {
  if (rule === 'soft') return proxL1(z, lambda)
  if (rule === 'hard') return proxHardThreshold(z, 1, lambda)
  if (rule === 'scad') return proxScad(z, 1, lambda, c.aScad)
  return proxMcp(z, 1, lambda, c.gammaMcp)
}

/** The penalty p(|w|) of a rule at one coefficient size. */
function penaltyAt(rule: ThresholdRule, w: number, lambda: number, c: Concavity): number {
  if (rule === 'soft') return lambda * Math.abs(w)
  if (rule === 'hard') return w === 0 ? 0 : 0.5 * lambda * lambda
  if (rule === 'scad') return item(scadPenalty([w], { strength: lambda, a: c.aScad }))
  return item(mcpPenalty([w], { strength: lambda, gamma: c.gammaMcp }))
}

/** One noise draw per column, shared by every true value: z = θ + ε as a [61, 4000] array. */
const NOISE = reshape(new Generator(keyFromPath(0, 'thresholding-risk')).normal([DRAWS]), [1, DRAWS])
const THETA_COLUMN = reshape(tensor(TRUE), [TRUE.length, 1])
const OBSERVED = add(THETA_COLUMN, NOISE)

/**
 * The thresholding rules of four sparsity penalties (`proxHardThreshold`, `proxL1`, `proxScad`, `proxMcp`), their
 * penalties (`scadPenalty`, `mcpPenalty`), and their risk for z ~ N(θ, 1) by simulation with common noise, against
 * least squares.
 */
export function ThresholdingRules() {
  const { values: state, set } = useParams({ lambda: 1, gammaMcp: 3, aScad: 3.7 })
  const { lambda, gammaMcp, aScad } = state
  const curves = useMemo(
    () =>
      RULES.map(({ rule }) => ({
        rule: Array.from(toFlat(threshold(rule, Z, lambda, { aScad, gammaMcp }))),
        penalty: THETA.map((w) => penaltyAt(rule, w, lambda, { aScad, gammaMcp })),
      })),
    [lambda, gammaMcp, aScad],
  )
  // The risk reruns once the controls come to rest: E(Θ(z) − θ)² per θ, averaged over the draws in one call per rule.
  const inputs = useMemo(() => ({ lambda, gammaMcp, aScad }), [lambda, gammaMcp, aScad])
  const settled = useSettled(inputs)
  const risk = useMemo(
    () =>
      RULES.map(({ rule }) =>
        Array.from(toFlat(mean(square(sub(threshold(rule, OBSERVED, settled.lambda, settled), THETA_COLUMN)), 1))),
      ),
    [settled],
  )
  const stale = settled !== inputs
  const at = (k: number, theta: number) => risk[k][Math.round(theta * 10)]

  const penaltyRange = useHeldRange(
    fitRange(
      curves.flatMap((c) => c.penalty),
      [0, 1],
    ),
    'penalty',
  )
  const riskRange = useHeldRange(fitRange([1, ...risk.flat()], [0, 1]), 'risk')
  const t = useTokens()
  const buildRule = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'least squares', x: [-5, 5], y: [-5, 5], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            ...RULES.map(({ name, slot }, k) => ({ name, x: Z, y: curves[k].rule, colour: slotOf(t, slot), width: 2 })),
          ]),
        ],
        {
          figure: fig,
          title: 'thresholding rule $\\Theta(z)$',
          aspect: 'equal',
          x: { label: 'least-squares coefficient $z$', limits: [-5, 5] },
          y: { label: 'estimate $\\Theta(z)$', limits: [-5, 5] },
        },
      ),
    [curves, t],
  )
  const buildPenalty = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            RULES.map(({ name, slot }, k) => ({
              name,
              x: THETA,
              y: curves[k].penalty,
              colour: slotOf(t, slot),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'penalty $p(|w|)$',
          x: { label: 'coefficient size $|w|$', limits: [0, 6] },
          y: { label: 'penalty $p(|w|)$', limits: penaltyRange },
        },
      ),
    [curves, penaltyRange, t],
  )
  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'least squares', x: [0, 6], y: [1, 1], colour: t.fg, width: 2, dash: 'dashed' },
            ...RULES.map(({ name, slot }, k) => ({
              name,
              x: TRUE,
              y: risk[k],
              colour: slotOf(t, slot),
              width: 2,
              opacity: stale ? 0.4 : 1,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'risk against the true value',
          x: { label: 'true coefficient $\\theta$ (noise $\\sigma = 1$)', limits: [0, 6] },
          y: { label: 'risk $\\expect(\\Theta(z) - \\theta)^2$', limits: riskRange },
        },
      ),
    [risk, stale, riskRange, t],
  )
  const dragLambda = (x: number) => set({ lambda: Math.max(0.2, Math.min(3, Math.round(Math.abs(x) * 20) / 20)) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thresholding rules of sparsity penalties"
      caption="Left: the estimate each penalty gives a coefficient whose least-squares value is $z$, with orthonormal features (the solution of $\tfrac{1}{2}(z - w)^2 + p(|w|)$); the grey dashed diagonal is least squares. Hard thresholding (blue) keeps or kills; soft thresholding (orange) kills small values and moves every other one towards zero by $\lambda$; SCAD (green) and MCP (amber) kill small values, are continuous, and return to the diagonal beyond $a\lambda$ and $\gamma\lambda$. Middle: the penalties. The lasso's keeps rising; SCAD and MCP level off, so large coefficients pay no extra and are not shrunk. Right: the risk of each rule when $z \sim \Gauss(\theta, 1)$, estimated from 4,000 common noise draws per $\theta$, against the risk 1 of least squares (ink, dashed). Soft thresholding wins near $\theta = 0$ and loses $\lambda^2$ for large $\theta$; the others recover risk 1 for large $\theta$, and every rule is worse than least squares near the threshold. Drag the vertical line on the left to move $\lambda$."
      controls={
        <>
          <NumberField
            label="threshold $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.2}
            max={3}
            step={0.05}
          />
          <NumberField
            label="MCP concavity $\gamma$"
            value={gammaMcp}
            onChange={(v) => set({ gammaMcp: v })}
            min={1.2}
            max={8}
            step={0.1}
          />
          <NumberField
            label="SCAD concavity $a$"
            value={aScad}
            onChange={(v) => set({ aScad: v })}
            min={2.2}
            max={8}
            step={0.1}
          />
        </>
      }
      readouts={RULES.map(({ name }, k) => ({
        label: `${name}: risk at $\\theta$ = 0 / 2 / 5`,
        value: `${fmt(at(k, 0))} / ${fmt(at(k, 2))} / ${fmt(at(k, 5))}`,
      }))}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildRule}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={lambda}
              onChange={dragLambda}
              min={0.2}
              max={3}
              step={0.05}
              label="λ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildPenalty} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildRisk} />
      </div>
    </FigureFrame>
  )
}
