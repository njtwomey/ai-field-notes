import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { distanceCorrelation, pearson } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

type DiscoveryLens = 'v_structure' | 'lingam' | 'notears'

const DISCOVERY_LENS_OPTIONS: { value: DiscoveryLens; label: string }[] = [
  { value: 'v_structure', label: 'PC Algorithm: Collider (v-Structure) Conditioning' },
  { value: 'lingam', label: 'LiNGAM: Non-Gaussian Residual Asymmetry ($X \\to Y$ vs $Y \\to X$)' },
  { value: 'notears', label: 'NOTEARS: Continuous Acyclicity & Sparsity Pruning' },
]

type ColliderConditioned = 'unconditioned' | 'conditioned'

const COLLIDER_CONDITIONED_OPTIONS: { value: ColliderConditioned; label: string }[] = [
  { value: 'unconditioned', label: 'Unconditioned: $P(X_1, X_2)$ (Marginally Independent)' },
  { value: 'conditioned', label: 'Conditioned on $Z$: $P(X_1, X_2 \\mid Z = z)$ (Induced Collider Bias)' },
]

export function CausalDiscoveryVisualizer() {
  const { values: state, set } = useParams({
    discoveryLens: 'v_structure' as DiscoveryLens,
    colliderConditioned: 'unconditioned' as ColliderConditioned,
    sparsityWeight: 0.35,
  })

  const { discoveryLens, colliderConditioned, sparsityWeight } = state

  const results = useMemo(() => {
    const g = new Generator(keyFromPath(3, ['v_structure', 'lingam', 'notears'].indexOf(discoveryLens)))
    if (discoveryLens === 'v_structure') {
      // True DAG X1 -> Z <- X2 with Z = X1 + X2 + noise. Unconditioned: the first 150 draws. Conditioned: the draws
      // whose Z falls in [-0.3, 0.3], a slice in which X1 + X2 is near zero.
      const n = 600
      const x1 = Array.from(toFlat(g.normal([n], 0, 1)))
      const x2 = Array.from(toFlat(g.normal([n], 0, 1)))
      const e = Array.from(toFlat(g.normal([n], 0, 0.3)))
      const keep =
        colliderConditioned === 'unconditioned'
          ? x1.map((_, i) => i < 150)
          : x1.map((v, i) => Math.abs(v + x2[i] + e[i]) <= 0.3)
      const xs = x1.filter((_, i) => keep[i])
      const ys = x2.filter((_, i) => keep[i])
      const r = pearson(xs, ys).statistic
      return {
        x: xs,
        y: ys,
        lineX: [-2.5, 2.5],
        lineY: colliderConditioned === 'conditioned' ? [2.5, -2.5] : [0, 0],
        stat: `r = ${r.toFixed(2)} over ${xs.length} points`,
        status:
          colliderConditioned === 'unconditioned'
            ? 'X1 and X2 independent: Z is not in their separating set'
            : 'X1 and X2 dependent given Z: orient the collider X1 -> Z <- X2',
      }
    } else if (discoveryLens === 'lingam') {
      // True model X -> Y with X ~ Uniform[-1, 1] and Y = X + Uniform[-1, 1]. Regress each on the other and
      // compare each residual's dependence on its regressor (distance correlation, zero only under independence).
      const n = 300
      const x = Array.from(toFlat(g.uniform([n], -1, 1)))
      const noise = Array.from(toFlat(g.uniform([n], -1, 1)))
      const y = x.map((v, i) => v + noise[i])
      const residual = (a: number[], b: number[]) => {
        const fit = linearModel({ alpha: 0 }).fit({ x: b.map((v) => [v]), y: a }).params
        return a.map((v, i) => v - fit.intercept - (fit.coef[0] ?? 0) * b[i])
      }
      const eY = residual(y, x)
      const eX = residual(x, y)
      const forward = distanceCorrelation(eY, x).value
      const reverse = distanceCorrelation(eX, y).value
      return {
        x: y,
        y: eX,
        lineX: [-3, 3],
        lineY: [0, 0],
        stat: `forward ${forward.toFixed(2)}, reverse ${reverse.toFixed(2)}`,
        status:
          reverse > forward
            ? 'the reverse residual depends on Y more: infer X -> Y'
            : 'the forward residual depends on X more: infer Y -> X',
      }
    } else {
      // NOTEARS: the weight of a true edge and of a spurious edge as the L1 penalty grows (illustrative rates)
      const lambdas = Array.from({ length: 81 }, (_, i) => i / 100)
      const spur = (l: number) => Math.max(0, 0.6 - l * 1.8)
      const truth = (l: number) => Math.max(0, 1.4 - l * 0.4)
      return {
        x: lambdas,
        y: lambdas.map(spur),
        lineX: lambdas,
        lineY: lambdas.map(truth),
        stat: `spurious ${spur(sparsityWeight).toFixed(2)}, true ${truth(sparsityWeight).toFixed(2)}`,
        status:
          spur(sparsityWeight) === 0
            ? 'spurious edge pruned to zero; the true edge survives'
            : 'under-penalised: the spurious edge is still in the graph',
        at: { x: sparsityWeight, spur: spur(sparsityWeight), truth: truth(sparsityWeight) },
      }
    }
  }, [discoveryLens, colliderConditioned, sparsityWeight])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          discoveryLens === 'notears'
            ? lines([{ name: 'spurious edge weight', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }])
            : points([
                {
                  name: discoveryLens === 'lingam' ? 'reverse residual against $Y$' : 'sampled points',
                  x: results.x,
                  y: results.y,
                  colour: t.tab0,
                  size: 5,
                },
              ]),
          lines([
            {
              name:
                discoveryLens === 'notears'
                  ? 'true edge weight'
                  : discoveryLens === 'lingam'
                    ? 'zero residual'
                    : colliderConditioned === 'conditioned'
                      ? '$X_2 = -X_1$'
                      : '$X_2 = 0$',
              x: results.lineX,
              y: results.lineY,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          ...(results.at
            ? [
                points([
                  {
                    name: 'weights at the chosen $\\lambda$',
                    x: [results.at.x, results.at.x],
                    y: [results.at.spur, results.at.truth],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Causal Discovery Geometry',
          x: {
            label:
              discoveryLens === 'v_structure'
                ? 'Variable $X_1$'
                : discoveryLens === 'lingam'
                  ? 'Target Variable $Y$ (Reverse Predictor)'
                  : 'L1 Regularisation Penalty ($\\lambda$)',
            limits: discoveryLens === 'notears' ? [0, 0.8] : [-3.0, 3.0],
          },
          y: {
            label:
              discoveryLens === 'v_structure'
                ? 'Variable $X_2$'
                : discoveryLens === 'lingam'
                  ? 'Reverse Residual $\\varepsilon_X$ (Conditioned on $Y$)'
                  : 'Learned Adjacency Matrix Weight ($W_{ij}$)',
            limits: discoveryLens === 'notears' ? [0, 1.6] : [-3.0, 3.0],
          },
        },
      ),
    [discoveryLens, colliderConditioned, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Algorithmic Causal Discovery Explorer"
      caption="Three causal discovery principles, chosen with the selector, drawn as blue points or curves with green dashed references. Collider: $X_1$ and $X_2$ are independent standard normals and cause $Z = X_1 + X_2 + \varepsilon$; the unconditioned view shows 150 draws, the conditioned view the draws with $|Z| \le 0.3$, in which $X_2 \approx -X_1$; the strong negative correlation within the slice is how the PC algorithm orients $X_1 \to Z \leftarrow X_2$. LiNGAM: with $X$ uniform on $[-1, 1]$ and $Y = X$ plus noise uniform on $[-1, 1]$, regressing the cause on the effect leaves a residual (plotted against $Y$) that is uncorrelated with $Y$ but whose spread changes with it; its distance correlation with the regressor exceeds that of the forward residual, so the reverse direction is rejected. NOTEARS: as the $L_1$ penalty $\lambda$ grows, the weight of a spurious edge (blue) falls to zero at $\lambda = 1/3$ while the true edge (green, dashed) keeps most of its weight, from illustrative rates; the ink diamonds mark the chosen $\lambda$, and the orange line can be dragged to change it."
      controls={
        <>
          <Select
            label="causal discovery mechanism"
            value={state.discoveryLens}
            options={DISCOVERY_LENS_OPTIONS}
            onChange={(v) => set({ discoveryLens: v })}
          />
          <Select
            label="conditioning state on collider $Z$"
            value={state.colliderConditioned}
            options={COLLIDER_CONDITIONED_OPTIONS}
            onChange={(v) => set({ colliderConditioned: v })}
          />
          <NumberField
            label="L1 regularisation penalty $\lambda$"
            value={state.sparsityWeight}
            onChange={(v) => set({ sparsityWeight: v })}
            min={0.05}
            max={0.8}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Discovery Principle', value: results.status },
        {
          label:
            discoveryLens === 'v_structure'
              ? 'sample correlation'
              : discoveryLens === 'lingam'
                ? 'distance correlation of residual and regressor'
                : 'edge weights',
          value: results.stat,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          discoveryLens === 'notears' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={sparsityWeight}
              onChange={(v) => set({ sparsityWeight: Math.round(v * 20) / 20 })}
              min={0.05}
              max={0.8}
              step={0.05}
              label="L1 penalty lambda"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
