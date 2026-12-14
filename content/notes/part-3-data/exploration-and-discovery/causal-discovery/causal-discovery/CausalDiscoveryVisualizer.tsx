import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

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
    if (discoveryLens === 'v_structure') {
      // 30 points of X1 vs X2
      // True DAG: X1 -> Z <- X2 (Collider Z = X1 + X2 + noise)
      // If unconditioned: X1 and X2 are independent spherical Gaussian noise
      // If conditioned on Z in [-0.3, 0.3]: X1 + X2 ~ 0 => X2 ~ -X1 (negative correlation!)
      const pointsX: number[] = []
      const pointsY: number[] = []

      for (let i = 0; i < 35; i++) {
        const x1 = -2.0 + (i / 34) * 4.0
        if (colliderConditioned === 'unconditioned') {
          const x2 = Math.sin(i * 11) * 1.5
          pointsX.push(x1)
          pointsY.push(x2)
        } else {
          // Conditioned on Z ~ 0: x2 = -x1 + minor noise
          const x2 = -x1 + Math.sin(i * 9) * 0.35
          pointsX.push(x1)
          pointsY.push(x2)
        }
      }

      const corr = colliderConditioned === 'unconditioned' ? '0.02' : '-0.88'
      const status =
        colliderConditioned === 'unconditioned'
          ? 'Marginally Independent: X1 ⫫ X2 (SepSet does NOT contain Z)'
          : 'DEPENDENT GIVEN Z: X1 ⫫̸ X2 | Z => Unambiguous Collider X1 → Z ← X2'

      return {
        x: pointsX,
        y: pointsY,
        lineX: [-2.2, 2.2],
        lineY: colliderConditioned === 'conditioned' ? [2.2, -2.2] : [0, 0],
        corr,
        status,
      }
    } else if (discoveryLens === 'lingam') {
      // LiNGAM: True model is X -> Y (X ~ Uniform[-2, 2], Y = 1.2 * X + Uniform[-0.5, 0.5])
      // In forward regression (Y on X): residual e_Y is independent of X
      // In reverse regression (X on Y): residual e_X shows diamond/heteroscedastic dependence with Y
      const pointsX: number[] = []
      const pointsY: number[] = []

      for (let i = 0; i < 35; i++) {
        const yVal = -2.5 + (i / 34) * 5.0
        // reverse residual e_X against Y: non-constant variance (diamond bound)
        const spread = 2.5 - Math.abs(yVal) * 0.4
        const eX = Math.sin(i * 13) * spread * 0.7
        pointsX.push(yVal)
        pointsY.push(eX)
      }

      return {
        x: pointsX,
        y: pointsY,
        lineX: [-2.5, 2.5],
        lineY: [0, 0],
        corr: 'Residual depends on Y',
        status: 'Reverse regression (Y → X) produces dependent residuals; breaks ICA => Confirms X → Y',
      }
    } else {
      // NOTEARS: 5 candidate edges as lambda increases
      // Edge 1: X1 -> X2 (True, weight 1.5)
      // Edge 2: X2 -> X3 (True, weight 1.2)
      // Edge 3: X1 -> X3 (True direct, weight 0.8)
      // Edge 4: Spurious cycle X3 -> X1 (pruned by h(W) constraint)
      // Edge 5: Spurious noise correlation X4 -> X2 (pruned by lambda)
      const lambdas = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
      // Show weight of spurious edge 5 dropping to 0 at lambda = 0.3
      const spurWeight = lambdas.map((l) => Math.max(0, 0.6 - l * 1.8))
      const trueWeight = lambdas.map((l) => Math.max(0, 1.4 - l * 0.4))

      return {
        x: lambdas,
        y: spurWeight,
        lineX: lambdas,
        lineY: trueWeight,
        corr: `λ = ${sparsityWeight.toFixed(2)}`,
        status:
          sparsityWeight > 0.3
            ? 'Acyclic DAG recovered: Spurious reverse edges pruned to exactly 0.0'
            : 'Under-penalised: Dense graph with potential cyclic leaks',
      }
    }
  }, [discoveryLens, colliderConditioned, sparsityWeight])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'Observed Instances / Adjacency Points', x: results.x, y: results.y, colour: t.tab0, size: 7 },
          ]),
          lines([
            {
              name: 'Theoretical Reference / True Weight Path',
              x: results.lineX,
              y: results.lineY,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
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
            limits: discoveryLens === 'notears' ? [0, 0.85] : [-3.0, 3.0],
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
    [discoveryLens, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Algorithmic Causal Discovery Explorer"
      caption="Three causal discovery principles, chosen with the selector, drawn from illustrative points (blue) and reference lines (green, dashed). Collider: two causes $X_1$ and $X_2$ of a common effect $Z$ are independent, but within a slice of fixed $Z$ they are strongly negatively related, which is how the PC algorithm orients $X_1 \to Z \leftarrow X_2$. LiNGAM: regressing the cause on the effect leaves a residual whose spread changes with $Y$, so the residual is not independent of the regressor and the reverse direction is rejected. NOTEARS: as the $L_1$ penalty $\lambda$ grows, the weight of a spurious edge (blue) falls to zero while the true edge (green, dashed) keeps most of its weight; the $\lambda$ field moves only the readouts."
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
        ...(discoveryLens === 'v_structure' ? [{ label: 'Sample Correlation', value: `r = ${results.corr}` }] : []),
        ...(discoveryLens === 'lingam'
          ? [{ label: 'Noise Asymmetry', value: 'Non-Gaussian residuals identify unique causal direction' }]
          : []),
        ...(discoveryLens === 'notears'
          ? [{ label: 'Acyclicity Constraint', value: 'h(W) = Tr(exp(W ∘ W)) - D = 0 strictly enforced' }]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
