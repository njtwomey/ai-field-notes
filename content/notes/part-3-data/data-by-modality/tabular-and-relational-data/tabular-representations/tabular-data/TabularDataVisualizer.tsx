import { useCallback, useMemo, type ReactNode } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type Mode = 'tree_vs_neural' | 'numerical_embeddings' | 'column_interactions'

const MODES: { value: Mode; label: string }[] = [
  { value: 'tree_vs_neural', label: 'Decision Boundaries: GBDT Step vs Neural Smooth (Grinsztajn 2022)' },
  { value: 'numerical_embeddings', label: 'Numerical Feature Tokenization: Linear vs PLE (Gorishniy 2022)' },
  { value: 'column_interactions', label: 'FT-Transformer Column Attention Strengths (Gorishniy 2021)' },
]

/** A readout label led by a coloured dot (the mark aifn's Readout drew for its colour). */
function dotted(label: ReactNode, colour: string): ReactNode {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ background: colour }} />
      {label}
    </span>
  )
}

export function TabularDataVisualizer() {
  const tk = useTokens()
  const { values, set } = useParams({ visualizerMode: 'tree_vs_neural' as Mode, rotationAngle: 0, embeddingBins: 5 })

  const { visualizerMode, rotationAngle, embeddingBins } = values

  const results = useMemo(() => {
    if (visualizerMode === 'tree_vs_neural') {
      // Feature x1 from 0 to 10
      const x1 = [0, 1, 2, 3, 3.01, 5, 6, 6.01, 8, 9, 10]
      // GBDT step-function boundary on x2: axis-aligned thresholds at x1 = 3 and x1 = 6
      const treeBoundary = [2.0, 2.0, 2.0, 2.0, 6.5, 6.5, 6.5, 4.0, 4.0, 4.0, 4.0]
      // Neural network smooth boundary: sigmoid transition
      const neuralBoundary = x1.map((x) => 2.0 + 4.5 / (1 + Math.exp(-1.8 * (x - 4.5))))

      // When coordinate system is rotated by theta, tree efficiency degrades sharply
      const treeAccuracy = Math.max(55, 92 - rotationAngle * 0.75)
      const neuralAccuracy = 84.5 // rotation invariant

      return {
        x: x1,
        y: treeBoundary,
        baseline: neuralBoundary,
        stat1: `Axis rotation theta = ${rotationAngle}°`,
        stat2: `GBDT accuracy: ${treeAccuracy.toFixed(1)}%`,
        stat3: `Neural accuracy: ${neuralAccuracy.toFixed(1)}%`,
        warning:
          rotationAngle > 20
            ? 'Axis rotation destroys GBDT axis-aligned efficiency; neural networks remain rotation-invariant'
            : 'Natural unrotated tabular features strongly favor axis-aligned decision tree splits',
        axisXLabel: 'Continuous Feature x_1 (e.g. Normalised Age)',
        axisYLabel: 'Continuous Feature x_2 Decision Boundary (e.g. Income Threshold)',
        xRange: [0, 10] as [number, number],
        yRange: [0, 8] as [number, number],
      }
    } else if (visualizerMode === 'numerical_embeddings') {
      // Continuous input feature x from 0 to 1
      const xs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
      const K = embeddingBins

      // Linear embedding response: w * x
      const linearResp = xs.map((x) => x * 10)
      // Piecewise Linear / Periodic embedding response: capturing periodic or multi-modal jumps
      const pleResp = xs.map((x) => 5 * Math.sin(x * K * Math.PI) + 5 * x)

      return {
        x: xs.map((x) => x * 100),
        y: pleResp,
        baseline: linearResp,
        stat1: `PLE bins K = ${K}`,
        stat2: 'Non-linear continuous expressivity',
        stat3: 'Captures multi-modal target jumps',
        warning:
          'Scalar linear projection cannot represent non-monotonic relationships; PLE tokenizes continuous features',
        axisXLabel: 'Raw Continuous Feature Value x (%)',
        axisYLabel: 'Embedded Dimension Activation Response',
        xRange: [0, 100] as [number, number],
        yRange: [-6, 16] as [number, number],
      }
    } else {
      // 6 tabular columns: 1: Age, 2: Income, 3: Education, 4: CreditScore, 5: LoanAmount, 6: DebtRatio
      const cols = [1, 2, 3, 4, 5, 6]
      // Learned self-attention weights from Target Column "LoanAmount" (Col 5) to other columns
      const attentionWeights = [12.0, 38.5, 8.2, 26.4, 10.0, 4.9]
      const uniformFlat = cols.map(() => 100 / 6)

      return {
        x: cols,
        y: attentionWeights,
        baseline: uniformFlat,
        stat1: 'Top interaction: Income -> LoanAmount (38.5%)',
        stat2: 'Secondary: CreditScore (26.4%)',
        stat3: 'FT-Transformer pairwise self-attention',
        warning: 'FT-Transformer automatically discovers pairwise non-linear interactions across column tokens',
        axisXLabel: 'Column Token (1: Age, 2: Income, 3: Education, 4: Credit, 5: Loan, 6: Debt)',
        axisYLabel: 'Learned Multi-Head Attention Weight (%)',
        xRange: [0.5, 6.5] as [number, number],
        yRange: [0, 45] as [number, number],
      }
    }
  }, [visualizerMode, rotationAngle, embeddingBins])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'tree_vs_neural'
                  ? 'Smooth Neural Network Boundary'
                  : visualizerMode === 'numerical_embeddings'
                    ? 'Naive Scalar Linear Projection'
                    : 'Uniform Random Attention Baseline',
              x: results.x,
              y: results.baseline,
              colour: tk.tab2,
              dash: 'dashed',
              width: 1.8,
            },
          ]),
          lines([
            {
              name:
                visualizerMode === 'tree_vs_neural'
                  ? 'GBDT Axis-Aligned Step Boundary'
                  : visualizerMode === 'numerical_embeddings'
                    ? 'Piecewise Linear / Periodic Embedding (PLE)'
                    : 'Learned Column Attention Weight',
              x: results.x,
              y: results.y,
              colour: tk.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Evaluation Coordinates', x: results.x, y: results.y, colour: tk.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Tabular Representation Dynamics',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, tk, visualizerMode],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tabular Representations, Embeddings & Decision Space Explorer"
      caption="Evaluating tabular data representations: GBDT axis-aligned steps versus smooth neural boundaries under coordinate rotation, numerical feature tokenization (PLE), and FT-Transformer column self-attention."
      controls={
        <>
          <Select
            label="tabular architecture"
            value={visualizerMode}
            options={MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="coordinate axis rotation theta (degrees)"
            value={rotationAngle}
            onChange={(v) => set({ rotationAngle: v })}
            min={0}
            max={45}
            step={5}
          />
          <NumberField
            label="PLE numerical embedding frequency bins"
            value={embeddingBins}
            onChange={(v) => set({ embeddingBins: v })}
            min={2}
            max={10}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'Representation Mode', value: results.stat1 },
        { label: 'Model Efficiency', value: results.stat2 },
        { label: 'Comparative Metric', value: results.stat3 },
        {
          label: dotted(
            'Inductive Bias Directive',
            visualizerMode === 'tree_vs_neural' && rotationAngle > 20 ? tk.tab7 : tk.tab0,
          ),
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
