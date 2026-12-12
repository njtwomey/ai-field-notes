import { useCallback, useMemo, type ReactNode } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type Mode = 'fanout_row_explosion' | 'deep_feature_synthesis' | 'relational_graph_scaling'

const MODES: { value: Mode; label: string }[] = [
  { value: 'fanout_row_explosion', label: 'Denormalization: 1-to-Many Join Fan-Out & Row Explosion (Codd 1970)' },
  {
    value: 'deep_feature_synthesis',
    label: 'Relational Feature Aggregation Depth vs Feature Count (Kanter 2015)',
  },
  { value: 'relational_graph_scaling', label: 'Relational Graph Message Passing: Memory Complexity (Fey 2024)' },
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

export function MultiTableDataVisualizer() {
  const tk = useTokens()
  const { values, set } = useParams({
    visualizerMode: 'fanout_row_explosion' as Mode,
    entityCount: 400,
    fanoutFactor: 5,
  })

  const { visualizerMode, entityCount, fanoutFactor } = values

  const results = useMemo(() => {
    if (visualizerMode === 'fanout_row_explosion') {
      // Depth of relational join path: 1 (Users), 2 (Users -> Orders), 3 (Users -> Orders -> Items), 4 (+ Events)
      const depths = [1, 2, 3, 4]
      // Row count expands as N * k^(depth - 1)
      const explodedRows = depths.map((d) => entityCount * Math.pow(fanoutFactor, d - 1))
      // Normalized root entity count stays constant = N
      const normalizedRows = depths.map(() => entityCount)

      const currExploded = entityCount * Math.pow(fanoutFactor, 2) // depth 3
      const currMultiplier = Math.pow(fanoutFactor, 2)

      return {
        x: depths,
        y: explodedRows,
        baseline: normalizedRows,
        stat1: `Root entities N = ${entityCount}`,
        stat2: `Branching factor k = ${fanoutFactor}`,
        stat3: `Depth-3 rows: ${currExploded.toLocaleString()} (${currMultiplier}x fan-out)`,
        warning:
          fanoutFactor >= 6
            ? 'Severe join fan-out: Naive table flattening multiplies row count by >36x, duplicating parent features'
            : 'Moderate fan-out: Joining 1-to-many child tables alters the fundamental unit of observation',
        axisXLabel: 'Relational Join Path Depth (1=Root, 2=Child, 3=Grandchild, 4=Leaf)',
        axisYLabel: 'Flattened Denormalized Row Count',
        xRange: [0.8, 4.2] as [number, number],
        yRange: [0, Math.max(...explodedRows) * 1.05] as [number, number],
      }
    } else if (visualizerMode === 'deep_feature_synthesis') {
      // Aggregation traversal depths: 1 to 5
      const depths = [1, 2, 3, 4, 5]
      // Base features per table = 6. At depth d, combinations of aggregations (mean, sum, max, count, min, std)
      // DFS creates candidate features exponentially or polynomially with depth
      const features = depths.map((d) => Math.round(6 * d + Math.pow(d, 2.5) * (fanoutFactor * 0.8)))
      const recommendedThreshold = depths.map(() => 150)

      const currFeatures = Math.round(6 * 3 + Math.pow(3, 2.5) * (fanoutFactor * 0.8))

      return {
        x: depths,
        y: features,
        baseline: recommendedThreshold,
        stat1: `Depth 3 generated features: ${currFeatures}`,
        stat2: `Traversal max depth: 5`,
        stat3: currFeatures > 150 ? 'High feature dimensionality' : 'Manageable feature space',
        warning:
          currFeatures > 150
            ? 'Candidate feature explosion: Deep relational traversals generate hundreds of collinear aggregations'
            : 'Controlled aggregation: Deep Feature Synthesis extracts informative cross-table entity summaries',
        axisXLabel: 'Relational Aggregation Traversal Depth (Hops)',
        axisYLabel: 'Engineered Feature Cardinality',
        xRange: [0.8, 5.2] as [number, number],
        yRange: [0, Math.max(...features, 200) * 1.05] as [number, number],
      }
    } else {
      // Relational deep learning memory complexity:
      // In flattened table: row count * column count ~ N * k^2 * 20
      // In relational graph: total nodes and edges ~ N * (1 + k + k^2) * d
      const entityScales = [100, 250, 500, 750, 1000]
      const k = fanoutFactor
      // Normalized graph nodes + edges (in thousands of units)
      const graphFootprint = entityScales.map((n) => Math.round((n * (1 + k + k * k) * 8) / 1000))
      // Flattened dense matrix footprint (in thousands of units)
      const flattenedFootprint = entityScales.map((n) => Math.round((n * Math.pow(k, 2) * 40) / 1000))

      const currGraph = Math.round((entityCount * (1 + k + k * k) * 8) / 1000)
      const currFlat = Math.round((entityCount * Math.pow(k, 2) * 40) / 1000)

      return {
        x: entityScales,
        y: flattenedFootprint,
        baseline: graphFootprint,
        stat1: `Root entities N = ${entityCount}`,
        stat2: `Graph memory: ~${currGraph}k units`,
        stat3: `Flattened memory: ~${currFlat}k units`,
        warning:
          currFlat > currGraph * 2
            ? 'Graph neural networks on relational schemas avoid denormalization memory blowup by operating directly on table edges'
            : 'Direct relational GNN message passing maintains linear memory scaling across table joins',
        axisXLabel: 'Root Entity Population (N_users)',
        axisYLabel: 'Memory Consumption Index (Arbitrary Units x1000)',
        xRange: [80, 1020] as [number, number],
        yRange: [0, Math.max(...flattenedFootprint) * 1.05] as [number, number],
      }
    }
  }, [visualizerMode, entityCount, fanoutFactor])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'fanout_row_explosion'
                  ? 'Normalized Root Entity Count (No Duplication)'
                  : visualizerMode === 'deep_feature_synthesis'
                    ? 'Pruning Threshold Benchmark'
                    : 'Relational Graph Message-Passing Footprint',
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
                visualizerMode === 'fanout_row_explosion'
                  ? 'Denormalized Flattened Row Expansion'
                  : visualizerMode === 'deep_feature_synthesis'
                    ? 'Engineered Feature Cardinality by Depth'
                    : 'Flattened Denormalized Matrix Footprint',
              x: results.x,
              y: results.y,
              colour: tk.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Configuration Trajectory', x: results.x, y: results.y, colour: tk.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Relational Data Representation Profile',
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
      title="Relational & Multi-Table Data: Join Fan-Out, Feature Synthesis, and Graph Learning Dynamics"
      caption="Evaluating learning across relational schemas: Multiplicative fan-out row explosion under naive table joins, aggregation feature explosion in Deep Feature Synthesis, and relational graph message passing."
      controls={
        <>
          <Select
            label="relational learning approach"
            value={visualizerMode}
            options={MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="root parent entities N_users"
            value={entityCount}
            onChange={(v) => set({ entityCount: v })}
            min={100}
            max={1000}
            step={50}
          />
          <NumberField
            label="child branching factor k"
            value={fanoutFactor}
            onChange={(v) => set({ fanoutFactor: v })}
            min={2}
            max={12}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'Entity Scope', value: results.stat1 },
        { label: 'Complexity Scale', value: results.stat2 },
        {
          label: dotted(
            visualizerMode === 'fanout_row_explosion'
              ? 'Fan-Out Factor'
              : visualizerMode === 'deep_feature_synthesis'
                ? 'Dimensionality'
                : 'Flattened Footprint',
            visualizerMode === 'relational_graph_scaling' ? tk.tab0 : tk.tab3,
          ),
          value: results.stat3,
        },
        { label: dotted('Architectural Directive', tk.tab7), value: results.warning },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
