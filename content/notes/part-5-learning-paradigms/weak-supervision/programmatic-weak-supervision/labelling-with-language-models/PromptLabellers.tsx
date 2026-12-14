import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type Labeller, promptAt, promptLabellers, promptSweep, RHO_GRID } from '../_shared/lf-simulation'

const NAMES = ['prompt 1', 'prompt 2', 'second model', 'keyword rule']
const N_ITEMS = 2000

export function PromptLabellers() {
  const t = useTokens()
  const { values, set } = useParams({ rho: 0.6, llm: 0.8, second: 0.75, keyword: 0.9, keywordCoverage: 0.3, seed: 1 })
  const { rho, llm, second, keyword, keywordCoverage, seed } = values

  const sim = useMemo(() => {
    const labellers: Labeller[] = [
      { accuracy: llm, coverage: 1 },
      { accuracy: llm, coverage: 1 },
      { accuracy: second, coverage: 1 },
      { accuracy: keyword, coverage: keywordCoverage },
    ]
    return promptLabellers(labellers, N_ITEMS, seed)
  }, [llm, second, keyword, keywordCoverage, seed])
  const sweep = useMemo(() => promptSweep(sim), [sim])
  const now = useMemo(() => promptAt(sim, rho), [sim, rho])

  const buildSweep = useCallback(
    (fig: Figure) => {
      const ys = sweep.flatMap((s) => [s.majority, s.labelModel, s.declared, s.single])
      const lo = Math.max(0.5, Math.floor(Math.min(...ys) * 20) / 20 - 0.05)
      const hi = Math.min(1, Math.ceil(Math.max(...ys) * 20) / 20 + 0.02)
      return cartesian(
        [
          lines([
            {
              name: 'label model, prompts declared dependent',
              x: RHO_GRID,
              y: sweep.map((s) => s.declared),
              colour: t.tab0,
              width: 2,
            },
            { name: 'label model', x: RHO_GRID, y: sweep.map((s) => s.labelModel), colour: t.tab2, width: 2 },
            { name: 'majority vote', x: RHO_GRID, y: sweep.map((s) => s.majority), colour: t.tab1, width: 2 },
            {
              name: 'prompt 1 alone',
              x: RHO_GRID,
              y: sweep.map((s) => s.single),
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\rho$, chance that prompt 2 repeats prompt 1', limits: [0, 1] },
          y: { label: 'accuracy of the training labels', limits: [lo, hi] },
        },
      )
    },
    [sweep, t],
  )

  const buildEstimates = useCallback(
    (fig: Figure) => {
      const index = NAMES.map((_, k) => k)
      return cartesian(
        [
          points([
            { name: 'realised accuracy', x: index, y: now.realised, colour: t.fg, symbol: 'diamond', size: 9 },
            { name: 'label model estimate', x: index.map((k) => k - 0.12), y: now.estimated, colour: t.tab2, size: 8 },
            {
              name: 'estimate, prompts declared dependent',
              x: index.map((k) => k + 0.12),
              y: now.estimatedDeclared,
              colour: t.tab0,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: {
            limits: [-0.5, NAMES.length - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (NAMES[v] ?? '') : ''),
          },
          y: { label: 'accuracy when voting', limits: [0.5, 1] },
        },
      )
    },
    [now, t],
  )

  const f = (v: number) => formatNumber(Number(v.toFixed(3)))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two prompts to one model are not two independent labellers"
      caption="Two thousand balanced binary items labelled by four simulated labellers: two prompts to one language model, a second language model and a keyword rule that votes only on some items. With probability $\rho$ the second prompt repeats the first prompt's answer, as rephrasings of one prompt to one model tend to; otherwise it answers independently with the same accuracy. Left: the accuracy of the training labels from majority vote (orange), from the label model that assumes conditional independence (green), and from the label model told that the two prompts are dependent (blue; the pair is left out of the agreement moments it fits), against $\rho$, with prompt 1 alone as a grey dashed line. Right: at the chosen $\rho$, each labeller's realised accuracy (ink diamonds) and the two label models' estimates (green and blue). As $\rho$ grows, the undeclared label model reads the prompts' agreement as accuracy, overrates both, and falls to the accuracy of prompt 1 alone; the declared model keeps its estimates. Drag the vertical line to move $\rho$."
      controls={
        <>
          <NumberField
            label="$\rho$, prompt 2 repeats prompt 1"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="accuracy of each prompt"
            value={llm}
            onChange={(v) => set({ llm: v })}
            min={0.55}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="accuracy of the second model"
            value={second}
            onChange={(v) => set({ second: v })}
            min={0.55}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="keyword rule accuracy"
            value={keyword}
            onChange={(v) => set({ keyword: v })}
            min={0.55}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="keyword rule coverage"
            value={keywordCoverage}
            onChange={(v) => set({ keywordCoverage: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: 'majority vote', value: f(now.majority) },
        { label: 'label model', value: f(now.labelModel) },
        { label: 'label model, dependency declared', value: f(now.declared) },
        { label: 'prompt 1 alone', value: f(now.single) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={rho}
              onChange={(x) => set({ rho: Math.min(1, Math.max(0, Math.round(x * 100) / 100)) })}
              min={0}
              max={1}
              step={0.01}
              label="ρ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildEstimates} />
      </div>
    </FigureFrame>
  )
}
