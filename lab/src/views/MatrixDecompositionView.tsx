import { useState, type ReactNode } from 'react'
import type { Tensor } from 'omai-engine/tensor'
import { Controls, Readouts, type ReadoutItem, Select } from 'omai-render/react'
import { TENSOR_MODES, TensorPanel, type TensorMode } from './TensorView'

export type MatrixDecompositionPanelProps = {
  /** The factors in the order of the product, e.g. [{ name: 'L', tensor: L }, { name: 'Lᵀ', tensor: Lt }]. */
  factors: { name: string; tensor: Tensor }[]
  /** The matrix being decomposed, shown first. */
  input?: { name: string; tensor: Tensor }
  /** Flags and diagnostics, e.g. jitter or `singular`: label and value pairs, or any node, shown under the panels. */
  notes?: readonly ReadoutItem[] | ReactNode
}

const isReadouts = (n: MatrixDecompositionPanelProps['notes']): n is readonly ReadoutItem[] =>
  Array.isArray(n) && n.every((x) => typeof x === 'object' && x !== null && 'label' in x && 'value' in x)

/**
 * A matrix and its factors side by side as one panel, each a `TensorPanel` heatmap (or table), with the view choice
 * above and any diagnostics the decomposition reported below. The heatmaps keep a common, nearly square shape.
 */
export function MatrixDecompositionPanel({ factors, input, notes }: MatrixDecompositionPanelProps) {
  const [mode, setMode] = useState<TensorMode>('chart')
  const panels = input ? [input, ...factors] : factors
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Controls>
        <Select label="view" value={mode} onChange={setMode} options={TENSOR_MODES(2)} />
      </Controls>
      <div className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-4">
        {panels.map((p) => (
          <TensorPanel key={p.name} name={p.name} tensor={p.tensor} mode={mode} aspect={1.15} />
        ))}
      </div>
      {notes !== undefined && notes !== null && (isReadouts(notes) ? <Readouts items={notes} /> : notes)}
    </div>
  )
}
