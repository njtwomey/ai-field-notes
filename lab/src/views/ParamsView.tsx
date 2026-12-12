import { useMemo, useState } from 'react'
import { isTensor, item, norm, toFlat, treePaths, type Tensor, type Value } from 'omai-engine/tensor'
import { Controls, Readouts, Select } from 'omai-render/react'
import { formatValue } from './format'
import { registerView } from './registry'
import { TensorPanel } from './TensorView'

export type ParamsPanelProps = {
  /** A parameter pytree (nested objects and arrays of tensors), e.g. an omai-engine module's `params`. */
  params: unknown
  /** Gradients with the same structure, to list their norms beside the parameters. */
  grads?: unknown
}

/** The Euclidean (Frobenius) norm of a leaf over all its elements, by omai-engine's `norm`. */
const leafNorm = (v: Value) => item(norm(v))
const sizeOf = (shape: readonly number[]) => shape.reduce((a, b) => a * b, 1)

/**
 * A generic view of a parameter pytree: one row per leaf (omai-engine `treePaths`, sorted paths) with its path, shape,
 * norm and (with `grads`) gradient norm, and the chosen leaf drawn by `TensorPanel`. Click a row, or pick a leaf in
 * the field above, to draw it.
 */
export function ParamsPanel({ params, grads }: ParamsPanelProps) {
  const leaves = useMemo(
    () =>
      Object.entries(treePaths(params)).flatMap(([path, value]): { path: string; value: Tensor }[] =>
        isTensor(value) ? [{ path, value }] : [],
      ),
    [params],
  )
  const gradNorms = useMemo(() => {
    if (grads === undefined) return null
    return new Map(Object.entries(treePaths(grads)).map(([path, value]) => [path, leafNorm(value)]))
  }, [grads])
  const [chosen, setChosen] = useState(leaves[0]?.path ?? '')
  const leaf = leaves.find((l) => l.path === chosen) ?? leaves[0]
  const count = leaves.reduce((a, l) => a + sizeOf(l.value.shape), 0)
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {leaf && (
        <Controls>
          <Select
            label="tensor"
            value={leaf.path}
            onChange={setChosen}
            options={leaves.map((l) => ({ value: l.path, label: l.path }))}
          />
        </Controls>
      )}
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <div className="overflow-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b text-muted-foreground">
                <th className="h-7 px-2 text-left font-medium">path</th>
                <th className="h-7 px-2 text-left font-medium">shape</th>
                <th className="h-7 px-2 text-right font-medium">‖θ‖</th>
                {gradNorms && <th className="h-7 px-2 text-right font-medium">‖∇‖</th>}
              </tr>
            </thead>
            <tbody>
              {leaves.map(({ path, value }) => (
                <tr
                  key={path}
                  className={`cursor-pointer border-b last:border-0 hover:bg-muted/50 ${path === leaf?.path ? 'bg-muted' : ''}`}
                  onClick={() => setChosen(path)}
                >
                  <td className="px-2 py-1 font-mono">{path}</td>
                  <td className="px-2 py-1">{value.shape.length === 0 ? 'scalar' : `[${value.shape.join(', ')}]`}</td>
                  <td className="px-2 py-1 text-right tabular-nums">{formatValue(leafNorm(value))}</td>
                  {gradNorms && (
                    <td className="px-2 py-1 text-right tabular-nums">{formatValue(gradNorms.get(path) ?? NaN)}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="min-w-0">
          {leaf &&
            (leaf.value.shape.length === 0 ? (
              <div className="font-mono text-2xl">{formatValue(toFlat(leaf.value)[0])}</div>
            ) : (
              <TensorPanel tensor={leaf.value} name={leaf.path} />
            ))}
        </div>
      </div>
      <Readouts
        items={[
          { label: 'parameters', value: String(count) },
          { label: 'tensors', value: String(leaves.length) },
        ]}
      />
    </div>
  )
}

// A parameter pytree has no kind of its own; it is drawn when asked for by key ('params/table').
registerView<unknown>({
  key: 'params/table',
  kind: 'params',
  description: 'A parameter pytree: one row per leaf with its path, shape and norm, and the chosen leaf drawn.',
  title: () => 'parameters',
  render: (p) => <ParamsPanel params={p} />,
})
