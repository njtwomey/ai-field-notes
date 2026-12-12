import { computationGraph } from 'omai-engine/autodiff'
import { softplus } from 'omai-engine/numerics/special'
import { structure, type StructureOverlay } from 'omai-engine/scene'
import { add, exp, log, mul, square, sub, tensor, type Value } from 'omai-engine/tensor'
import { useMemo } from 'react'
import { tex } from 'omai-render/maths'
import {
  ControlPanel,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  Select,
  StructureView,
  useParams,
  usePlayback,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

/** The two points the MSE line is fitted to. */
const DATA = [
  { x: 1, t: 1.5 },
  { x: 2, t: 2.2 },
]

type Key = 'logistic' | 'fanout' | 'softplus' | 'mse'
type Values = {
  w: number
  x: number
  b: number
  a: number
  y: 1 | -1
}

/** The functions on offer: the traced inputs (they get adjoints), the output's symbol, the function and its TeX. */
const FUNCTIONS: Record<
  Key,
  {
    label: string
    inputs: (keyof Values)[]
    output: string
    f: (v: Record<string, Value>, p: Values) => Value
    tex: (p: Values) => string
  }
> = {
  logistic: {
    label: 'Logistic loss of one example',
    inputs: ['w', 'x', 'b'],
    output: 'L',
    f: (v, p) => log(add(1, exp(mul(add(mul(v.w ?? 0, v.x ?? 0), v.b ?? 0), -p.y)))),
    tex: (p) => `L = \\log\\bigl(1 + e^{-y(wx + b)}\\bigr), \\quad y = ${p.y > 0 ? '+1' : '-1'}`,
  },
  fanout: {
    label: 'Product and sum with fan-out',
    inputs: ['a', 'b'],
    output: 'f',
    f: (v) => mul(add(v.a ?? 0, v.b ?? 0), mul(v.a ?? 0, v.b ?? 0)),
    tex: () => 'f = (a + b)\\,ab',
  },
  softplus: {
    label: 'Softplus of an affine map',
    inputs: ['w', 'x', 'b'],
    output: 'y',
    f: (v) => softplus(add(mul(v.w ?? 0, v.x ?? 0), v.b ?? 0)),
    tex: () => 'y = \\operatorname{softplus}(wx + b) = \\log(1 + e^{wx + b})',
  },
  mse: {
    label: 'Squared error of a line on two points',
    inputs: ['w', 'b'],
    output: 'L',
    f: (v) =>
      mul(
        0.5,
        DATA.map((d) => square(sub(add(mul(v.w ?? 0, d.x), v.b ?? 0), d.t))).reduce<Value>(
          (s, e) => add(s, e),
          tensor(0),
        ),
      ),
    tex: () =>
      `L = \\tfrac12 \\sum_{i=1}^{2} (w x_i + b - t_i)^2, \\quad (x_i, t_i) \\in \\{${DATA.map((d) => `(${d.x}, ${d.t})`).join(', ')}\\}`,
  },
}
const OPTIONS = (Object.keys(FUNCTIONS) as Key[]).map((k) => ({ value: k, label: FUNCTIONS[k].label }))
const LABELS: Record<keyof Values, string> = { w: 'weight w', x: 'input x', b: 'bias b', a: 'a', y: 'label y' }
const RANGES: Record<keyof Values, [number, number]> = { w: [-3, 3], x: [-3, 3], b: [-2, 2], a: [-2, 2], y: [-1, 1] }

/** omai-engine's computationGraph of the chosen function, stepped through forward and backward. */
export function BackpropSpecimen() {
  const { values, set } = useParams({
    fn: 'logistic' as Key,
    w: 0.8,
    x: 1.5,
    b: -0.5,
    a: 1.5,
    y: 1 as 1 | -1,
  })
  const key = values.fn
  const fn = FUNCTIONS[key]
  const p: Values = { w: values.w, x: values.x, b: values.b, a: values.a, y: values.y }
  const point = fn.inputs.map((name) => p[name])
  const pointKey = point.join(',')
  // The inputs are a list of scalars in the order of `fn.inputs`, so computationGraph names them in that order.
  const graph = useMemo(
    () =>
      computationGraph(
        (xs: Value[]) => fn.f(Object.fromEntries(fn.inputs.map((n, i) => [n, xs[i] ?? 0])), p),
        point.map((v) => tensor(v)),
        { inputNames: fn.inputs },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key, pointKey, values.y],
  )
  // The drawing starts bare; the overlay of each frame adds the values and adjoints computed so far.
  const bare = useMemo(
    () =>
      structure(
        graph.type,
        graph.nodes.map(({ badges: _badges, ...n }) => n),
        graph.edges,
        { direction: 'right' },
      ),
    [graph],
  )
  const n = graph.nodes.length
  const frames = useMemo((): StructureOverlay[] => {
    const incoming = (id: string) => graph.edges.filter((e) => e.to === id).map((e) => ({ from: e.from, to: e.to }))
    const out: StructureOverlay[] = []
    const valueBadge = (k: number): Record<string, string | number> => {
      const v = graph.nodes[k]?.badges?.['value']
      return v === undefined ? {} : { value: v }
    }
    // Forward: node k's value is computed from its inputs.
    for (let k = 0; k < n; k++) {
      const node = graph.nodes[k]
      if (node === undefined) continue
      const badges: Record<string, Record<string, string | number>> = {}
      for (let j = 0; j <= k; j++) badges[graph.nodes[j]?.id ?? ''] = valueBadge(j)
      out.push({ active: [node.id], edges: incoming(node.id), badges })
    }
    // Backward: from the output, each node's adjoint, in reverse order; constants have none.
    for (let k = n - 1; k >= 0; k--) {
      const node = graph.nodes[k]
      if (node === undefined || node.role === 'constant') continue
      const badges: Record<string, Record<string, string | number>> = {}
      for (let j = 0; j < n; j++) {
        const g = graph.nodes[j]?.badges?.['grad']
        const badge = valueBadge(j)
        if (j >= k && g !== undefined) badge['adjoint'] = g
        badges[graph.nodes[j]?.id ?? ''] = badge
      }
      out.push({ active: [node.id], edges: incoming(node.id), badges })
    }
    return out
  }, [graph, n])
  const playback = usePlayback(frames.length, { fps: 2 })
  const at = Math.min(playback.frame, frames.length - 1)
  const forward = at < n
  const output = graph.nodes[n - 1]?.badges?.['value']
  const gradOf = (name: string) => graph.nodes.find((x) => x.role === 'input' && x.label === name)?.badges?.['grad']
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Backpropagation, node by node"
      purpose="Reverse mode runs the function forward once, then pulls the adjoint ∂f/∂v back through each operation, multiplying by its local partial; an input used twice adds both messages."
      exportFormats={[]}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>{tex`${fn.tex(p)}`}</Equation>
          <ControlPanel title="1 · function and values" columns={3}>
            <Select label="function" value={key} options={OPTIONS} onChange={(v) => set({ fn: v })} />
            {fn.inputs.map((name) => (
              <NumberField
                key={name}
                label={LABELS[name]}
                value={p[name]}
                onChange={(v) => set({ [name]: v })}
                min={RANGES[name][0]}
                max={RANGES[name][1]}
                step={0.05}
              />
            ))}
            {key === 'logistic' ? (
              <Select
                label="label y"
                value={values.y}
                options={[
                  { value: 1 as const, label: '+1' },
                  { value: -1 as const, label: '−1' },
                ]}
                onChange={(v) => set({ y: v })}
              />
            ) : null}
          </ControlPanel>
          <ControlPanel title="2 · pass">
            <Player
              controller={playback}
              stamp={(i) =>
                i < n ? `forward: node ${i + 1} of ${n}` : `backward: step ${i - n + 1} of ${frames.length - n}`
              }
            />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: fn.output, value: formatValue(typeof output === 'number' ? output : NaN) },
        ...fn.inputs.map((name) => {
          const g = gradOf(name)
          return { label: `∂${fn.output}/∂${name}`, value: formatValue(typeof g === 'number' ? g : NaN) }
        }),
        { label: 'pass', value: forward ? 'forward' : 'backward' },
      ]}
      caption="omai-engine's computationGraph records every primitive the function applies, with each node's value and the gradient of the output with respect to it. Step with the player: first the forward pass computes each value from its inputs (left to right; the active node and the edges feeding it are highlighted), then the backward pass assigns each node its adjoint, from the output (adjoint 1) back to the inputs. 'Product and sum with fan-out' uses a and b twice: their adjoints add the messages from both uses. Change a value to recompute everything."
    >
      <StructureView
        key={key}
        structure={bare}
        layout="layered"
        direction="right"
        overlay={frames[at]}
        frame={false}
        details={false}
        zoomControls={false}
      />
    </FigureFrame>
  )
}
