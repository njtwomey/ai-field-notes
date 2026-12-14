import { useMemo } from 'react'
import { FigureFrame, useParams, Choice } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Variant = 'perceiver' | 'io'
const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'perceiver', label: 'Perceiver (classification)' },
  { value: 'io', label: 'Perceiver IO (any outputs)' },
]

function spec(variant: Variant): DiagramSpec {
  const nodes: DiagramNode[] = [
    { id: 'input', x: 1.2, y: 3, w: 2.2, h: 1.6, label: 'input array\n$\\Xmat \\in \\reals^{N \\times C}$', tone: 0 },
    {
      id: 'latent',
      x: 4.4,
      y: 0.6,
      w: 2.4,
      h: 0.9,
      label: 'latent array\n$\\Zmat \\in \\reals^{M \\times D}$',
      tone: 1,
    },
    { id: 'cross', x: 4.4, y: 3, w: 2.4, h: 0.9, label: 'cross-attention\n$M \\times N$ scores', tone: 2 },
    {
      id: 'stack',
      x: 7.8,
      y: 3,
      shape: 'stack',
      w: 2.6,
      h: 0.9,
      label: 'latent self-attention\n$S$ layers, $M \\times M$',
      tone: 1,
    },
  ]
  const edges: DiagramEdge[] = [
    { from: 'input:e', to: 'cross:w', label: 'keys, values' },
    { from: 'latent:s', to: 'cross:n', label: 'queries', labelSide: 'right' },
    { from: 'cross:e', to: 'stack:w' },
    {
      from: 'stack:s',
      to: 'cross:s',
      via: [
        [7.8, 4.5],
        [4.4, 4.5],
      ],
      dashed: true,
      label: 'repeat $C$ times, reading the input again',
      labelSide: 'right',
    },
  ]
  if (variant === 'perceiver') {
    nodes.push(
      { id: 'pool', x: 11.2, y: 3, w: 2.2, h: 0.9, label: 'average over\nthe $M$ latents', tone: 'neutral' },
      { id: 'head', x: 11.2, y: 5.2, w: 2.2, h: 0.8, label: 'linear classifier', tone: 'neutral' },
    )
    edges.push({ from: 'stack:e', to: 'pool:w' }, { from: 'pool:s', to: 'head:n' })
  } else {
    nodes.push(
      { id: 'queries', x: 11.2, y: 0.6, w: 2.4, h: 0.9, label: 'output queries\n$O \\times E$', tone: 3 },
      { id: 'decode', x: 11.2, y: 3, w: 2.4, h: 0.9, label: 'cross-attention\n$O \\times M$ scores', tone: 3 },
      { id: 'out', x: 11.2, y: 5.2, w: 2.4, h: 0.9, label: 'outputs\n$O \\times E$', tone: 'neutral' },
    )
    edges.push(
      { from: 'stack:e', to: 'decode:w', label: 'keys, values' },
      { from: 'queries:s', to: 'decode:n', label: 'queries', labelSide: 'right' },
      { from: 'decode:s', to: 'out:n' },
    )
  }
  return { nodes, edges, unit: 44 }
}

/** The Perceiver and Perceiver IO as diagrams: where the input is read and where the cost of each attention lies. */
export function PerceiverDiagram() {
  const { values, set } = useParams({ variant: 'perceiver' as Variant })
  const diagram = useMemo(() => spec(values.variant), [values.variant])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="A small latent array reads a large input"
      purpose="Compare the Perceiver, which pools its latents into one label, with Perceiver IO, which decodes any number of outputs from them."
      caption="The input array holds $N$ elements of $C$ channels each: pixels, audio samples or points, with position features appended. A learned latent array of $M \ll N$ vectors forms the queries of a cross-attention whose keys and values come from the input, so the score matrix is $M \times N$. A stack of $S$ self-attention layers then works on the latents alone, at $M \times M$ scores per layer. The Perceiver repeats this pair $C$ times, reading the input again each time, with weights shared between repeats after the first; it averages the latents and classifies. Perceiver IO adds a decoder: $O$ output queries, one per wanted output such as a pixel's flow vector or a token's class, cross-attend to the latents, so every stage is linear in the size of the input or of the output."
      controls={
        <Choice label="variant" value={values.variant} options={VARIANTS} onChange={(v) => set({ variant: v })} />
      }
    >
      <div className="mx-auto w-full max-w-3xl">
        <Diagram
          spec={diagram}
          ariaLabel="Perceiver: an input array and a latent array meet in a cross-attention, followed by latent self-attention layers repeated C times, then pooling and a classifier, or in Perceiver IO a decoder cross-attention from output queries"
        />
      </div>
    </FigureFrame>
  )
}
