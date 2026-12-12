import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const spec: DiagramSpec = {
  nodes: [
    { id: 'docs', x: 0, y: 1, shape: 'stack', w: 2.6, h: 0.9, label: 'documents', tone: 'neutral' },
    { id: 'chunk', x: 3.6, y: 1, w: 2.6, h: 0.9, label: 'split into chunks', tone: 0 },
    { id: 'index', x: 7.4, y: 1, shape: 'stack', w: 3, h: 0.9, label: 'lexical and vector\nindexes', tone: 'neutral' },
    { id: 'q', x: 0, y: 3.6, w: 2, h: 0.8, label: 'question $x$', tone: 'neutral' },
    { id: 'ret', x: 7.4, y: 3.6, w: 3, h: 1, label: 'retrieve candidates\n(BM25 and dense)', tone: 0 },
    { id: 'rerank', x: 11.2, y: 3.6, w: 2.8, h: 1, label: 'fuse and rerank,\nkeep top $k$', tone: 0 },
    {
      id: 'prompt',
      x: 15,
      y: 3.6,
      w: 3,
      h: 1.2,
      label: 'prompt: instructions,\n$k$ chunks, question',
      tone: 'neutral',
    },
    {
      id: 'lm',
      x: 18.8,
      y: 3.6,
      w: 2.6,
      h: 1,
      label: 'language model\n$p_{\\thetavec}(y \\mid \\text{prompt})$',
      tone: 1,
    },
    { id: 'y', x: 21.6, y: 3.6, shape: 'text', w: 2, label: 'answer $y$\nwith citations' },
  ],
  edges: [
    { from: 'docs', to: 'chunk' },
    { from: 'chunk', to: 'index' },
    { from: 'q', to: 'ret', label: 'query (possibly rewritten)' },
    { from: 'index', to: 'ret', label: 'search', labelRotate: false, labelSide: 'right' },
    { from: 'ret', to: 'rerank' },
    { from: 'rerank', to: 'prompt' },
    { from: 'prompt', to: 'lm' },
    { from: 'lm', to: 'y' },
    {
      from: 'q:s',
      to: 'prompt:s',
      via: [
        [0, 5.3],
        [15, 5.3],
      ],
      label: 'the question itself',
      labelSide: 'right',
    },
  ],
  groups: [
    {
      id: 'off',
      label: 'offline, once per collection',
      tone: 'neutral',
      dashed: true,
      around: ['docs', 'index'],
      pad: 0.35,
    },
    { id: 'retr', label: 'retriever', tone: 0, around: ['ret', 'rerank'], pad: 0.3, labelAt: 'bottom-left' },
  ],
}

/** Retrieve-then-read: chunks are indexed offline; per question, candidates are retrieved, reranked and read in the prompt. */
export function RagDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Retrieve, then read"
      caption="Offline, the documents are split into chunks and every chunk is indexed twice: by its words for lexical search and by an embedding for nearest-neighbour search. Per question, the retriever gathers candidates from both indexes, fuses and reranks them, and keeps the best k. The prompt puts instructions, the k chunks and the question together, and the language model generates an answer that cites the chunks it used. The generator is not trained with the retriever; either can be replaced on its own."
    >
      <Diagram
        spec={spec}
        ariaLabel="Retrieval-augmented generation: documents are chunked and indexed offline; a question retrieves candidates from lexical and vector indexes, which are fused and reranked; the top k chunks, instructions and the question form the prompt; a language model writes the answer with citations"
      />
    </FigureFrame>
  )
}
