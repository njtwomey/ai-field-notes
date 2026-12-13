import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { adapter, ia3, lora, overview, prefixTuning, promptTuning, reft, subsets } from './diagrams'

function PeftFigure({
  title,
  spec,
  aria,
  caption,
}: {
  title: string
  spec: DiagramSpec
  aria: string
  caption: string
}) {
  return (
    <FigureFrame width="fill" height="auto" exportFormats={[]} title={title} caption={caption}>
      <Diagram spec={spec} ariaLabel={aria} />
    </FigureFrame>
  )
}

/** One frozen transformer block with every method's attachment point marked. */
export function PeftOverview() {
  return (
    <PeftFigure
      title="Where each method attaches"
      spec={overview}
      aria="A pre-norm transformer block: norm, query, key and value projections, attention, output projection and residual sum, then norm, gated feed-forward network and residual sum. Labels mark where prompt tuning, LoRA, IA3, prefix tuning, BitFit, adapters and ReFT attach."
      caption="One pre-norm transformer block with a gated feed-forward network: the attention sublayer on the top row and the feed-forward sublayer on the bottom row, each read left to right. Frozen parts are neutral and trainable parts are in the accent colour, here and in the diagrams below. Each label points to where a method's parameters act: prompt tuning at the input of the first block, LoRA beside a weight matrix (any of the seven), IA3 on the keys, values and feed-forward activation, prefix tuning on the keys and values inside attention, BitFit on the biases of every linear layer, adapters after each sublayer, and ReFT on the hidden state $\mathbf{h}$. A typical configuration uses one method."
    />
  )
}

export function AdapterDiagram() {
  return (
    <PeftFigure
      title="Bottleneck adapter"
      spec={adapter}
      aria="The sublayer output h passes through a trainable down-projection, a nonlinearity f and a trainable up-projection, and is added back to h; the block's residual connection then adds the input x."
      caption="A Houlsby adapter after one frozen sublayer; a second adapter sits after the other sublayer. The trainable $\mathbf{W}_{\text{down}}$ maps the sublayer output $\mathbf{h}$ from width $d$ to width $m$, the nonlinearity $f$ acts, and the trainable $\mathbf{W}_{\text{up}}$ maps back to width $d$. The adapter adds the result to $\mathbf{h}$, and the block's residual connection then adds the block input $\mathbf{x}$."
    />
  )
}

export function PromptTuningDiagram() {
  return (
    <PeftFigure
      title="Prompt tuning"
      spec={promptTuning}
      aria="Trainable soft-prompt vectors P are placed before the frozen token embeddings, and the sequence of l plus n vectors enters the frozen stack of transformer blocks."
      caption="Prompt tuning places $\ell$ trainable vectors $\mathbf{P}$ before the $n$ frozen token embeddings, and the frozen stack processes all $\ell + n$ positions. Only $\mathbf{P}$ is updated, and its gradient passes back through every block. P-tuning produces the vectors with a small trainable prompt encoder and can mix them with discrete prompt tokens."
    />
  )
}

export function PrefixTuningDiagram() {
  return (
    <PeftFigure
      title="Prefix tuning"
      spec={prefixTuning}
      aria="Inside one attention head, trainable prefix keys and values are placed before the keys and values computed by the frozen projections; the query attends over all of them."
      caption="One attention head of one block; every block has its own prefix. The $\ell$ trainable prefix keys $\mathbf{p}_{1:\ell}$ and values $\mathbf{u}_{1:\ell}$ sit before the keys $\mathbf{k}_{1:n}$ and values $\mathbf{v}_{1:n}$ that the frozen projections compute from the context. The query $\mathbf{q}$ attends over all $\ell + n$ keys, and the weights average all $\ell + n$ values. Deep prompts, as in P-tuning v2, act at the same place."
    />
  )
}

export function Ia3Diagram() {
  return (
    <PeftFigure
      title="Scaling vectors"
      spec={ia3}
      aria="IA3: the keys and values leaving the frozen projections are multiplied element-wise by trainable vectors l_k and l_v; in the feed-forward network the gated activation is multiplied by l_ff before the down projection."
      caption="IA3 multiplies the keys, the values and the feed-forward network's inner activation element-wise by the trainable vectors $\mathbf{l}_k$, $\mathbf{l}_v$ and $\mathbf{l}_{\text{ff}}$. Every projection stays frozen and the queries are unchanged. Norms and residual connections are omitted."
    />
  )
}

export function SubsetsDiagram() {
  return (
    <PeftFigure
      title="Training a subset"
      spec={subsets}
      aria="BitFit: a frozen weight matrix W with a trainable bias b. Sparse fine-tuning: a frozen matrix W0 plus a difference delta with a few trainable entries. Partial fine-tuning: embeddings and lower blocks frozen, top two blocks trainable."
      caption="Three ways to train part of the existing parameters. BitFit trains only the bias $\mathbf{b}$ of each layer. Sparse fine-tuning trains a few entries of a difference $\boldsymbol{\delta}$ added to the frozen $\mathbf{W}_0$; the dots are entries that stay zero. Partial fine-tuning trains whole tensors, here the top two of $L$ blocks."
    />
  )
}

export function LoraDiagram() {
  return (
    <PeftFigure
      title="Low-rank adaptation"
      spec={lora}
      aria="LoRA: the input x passes through the frozen matrix W0 and, in parallel, through trainable A and B and a scale alpha over r; the two results are summed."
      caption="LoRA adds a trainable path beside a frozen weight matrix $\mathbf{W}_0$. The input $\mathbf{x}$ of width $k$ passes through $\mathbf{A}$ to width $r$ and through $\mathbf{B}$ back to width $d$, and the result is scaled by $\alpha / r$ and added to $\mathbf{W}_0 \mathbf{x}$. After training, $\mathbf{W}_0 + (\alpha / r)\, \mathbf{B} \mathbf{A}$ replaces $\mathbf{W}_0$ and the side path disappears."
    />
  )
}

export function ReftDiagram() {
  return (
    <PeftFigure
      title="Representation intervention"
      spec={reft}
      aria="LoReFT: between two frozen blocks, the hidden state h feeds a trainable side path computing R transpose times (W h plus b minus R h), which is added back to h."
      caption="LoReFT edits the hidden state $\mathbf{h}$ between two frozen blocks, at chosen positions only: $\mathbf{h} \leftarrow \mathbf{h} + \mathbf{R}^{\top}(\mathbf{W} \mathbf{h} + \mathbf{b} - \mathbf{R} \mathbf{h})$. The trainable $\mathbf{R} \in \mathbb{R}^{r \times d}$ has orthonormal rows and appears twice, and $\mathbf{W} \in \mathbb{R}^{r \times d}$ and $\mathbf{b} \in \mathbb{R}^{r}$ are also trained. The edit replaces the coordinates of $\mathbf{h}$ along the $r$ rows of $\mathbf{R}$ with $\mathbf{W} \mathbf{h} + \mathbf{b}$. Other positions pass unchanged."
    />
  )
}
