import { useMemo, useState } from 'react'
import { FigureFrame, Select } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import { ntmSpec, type NtmDecoder, type NtmInput } from './specs'

type Variant = 'nvdm' | 'avitm' | 'prodlda' | 'etm' | 'ctm' | 'zeroshot'

const VARIANTS: Record<Variant, { label: string; decoder: NtmDecoder; input: NtmInput; caption: string }> = {
  nvdm: {
    label: 'NVDM',
    decoder: 'nvdm',
    input: 'bow',
    caption:
      'NVDM: the Gaussian latent $\\mathbf{h}_d$ feeds a softmax decoder directly. There are no topic proportions on the simplex, and the prior is $\\mathcal{N}(\\mathbf{0}, \\mathbf{I})$.',
  },
  avitm: {
    label: 'LDA (AVITM)',
    decoder: 'mixture',
    input: 'bow',
    caption:
      'LDA trained by amortised inference: the softmax of $\\mathbf{h}_d$ gives topic proportions $\\boldsymbol{\\theta}_d$, and the decoder mixes the topic–word distributions (rows of $\\mathbf{B}$ on the simplex). The prior $\\mathcal{N}(\\boldsymbol{\\mu}_0, \\boldsymbol{\\Sigma}_0)$ is the Laplace approximation of a Dirichlet.',
  },
  prodlda: {
    label: 'ProdLDA',
    decoder: 'product',
    input: 'bow',
    caption:
      'ProdLDA: as LDA, but $\\mathbf{B}$ is unnormalised and the mixing happens before the softmax, which makes the word distribution a weighted product of experts.',
  },
  etm: {
    label: 'ETM',
    decoder: 'etm',
    input: 'bow',
    caption:
      'ETM: each topic is a vector $\\boldsymbol{\\alpha}_k$ in word-embedding space, and topic $k$ gives word $v$ probability proportional to $\\exp(\\boldsymbol{\\rho}_v^\\top\\boldsymbol{\\alpha}_k)$. The prior on $\\mathbf{h}_d$ is $\\mathcal{N}(\\mathbf{0}, \\mathbf{I})$.',
  },
  ctm: {
    label: 'CTM',
    decoder: 'product',
    input: 'combined',
    caption:
      'Combined contextualised topic model: the encoder reads the bag of words and a sentence embedding of the raw text. The decoder is ProdLDA’s.',
  },
  zeroshot: {
    label: 'ZeroShotTM',
    decoder: 'product',
    input: 'contextual',
    caption:
      'ZeroShotTM: the encoder reads only the sentence embedding, so a multilingual embedder lets it infer $\\boldsymbol{\\theta}_d$ for text in languages it never saw during training.',
  },
}

/** The encoder–decoder architecture of a neural topic model, with a choice of variant. */
export function NtmDiagram({ variants, initial }: { variants: Variant[]; initial?: Variant }) {
  const [model, setModel] = useState<Variant>(initial ?? variants[0])
  const options = useMemo(() => variants.map((id) => ({ value: id, label: VARIANTS[id].label })), [variants])
  const v = VARIANTS[model]
  const spec = useMemo(() => ntmSpec(v.decoder, v.input), [v.decoder, v.input])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="A neural topic model"
      controls={
        variants.length > 1 ? <Select label="model" value={model} options={options} onChange={setModel} /> : undefined
      }
      caption={`${v.caption} The reparameterisation block writes $\\mathbf{h}_d = \\boldsymbol{\\mu} + \\boldsymbol{\\sigma} \\odot \\boldsymbol{\\epsilon}$, so gradients reach the encoder; the KL term acts on the encoder's output and the reconstruction term on the decoder's.`}
    >
      <Diagram
        spec={spec}
        ariaLabel={`Architecture of ${v.label}: encoder, reparameterised Gaussian latent, decoder`}
      />
    </FigureFrame>
  )
}
