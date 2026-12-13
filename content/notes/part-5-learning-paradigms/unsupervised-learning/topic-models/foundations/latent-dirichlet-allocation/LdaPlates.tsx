import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import { lda } from '@/components/diagram/specs/graphical'

/** LDA in plate notation: documents d contain word positions n; topics k sit on their own plate. */
export function LdaPlates() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="LDA in plate notation"
      caption="A plate repeats its contents: $D$ documents, $N_d$ word positions in document $d$, and $K$ topics. Only the words $w_{dn}$ (shaded) are observed. Each word depends on its topic assignment $z_{dn}$ and on all $K$ topics $\boldsymbol{\phi}_k$."
    >
      <Diagram spec={lda} ariaLabel="Plate diagram of latent Dirichlet allocation" />
    </FigureFrame>
  )
}
