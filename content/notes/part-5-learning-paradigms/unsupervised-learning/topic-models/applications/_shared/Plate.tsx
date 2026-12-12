import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import { MathText } from '@/components/content/MathText'
import type { DiagramSpec } from '@/components/diagram/types'

/** A graphical model in plate notation, framed like every other figure; the caption may contain `$…$` maths. */
export function Plate({ spec, title, caption }: { spec: DiagramSpec; title: string; caption: string }) {
  return (
    <FigureFrame width="fill" height="auto" exportFormats={[]} title={title} caption={<MathText text={caption} />}>
      <Diagram spec={spec} ariaLabel={title} />
    </FigureFrame>
  )
}
