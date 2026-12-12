import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const spec: DiagramSpec = {
  nodes: [
    { id: 'sys', x: 0, y: 0.8, w: 3.2, h: 0.9, label: 'system prompt\n(developer)', tone: 2 },
    { id: 'user', x: 0, y: 2.3, w: 3.2, h: 0.9, label: 'user request', tone: 2 },
    { id: 'docs', x: 0, y: 4.1, w: 3.2, h: 0.9, label: 'retrieved pages,\nemails, files', tone: 7 },
    { id: 'tres', x: 0, y: 5.6, w: 3.2, h: 0.9, label: 'tool results', tone: 7 },
    {
      id: 'attacker',
      x: -4.4,
      y: 4.85,
      shape: 'text',
      w: 2.8,
      label: 'attacker writes\nsome of this text',
      small: true,
    },
    { id: 'ctx', x: 5, y: 3.2, w: 2.6, h: 5.6, label: 'one context:\nall text is\ntokens alike', tone: 'neutral' },
    { id: 'lm', x: 8.8, y: 3.2, w: 2.4, h: 1, label: 'language\nmodel', tone: 1 },
    { id: 'text', x: 12.6, y: 1.6, w: 2.8, h: 0.9, label: 'reply to the user', tone: 'neutral' },
    { id: 'calls', x: 12.6, y: 4.6, w: 2.8, h: 0.9, label: 'tool calls', tone: 'neutral' },
    { id: 'tools', x: 16.6, y: 4.6, w: 3, h: 1.2, label: 'tools with privileges:\nsend, browse, run code', tone: 3 },
    {
      id: 'world',
      x: 16.6,
      y: 1.6,
      shape: 'text',
      w: 3,
      label: 'effects: messages sent,\ndata leaked, files changed',
      small: true,
    },
  ],
  edges: [
    { from: 'sys', to: 'ctx' },
    { from: 'user', to: 'ctx' },
    { from: 'docs', to: 'ctx' },
    { from: 'tres', to: 'ctx' },
    { from: 'attacker', to: 'docs', dashed: true, tone: 7 },
    { from: 'ctx', to: 'lm' },
    { from: 'lm', to: 'text' },
    { from: 'lm', to: 'calls' },
    { from: 'calls', to: 'tools' },
    { from: 'tools', to: 'world', dashed: true },
    {
      from: 'tools:s',
      to: 'tres:s',
      via: [
        [16.6, 7],
        [0, 7],
      ],
      label: 'results return to the context',
      labelSide: 'right',
    },
  ],
  groups: [
    { id: 'trusted', label: 'trusted', tone: 2, around: ['sys', 'user'], pad: 0.3, labelAt: 'top-left' },
    {
      id: 'untrusted',
      label: 'untrusted',
      tone: 7,
      dashed: true,
      around: ['docs', 'tres'],
      pad: 0.3,
      labelAt: 'bottom-left',
    },
  ],
}

/** Where text enters a language-model application, who can write it, and what the model's output can do. */
export function AttackSurface() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The attack surface of an application built on a language model"
      caption="The developer's system prompt and the user's request are trusted. Retrieved pages, emails, files and the results of tool calls are written by anyone, including an attacker. All of it is concatenated into one context of tokens, and nothing in the model's input marks which tokens are instructions and which are data. The model's output becomes a reply and tool calls, and the tools act with the application's privileges. A direct jailbreak arrives through the user request; an indirect prompt injection arrives through the untrusted inputs and acts through the tools."
    >
      <Diagram
        spec={spec}
        ariaLabel="Attack surface: trusted system prompt and user request, untrusted retrieved content and tool results written partly by an attacker, all joined in one context read by the language model, whose reply and tool calls act through privileged tools whose results return to the context"
      />
    </FigureFrame>
  )
}
