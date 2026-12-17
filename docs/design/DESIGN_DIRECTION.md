# Frontend Redesign — Colorful Routing Map Direction

Reference: public anthropics/skills frontend-design guidance, saved at docs/design/FRONTEND_DESIGN_SKILL.md.

## Critique of previous design
The first redesign was a dark navy glass dashboard with a single cyan/green accent. It read as a generic AI dashboard. The brief asks for more colour, so the next direction abandons the dark glass kit.

## New direction: "routing map / printed signal poster"
The subject is a gateway that routes requests between model tiers and verification paths. The memorable visual is a bright map of nodes and coloured route paths, not another dark telemetry panel.

### Tokens
- Paper: #f7f3ff (cool lavender white)
- Ink: #171230 (aubergine black)
- Electric cobalt: #335cff
- Tangerine: #ff7a33
- Hot pink: #ff3d9a
- Acid lime: #b8f34a
- Sun yellow: #ffd84d
- Violet: #8b5cf6
- Sky: #47d8ff

### Type
- Display: Bricolage Grotesque (Google Fonts, variable; system sans fallback)
- Body: DM Sans
- Small data/code: JetBrains Mono
- Very large, tightly tracked display headlines; no all-caps eyebrow on every section.

### Layout
- Bright lavender paper with bold multicolour background shapes and dotted map grid.
- Sticky white nav pill with a multicolour logo tile.
- Hero: huge left headline "One gateway. Many routes. Real evidence." + right routing board with coloured nodes, curved SVG paths and moving dashed signal.
- Colour ribbon of capabilities, then four saturated metric tiles (blue/orange/lime/violet).
- White data cards with coloured borders and bold coloured accuracy bars.
- Architecture as a colourful route map, not dark boxes.
- Story as four sticky-note style cards in different colours.
- Terminal card in aubergine with bright syntax colours.
- Chat UI: cobalt sidebar, lavender background, white chat panel with orange/pink accents, yellow welcome card, multicolour metric tiles, pill status, round send button.

### Principles
- Spend boldness on the hero route map and metric colour blocks; keep body copy readable.
- Use colour to encode route/tier/result, not random gradients.
- Avoid dark glassmorphism, repeated cyan gradients, monospaced uppercase labels and identical rounded cards.
- Responsive, keyboard focus visible, reduced-motion respected.
- Verify with headless screenshots before deployment.
