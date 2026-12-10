# Blog style guide (from CS224W project handout §6 and every page it links)

Sources read 2026-12-04: the handout §6; TDS "Write for TDS" guidelines (the "this article" link,
towardsdatascience.com/questions-96667b06af5); Bronstein et al., "Geometric foundations of Deep Learning" (the
reference-style example; the TDS link now redirects, read via medium.com/data-science/…94cdd45b451d); the four example
posts: Bloem "Transformers from scratch", Kipf "Graph Convolutional Networks", Bronstein "GNNs as Neural Diffusion
PDEs" (paywalled after the opening), Rossi "Deep learning on dynamic graphs" (Twitter TGN, now blog.x.com).

## Handout §6 musts
- First line: "By Lily Xiong as part of the Stanford CS224W course project."
- Domain, dataset (source, preprocessing), results.
- References as [1], [2] … (Bronstein style, below).
- Step-by-step graph-ML explanation. Reader knows CS229/CS230 ML+DL and PyTorch, does NOT know graph ML.
  → explain message passing, WL, GIN, GPS, hetero graphs properly; don't explain SGD, BCE, MLPs, attention basics.
- PyG/PyTorch code snippets of how *we* implemented it, each explained.
- Visualizations: GIFs > images > text. "The more visualization, the better." Own figures; credit adapted ones.
- Link to the Colab.
- Do NOT criticize research / research orgs. Showcase the work, not opinions.
  → e.g. never "plain Glucose is a weak reference" / "unusually bad"; say "a random order already does X".
- Fun to read, easy for a graph-ML novice, conveys the potential of graph ML, ~10 min read.

## TDS guidelines (the linked "this article")
- Short title + longer insightful subtitle under it.
- Snappy intro that says, right away: what is the novel idea, why should we care, how will we prove it.
  Then keep calling back to the central message; solid conclusion.
- Persuade: the subject matters, there is a gap, you have the answer, it works, logical progression of evidence.
  Address counter-arguments.
- Decide what the post is NOT about; cut anything off-core.
- Clear plan, visible section headings, smooth transitions.
- Precise action verbs instead of be/have/make; proofread.
- Own images/graphs/gifs; at least one truly distinctive graph; a strong featured (hero) image.
- Code as text code blocks (never screenshots); explain every snippet and equation with context.
- Cite the source of every non-obvious fact.
- Conclusion to the point, not promotional.
- Reference format: `[X] N. Name, Title (Year), Source`.
  e.g. `[1] A. Pesah, A. Wehenkel and G. Louppe, Recurrent Machines for Likelihood-Free Inference (2018), NeurIPS 2018 Workshop on Meta-Learning`
- Captions credit images: "Image by author" for own figures; "Image by author, inspired by [source]" when redrawn.
- Credit the dataset on first mention, with a link.
- Ask someone for feedback before publishing.

## Patterns from the example posts
- Openings: a concrete scene or story before the thesis (Bronstein: Klein in Erlangen 1872, Newton's 1701 heat
  scale; TGN: "Many real-world problems … are dynamic"); a one-paragraph italic "co-authored / based on paper X" note.
- Kicker above the title (TDS: "THE ERLANGEN PROGRAMME OF ML") and a 2–3 sentence subtitle that states the claim.
- Voice: Kipf writes "I" for the blog and "we" for joint work; TGN/Bronstein "we" (multi-author). Solo → "I".
- Short paragraphs (Bloem: 1–3 sentences, one-line beats like "That's all."). Bold almost absent: run-in labels
  only (TGN: "**Memory.** The memory stores…"; Bloem: "**Efficient multi-head self-attention.**").
- No tables in any of the four examples. Bullets only for genuinely parallel items.
- Math: intuition in prose → one equation → every symbol defined in a "where" clause / plain-language gloss.
- Figures: numbered, full-sentence self-contained captions ("Figure 3. Example of a TGN encoder ingesting a dynamic
  graph with seven visible edges…"); the text refers to each figure by number and walks through it
  ("In the example shown in Figure 3, …"; numbered steps (1)–(6) inside a diagram, explained in prose).
- One running example carried through the whole post (Kipf: karate club; TGN: a person on Twitter).
- Code (Bloem): build up in stages — a 3-line core first, then the full module in chunks, a short paragraph after
  each chunk; inline comments carry explanation; link to the full implementation.
- Footnote-style references with commentary (Bronstein, TGN): side remarks and caveats go into numbered notes
  at the end instead of cluttering the main text.
- Results (TGN): one figure for the ablation, then 3 numbered "general conclusions" in prose.
- Ending: short conclusion that widens out to what comes next + an invitation (Kipf: comments; TGN: join us).
