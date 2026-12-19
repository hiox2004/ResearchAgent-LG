# Brief for chapter authors (internal; delete after review)

Audience: a motivated learner who can read basic Python but is new to RAG, retrieval, LLM
agents and evaluation. They are learning AI *through* this real project. Tone: clear, concrete,
friendly, no hype, no filler. Explain the idea in plain words and an everyday analogy FIRST, then
the correct technical term, then how this repo does it (file path + real measured number).

Hard rules
- Copy Doc/learn/_template.html as your starting point. Output ONE file, fully self-contained:
  inline CSS (already in template), inline SVG diagrams, NO JavaScript, NO external fonts/images/
  links/CDN. Use only the CSS/SVG classes from the template so all chapters look alike.
- 2 to 4 diagrams per chapter as inline SVG (figure + figcaption + aria-label). Keep them simple
  and legible: boxes, arrows, small tables of numbers, a ranked list, a before/after. Text must
  not overflow its box; use viewBox widths of 700 and leave margin. Each svg needs the <defs> marker
  with id unique per file (id="arr" is fine since each file is separate).
- Every number about this project MUST come from Doc/RESULTS.md, README.md, Doc/decisions/*.md or a
  file you opened. Never invent or round-trip a number from memory. If you state a general AI fact not
  from the repo, keep it conservative and well known; do not cite papers you have not opened.
- Be honest about limits: where the repo says a result is not significant or not human-reviewed, say
  so. Teach the reader to be skeptical (that is a core lesson of the project).
- Include: a "After this chapter you can" box, 3 to 5 sections (h2), at least 3 "In this project"
  boxes pointing at real files, a short "Common mistakes" or "What people miss" section, and 3
  "Check yourself" details/summary questions with answers. 1200 to 2000 words of text.
- Do not run git. Do not use pip. Do not edit any file except your own chapter file.
- Last step: validate your file by running
  `uv run python Doc/learn/_validate.py Doc/learn/<yourfile>.html` and fix everything it reports
  (it checks well-formed tags, no external resources, no script tags, svg present, headings).
- Report: the file written, the files you read, any claim you were unsure about.
