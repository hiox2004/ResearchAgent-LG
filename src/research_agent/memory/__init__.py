"""Personal notes: the user's own text, kept apart from the paper corpus.

What: a small store for notes the user writes themselves (see notes.py). Why: a
package of its own makes the boundary explicit, so no note can leak into the eval
corpus or the retrieval index by accident. How it fits: nothing else imports from
here yet; the service layer may expose it later.
"""
