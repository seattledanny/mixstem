"""Web layer — Flask API + pywebview shell.

Modules:

* :mod:`mixstem.web.app` — the Flask application and JSON API. Serialises
  :mod:`mixstem.contracts` dataclasses verbatim via their ``to_dict()``; the key names
  there are the API contract with the frontend.
* :mod:`mixstem.web.jobs` — the background job runner. Stem separation is serialised
  because it saturates the CPU; everything downstream pipelines.

The UI follows the approved mockups (``Groovix MixStem - Mockups.html``, 8 screens) and
the Groovix design system: tokens over literals, coral ``--accent-mixstem`` product
accent, stacked MIX / STEM wordmark in Bowlby One.
"""

__all__: list[str] = []
