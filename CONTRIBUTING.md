# How to Contribute

We'd love to accept your patches and contributions to this project. There are a
few small guidelines you need to follow.

## Contributor License Agreement

Contributions to this project must be accompanied by a Contributor License
Agreement (CLA). You (or your employer) retain the copyright to your
contribution; this simply gives us permission to use and redistribute your
contributions as part of the project. Head over to
<https://cla.developers.google.com/> to see your current agreements on file or
to sign a new one.

You generally only need to submit a CLA once, so if you've already submitted one
(even if it was for a different project), you probably don't need to do it
again.

## Code Reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

## Development Guidelines

1. **Zero mandatory third-party dependencies in core**: Keep core orchestration,
   CLI parsing (`argparse`), local HTTP/SSE serving, and REST integrations
   compatible with the Python 3.11+ standard library so `gembassy` starts
   cleanly across macOS, Linux, Windows, and single-board Linux devices without
   requiring C++ toolchains.
2. **Offline-first & privacy-preserving**: Never add external CDN scripts,
   stylesheets, fonts, or telemetry beacons to the local web UI. Household
   camera frames and private sensor slices must remain local.
3. **Human review for generated skills**: Any skill drafted with Gemini models
   must remain in a pending-review state until explicitly inspected and approved
   by a human operator.
4. **Tests & copyright headers**: Include the standard `Copyright 2026 Google LLC`
   Apache 2.0 header on new source files (Python, JavaScript, CSS, HTML, YAML,
   SVG) and run the unit test suite before opening a pull request:
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```

## Community Guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).
